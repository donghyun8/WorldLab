"""Short synchronous demonstrations with atomic publication and full physics replay."""

import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import time_ns

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sdk.demonstrate import Expert
from sdk.episode_io import inventory, read_episode
from sdk.layout import Patch
from sdk.pick import PickEnv, Reset
from sdk.regrasp import used
from sdk.rgb_pair_io import CAMERAS, PAIR, Buffer, storage_bytes
from sdk.robot_episode import boundary, camera_request
from sensors.camera import digest
from sensors.episode import recover
from sensors.storage import commit, prepare
from spike_c import SIZE

DEFAULT_RESET = Reset()
INSTRUCTION = "Pick up the yellow block and place it on the opposite side of the mat."
SCENE_INSTRUCTION = "Pick up the target object and place it on the marked goal."


def sample(env, obs):
    r = env.r
    return {
        "frame_index": r.tick // r.sample,
        "observation_tick": r.tick,
        "timestamp": r.tick / 1000,
        "observation.state": obs["state"].tolist(),
        "gt": boundary(r, "sample")["simulator_gt"],
    }


def transition(env, i, label, action, phase, result):
    _, reward, terminated, truncated, info = result
    return dict(
        frame_index=i,
        chunk_id=i,
        source_observation_tick=i * 50,
        predicted_horizon=5,
        executed_steps=5,
        expired_steps=0,
        action=label.tolist(),
        sent=action.tolist(),
        phase=phase,
        controls=env.commands,
        contacts=list(env.task.contacts),
        physics_sha256=env.task.trace.hexdigest(),
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        reason=info["reason"],
    )


def layout(meta):
    """PickEnv arguments that reopen a recorded layout, a frozen profile or a saved scene."""
    if "world" in meta["scene"]:
        scene = {"scene": meta["scene"]["world"]["spec"]}
        grip = used(meta["scene"])  # stored with every grip that is not the registered one
        return dict(scene, regrasp=grip) if grip else scene
    kind = Patch if "half_width_m" in meta["profile"] else Reset
    return {"profile": kind(**meta["profile"])}


def audit(path, staged=False):
    meta, observations, steps = read_episode(path, staged=staged)
    with PickEnv(
        **layout(meta),
        partial=meta["partial"],
        chunk=meta["chunk"],
        horizon=meta["horizon"],
    ) as env:
        obs, _ = env.reset(seed=meta["seed"])
        if (
            meta["mujoco"] != mujoco.__version__
            or digest(meta["scene"]) != digest(env.r.cfg)
            or meta["scene_hash"] != digest(env.r.cfg)
        ):
            raise ValueError("model mismatch")
        if "goal_m" in meta and meta["goal_m"] != env.task.goal.tolist():
            raise ValueError("goal mismatch")
        if meta["camera"] == PAIR:
            from core import transforms as tf
            from sdk.paired_camera import pair_request, visual_scene

            scene = visual_scene(env)
            req = pair_request(scene, meta["episode_id"])
            tag = dict(req["tag"], cameras=list(CAMERAS))
            tag.pop("camera_id")
            if tag != meta["tag"] or meta["visual_scene_hash"] != digest(scene):
                raise ValueError("paired calibration mismatch")
            headers = json.loads((Path(path) / "cameras.json").read_bytes())
            K = tf.intrinsic(req["width"], req["height"], req["fov_y_rad"])
        elif meta["camera"]:
            req = camera_request(env.r.cfg, meta["episode_id"], meta["camera"])
            if meta["tag"] != req["tag"]:
                raise ValueError("camera mismatch")
        expert = Expert(env, meta["perturb_m"]) if meta["source"] == "expert" else None
        for i, row in enumerate(observations):
            if meta["camera"] == PAIR:
                for cam in CAMERAS:
                    expected = tf.optical_from_world(env.r.observe(cam).preview)
                    if not np.array_equal(
                        headers[i][cam]["K"], K
                    ) or not np.array_equal(
                        headers[i][cam]["T_optical_from_world"], expected
                    ):
                        raise ValueError("paired pose mismatch")
            if digest(sample(env, obs)) != digest(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("observation_available_ns", "sensor_sha256")
                }
            ):
                raise ValueError(f"observation mismatch {i}")
            if i == len(steps):
                break
            s = steps[i]
            if expert:
                label, action, phase = expert()
            else:
                label = action = np.array(s["sent"])
                phase = "manual"
            result = env.step(action)
            if s["reason"] == "operator_stop" and not expert:
                result = manual_stop(env, result)
            obs = result[0]
            expected = transition(env, i, label, action, phase, result)
            if digest(expected) != digest(
                {
                    k: v
                    for k, v in s.items()
                    if k not in ("inference_start_ns", "inference_end_ns", "events")
                }
            ):
                raise ValueError(f"replay mismatch {i}")
        if meta["peak_lift_m"] != env.task.peak:
            raise ValueError("incorrect lift")
        if env.scene and digest(meta["outcome"]) != digest(env.task.report()):
            raise ValueError("incorrect outcome")
        if not env.done:
            raise ValueError("incomplete trajectory")
    return meta


def manual_stop(env, result):
    if env.done:
        return result
    env.done = True
    env.task.reason = "operator_stop"
    obs, reward, _, _, info = result
    return obs, reward, False, True, dict(info, reason=env.task.reason)


def record(
    root,
    *,
    seed=0,
    profile=DEFAULT_RESET,
    partial=False,
    chunk=False,
    horizon=160,
    camera="wrist",
    perturb_m=0.0,
    budget=1024**3,
    operator=None,
    instruction=INSTRUCTION,
    teleop_ram_mib=0,
    progress=None,
    scene=None,
    regrasp=False,
    watch=None,
):
    """One run. Operator is a context manager returning a tick-sampled callable.

    A saved scene replaces the profile, regrasp is that of PickEnv. watch(env) sees every observation boundary and
    may raise to discard the run.
    """
    from contextlib import nullcontext

    pair = camera == PAIR
    if pair:
        from sdk.paired_camera import paired_camera, visual_scene

        if operator or chunk or teleop_ram_mib or perturb_m:
            raise ValueError("paired RGB supports nominal 20 Hz experts")
        if storage_bytes(horizon + 1) > budget:
            raise OSError("paired RGB budget too small")
    if teleop_ram_mib:
        if not operator or not camera or teleop_ram_mib < 0:
            raise ValueError("RAM buffering requires camera teleoperation")
        # 3x uint8 RGB + float32 Z + uint16 ID. Python objects and IPC buffers are extra.
        if (horizon + 1) * SIZE[0] * SIZE[1] * 9 > teleop_ram_mib * 1024**2:
            raise ValueError("raw sensor RAM budget too small for horizon")
    if operator and (chunk or perturb_m):
        raise ValueError("manual recording uses clean 20 Hz goals")
    if not operator and horizon > 160:
        raise ValueError("expert lasts at most 8 seconds")
    if scene is not None and instruction == INSTRUCTION:
        instruction = SCENE_INSTRUCTION
    if not instruction.strip():
        raise ValueError("empty instruction")
    root = Path(root)
    recover(root)
    with PickEnv(
        profile=profile,
        scene=scene,
        regrasp=regrasp,
        partial=partial,
        chunk=chunk,
        horizon=horizon,
        camera=None if pair else camera,
    ) as env:
        obs, _ = env.reset(seed=seed)
        available = time_ns()
        run = root / env.uid
        run.mkdir(parents=True)
        owner = run / "owner.pid"
        owner.write_text(str(os.getpid()))
        tmp = run / "episode.writing"
        frames, steps = [], []
        metrics = []
        pending = []
        try:
            # prepare reserves 8 bytes per pixel plus per-frame metadata headroom.
            pixels = (
                storage_bytes(horizon + 1) // 8
                if pair
                else ((horizon + 1) * SIZE[0] * SIZE[1] if camera else 0)
            )
            prepare(tmp, pixels, horizon + 1, budget)
            if pair:
                buffer = Buffer(horizon + 1)
            agent = operator(env) if operator else nullcontext(Expert(env, perturb_m))
            with agent as decide, paired_camera(env) if pair else nullcontext() as read:
                while True:
                    i = len(steps)
                    if progress:
                        progress(i)
                    if watch:
                        watch(env)
                    frames.append(
                        dict(sample(env, obs), observation_available_ns=available)
                    )
                    if pair:
                        frames[-1]["sensor_sha256"] = buffer.append(read())
                        frames[-1]["observation_available_ns"] = time_ns()
                    elif camera:
                        frames[-1]["sensor_sha256"] = {
                            key: sha256(arr).hexdigest()
                            for key, arr in env.arrays.items()
                        }
                        pending.append((i, env.arrays, env.frame))
                        if not teleop_ram_mib or env.done:
                            for index, arrays, header in pending:
                                metric = {}
                                _, used = commit(
                                    tmp,
                                    f"{index:05d}",
                                    arrays,
                                    header,
                                    budget,
                                    metrics=metric,
                                    validation="strict",
                                )
                                metrics.append(metric)
                                budget -= used
                            pending.clear()
                    if env.done:
                        break
                    start = time_ns()
                    label, action, phase = decide()
                    stop = time_ns()
                    result = env.step(action)
                    available = time_ns()
                    if getattr(decide, "finish", False):
                        result = manual_stop(env, result)
                    obs = result[0]
                    steps.append(
                        dict(
                            transition(env, i, label, action, phase, result),
                            inference_start_ns=start,
                            inference_end_ns=stop,
                            events=list(getattr(decide, "events", [])),
                        )
                    )
            meta = dict(
                format="worldlab-p1c-1",
                episode_id=env.uid,
                source=getattr(decide, "source", "expert"),
                seed=env.seed_used,
                goal_m=env.task.goal.tolist(),
                teleop_ram_mib=teleop_ram_mib,
                profile=None if env.scene else asdict(profile),
                perturb_m=perturb_m,
                partial=partial,
                chunk=chunk,
                horizon=horizon,
                steps=len(steps),
                reason=env.task.reason,
                instruction=instruction,
                camera=camera,
                tag=buffer.tag if pair else (env.request["tag"] if camera else None),
                mujoco=mujoco.__version__,
                scene=env.r.cfg,
                scene_hash=digest(env.r.cfg),
                clock="synchronous",
                physics_hz=1000,
                control_hz=100,
                fps=20,
                command="absolute_joint_rad",
                execution="all" if chunk else "linear_5",
                decision_clock="wall_ns",
                peak_lift_m=env.task.peak,
                storage_mean_ms=float(np.mean([m["storage_ms"] for m in metrics]))
                if metrics
                else None,
            )
            if env.scene:
                meta["outcome"] = env.task.report()
            if pair:
                meta["visual_scene_hash"] = digest(visual_scene(env))
                start = time_ns()
                buffer.write(tmp)
                meta["rgb_flush_ms"] = (time_ns() - start) / 1e6
                del buffer
            for name, rows in [("observations", frames), ("transitions", steps)]:
                pq.write_table(
                    pa.Table.from_pylist(rows),
                    tmp / (name + ".parquet"),
                    compression="zstd",
                )
            (tmp / "episode.json").write_text(
                json.dumps(meta, allow_nan=False), encoding="utf8"
            )
            (tmp / "manifest.json").write_text(
                json.dumps(inventory(tmp)), encoding="utf8"
            )
            if sum(f.stat().st_size for f in tmp.iterdir() if f.is_file()) > budget:
                raise OSError("episode quota exceeded")
            audit(tmp, staged=True)
            dest = run / "episode"
            tmp.rename(dest)
            return dest
        finally:
            if tmp.exists():
                tmp.rename(run / "episode.aborted")
            owner.unlink(missing_ok=True)
