"""Trusted Studio smoke worker. Only the supervisor publishes validated results."""

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from sdk.jobs import N_UPDATES, SEEDS, artifact, verified, verify_dataset
from sdk.policy_package import (
    COVERAGE,
    STATS,
    canonical,
    contract_spec,
    policy_spec,
    require,
)


class Cancelled(Exception):
    pass


def collect(dest, report):
    from sdk.episode_io import inventory
    from sdk.episodes import record
    from sdk.layout import Reset
    from sdk.rgb_pair_io import PAIR

    profile = Reset(radius_delta_m=0.02, yaw_delta_rad=0.15, independent=True)
    dest.mkdir(parents=True)
    (dest / "profile.json").write_bytes(canonical(asdict(profile)))
    for index, seed in enumerate(SEEDS, 1):

        def tick(i, episode=index):
            if i % 10 == 0:
                report(
                    f"RGB {episode}/{len(SEEDS)}   ·   {i}", frame=i, episode=episode
                )

        record(dest / "rgb", profile=profile, seed=seed, camera=PAIR, progress=tick)
    (dest / "manifest.json").write_bytes(canonical(inventory(dest)))


def train(stage, dataset, spec, report):
    import torch

    from experiments.vision_act import train as fit
    from tools.migrate_act import envelope, environment, file_hash, publish

    torch.set_num_threads(2)
    require(verify_dataset(dataset) == spec["source"], "source manifest mismatch")
    output = stage / "checkpoint"
    report("CUDA ACT")

    def progress(step, loss):
        report(
            f"ACT   {step}/{N_UPDATES}",
            update=step,
            loss=loss,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )

    fit(dataset, smoke=True, output=output, updates=N_UPDATES, progress=progress)
    report("Packaging")
    metadata = output / "model.json"
    checkpoint = output / "model.pt"
    meta = json.loads(metadata.read_bytes())
    require(
        meta["steps"] == N_UPDATES
        and meta["seeds"] == SEEDS
        and meta["sha256"] == file_hash(checkpoint),
        "smoke checkpoint",
    )
    archive = torch.load(checkpoint, map_location="cpu", weights_only=True)
    coverage = []
    env = envelope(None, "dual", meta, coverage, dataset=dataset)
    identifier = artifact(spec).parent.name
    docs = {
        "policy.json": policy_spec(identifier, "1.0.0", "dual"),
        "contract.json": contract_spec("dual"),
        "training_envelope.json": env,
        "environment.lock": environment(),
        "provenance.json": {
            "schema_version": "1.0",
            "init": meta["init"],
            "seeds": SEEDS,
            "checkpoint_sha256": meta["sha256"],
            "metadata_sha256": file_hash(metadata),
            "profile_sha256": meta["profile"],
            "lineage_confidence": "manifest_hashes",
            "source_manifests": meta["sources"],
            "training_environment": "packaging",
            "dataset_id": spec["dataset"],
            "dataset_sha256": spec["source"],
            "steps": N_UPDATES,
            "smoke": True,
        },
        COVERAGE: {
            "schema_version": "1.0",
            "reference_frame": env["reference_frame"],
            "samples": coverage,
        },
        STATS: archive["stats"],
    }
    publish(stage, docs, archive["model"])


def run(job):
    spec = json.loads((job / "request.json").read_bytes())
    require(job.name == spec["id"], "wrong job")
    stage = job / "staging"
    dest = stage / artifact(spec)

    def report(message, **fields):
        if (job / "cancel").exists():
            raise Cancelled
        with (stage / "progress.jsonl").open("ab") as stream:
            stream.write(canonical(dict(message=message, **fields)))

    report("Starting", pid=os.getpid())
    if spec["kind"] == "reinforce":
        from experiments.reinforce import run as loop

        loop(dest, job.parent.parent, spec["options"], report)
    elif spec["kind"] == "collect":
        collect(dest, report)
    else:
        dataset = job.parent.parent / artifact(
            {"kind": "collect", "id": spec["dataset"]}
        )
        train(stage, dataset, spec, report)
    report("Verifying")
    fingerprint = verified(dest, spec["kind"])
    report("Verified")
    (stage / "complete.json").write_bytes(
        canonical({"id": job.name, "fingerprint": fingerprint})
    )


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]))
    except Cancelled:
        sys.exit(2)
