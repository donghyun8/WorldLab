"""LeRobot 0.4.4 State ACT with explicit SI statistics and a separate padding provenance mask."""

import numpy as np
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor.core import TransitionKey as Key
from lerobot.processor.normalize_processor import (
    NormalizerProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from experiments.d2 import windows
from experiments.state_bc import fit, thresholds
from sdk.bc_features import NAMES, contract, vector

H = 24
VARIANTS = {
    "mask40": (40, False),
    "hold40": (40, True),
    "hold150": (150, True),
    "hold300": (300, True),
}
PROFILE = "privileged_state"


def configuration(device, mode="K24"):
    if mode not in ("K24", "TE"):
        raise ValueError(mode)
    cfg = ACTConfig(
        device=device,
        chunk_size=H,
        n_action_steps=1 if mode == "TE" else H,
        temporal_ensemble_coeff=0.01 if mode == "TE" else None,
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (14,)),
            OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (10,)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
        dim_model=128,
        n_heads=4,
        dim_feedforward=512,
        n_encoder_layers=2,
        n_vae_encoder_layers=2,
        n_decoder_layers=1,
        dropout=0.0,
        kl_weight=10.0,
        optimizer_lr=3e-4,
    )
    cfg.normalization_mapping["ENV"] = NormalizationMode.MEAN_STD
    return cfg


def statistics(x, y):
    if x.shape[-1] != 24 or y.shape != (*x.shape[:-1], 6):
        raise ValueError("misaligned profiles")
    xm, xs, xd = fit(x.reshape(-1, 24), thresholds(NAMES[PROFILE]))
    flat = y.reshape(-1, 6)
    ym, ys, yd = fit(flat, np.full(6, 1e-3))

    def entry(mean, std, raw):
        return {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "observed_std": raw.tolist(),
        }

    return dict(
        features=contract(PROFILE),
        locked=(np.ptp(flat, axis=0) == 0).tolist(),
        stats={
            OBS_STATE: entry(xm[:14], xs[:14], xd[:14]),
            OBS_ENV_STATE: entry(xm[14:], xs[14:], xd[14:]),
            ACTION: entry(ym, ys, yd),
        },
    )


def tcp_contract():
    return dict(
        contract(PROFILE),
        observation_profile="privileged_tcp",
        coordinates="end_effector_link_m_rad",
    )


class Processor:
    def __init__(self, cfg, stats, *, tcp=False):
        if stats["features"] != (tcp_contract() if tcp else contract(PROFILE)):
            raise ValueError("observation contract mismatch")
        self.device = cfg.device
        data = {
            k: {t: torch.tensor(v[t], dtype=torch.float32) for t in ("mean", "std")}
            for k, v in stats["stats"].items()
        }
        self.norm = NormalizerProcessorStep(
            features={**cfg.input_features, **cfg.output_features},
            stats=data,
            norm_map=cfg.normalization_mapping,
            device=self.device,
        )
        self.inverse = UnnormalizerProcessorStep(
            features=cfg.output_features,
            stats=data,
            norm_map=cfg.normalization_mapping,
            device=self.device,
        )
        self.locked = torch.tensor(stats["locked"], device=self.device)
        self.mean = data[ACTION]["mean"].to(self.device)

    def encode(self, x, a=None):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        transition = {
            Key.OBSERVATION: {OBS_STATE: x[..., :14], OBS_ENV_STATE: x[..., 14:]}
        }
        if a is not None:
            transition[Key.ACTION] = torch.as_tensor(
                a, dtype=torch.float32, device=self.device
            )
        result = self.norm(transition)
        obs = result[Key.OBSERVATION]
        if a is not None:
            obs[ACTION] = result[Key.ACTION]
        return obs

    def decode(self, pred):
        raw = self.inverse({Key.ACTION: pred})[Key.ACTION]
        return torch.where(self.locked, self.mean, raw)


def samples(x, a, proc, hold):
    if len(x) != len(a) or x.shape[1] != 139:
        raise ValueError("expected synchronized 139-step demonstrations")
    chunks = [windows(xx, aa, H) for xx, aa in zip(x, a, strict=True)]
    y = np.concatenate([w[1] for w in chunks])
    pad = np.concatenate([w[2] for w in chunks])
    batch = proc.encode(x.reshape(-1, 24), y)
    batch["action_is_pad"] = torch.as_tensor(
        np.zeros_like(pad) if hold else pad, device=proc.device
    )
    return batch, pad


def load(path, device, mode, *, tcp=False):
    archive = torch.load(path, map_location="cpu", weights_only=True)
    cfg = configuration(device, mode)
    policy = ACTPolicy(cfg)
    policy.load_state_dict(archive["model"])
    return policy.to(device).eval(), Processor(cfg, archive["normalization"], tcp=tcp)


class Control:
    def __init__(self, policy, processor):
        self.policy = policy
        self.proc = processor
        self.reset()

    def reset(self):
        self.policy.reset()
        self.calls = 0

    @torch.inference_mode()
    def __call__(self, obs):
        x = vector(PROFILE, obs["state"], obs["privileged"])
        a = self.policy.select_action(self.proc.encode(x[None]))
        self.calls += 1
        return self.proc.decode(a)[0].cpu().numpy().astype(float)
