"""Trace original LeRobot samples to the ResNet18 input. No training or weights download."""

import json
import sys
from pathlib import Path

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_STATE

from export_episodes import REPO, LeRobotDataset, image_keys
from sdk.rgb_pair_io import PAIR, SHAPE


def check(root):
    data = LeRobotDataset(REPO, root=root, download_videos=False)
    meta = json.loads((root / "worldlab.json").read_bytes())
    keys = image_keys(PAIR)
    if (
        meta["uses_simulator_gt"]
        or meta["observation_profile"] != "vision"
        or meta["camera"] != PAIR
    ):
        raise ValueError("invalid vision profile")
    h, w, c = SHAPE
    inputs = {OBS_STATE: PolicyFeature(FeatureType.STATE, (14,))}
    inputs.update({k: PolicyFeature(FeatureType.VISUAL, (c, h, w)) for k in keys})
    cfg = ACTConfig(
        input_features=inputs,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
        device="cpu",
        pretrained_backbone_weights=None,
        chunk_size=24,
        n_action_steps=24,
    )
    stats = data.meta.stats
    pre, _ = make_act_pre_post_processors(cfg, stats)
    net = ACTPolicy(cfg).eval()
    views = []
    handle = net.model.backbone.conv1.register_forward_pre_hook(
        lambda _, args: views.append(args[0].clone())
    )
    try:
        with torch.inference_mode():
            for i in (0, 26, 60, 78, 94, 110, len(data) - 1):
                sample = data[i]
                batch = pre({k: sample[k].clone() for k in inputs})
                views.clear()
                y = net.predict_action_chunk(batch)
                if not torch.isfinite(y).all() or len(views) != 2:
                    raise ValueError("incomplete input")
                for k, observed in zip(keys, views, strict=True):
                    raw = sample[k]
                    if raw.shape != (3, h, w):
                        raise ValueError("crop in loader")

                    def stat(name):
                        return torch.as_tensor(
                            stats[k][name], dtype=torch.float32
                        ).reshape(3, 1, 1)

                    expected = (raw - stat("mean")) / (stat("std") + 1e-8)
                    torch.testing.assert_close(
                        observed, expected[None], rtol=0, atol=1e-6
                    )
    finally:
        handle.remove()
    print(
        json.dumps(
            dict(
                frames=7,
                keys=keys,
                conv1_shape=list(views[0].shape),
                full_pixels_match=True,
            )
        )
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
