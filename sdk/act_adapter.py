"""Built-in worldlab.lerobot_act adapter API 1.0. No external Python plugins."""

import gc
from importlib.metadata import version

import numpy as np
import torch
from packaging.specifiers import SpecifierSet
from safetensors.torch import load as load_tensors

from sdk.policy_package import COVERAGE, STATS, WEIGHTS, require, validate


class ACTAdapter:
    def __init__(self):
        self.runtime = None
        self.cuda = False
        self.view = None

    def load(self, package):
        require(self.runtime is None, "unload the active policy first")
        docs, fp = validate(package.path, retain=True)
        require(
            fp == package.fingerprint
            and package.view == docs["policy.json"]["variant"],
            "registry entry changed",
        )
        contract = docs["contract.json"]
        for name, spec in contract["required_packages"].items():
            require(version(name) in SpecifierSet(spec), "incompatible runtime " + name)
        from sdk.domain_diff import Domain

        self.domain = Domain(
            docs["training_envelope.json"]["regions"],
            docs.get(COVERAGE, {}).get("samples", ()),
        )
        self.view = package.view
        self.cuda = contract["device"] == "cuda"
        require(
            not self.cuda or torch.cuda.is_available(), "CUDA required for Vision ACT"
        )
        try:
            params = load_tensors(docs[WEIGHTS])
        except Exception as exc:
            raise ValueError("invalid safetensors") from exc
        if self.cuda:
            from experiments.e2_control import VisionRuntime

            self.runtime = VisionRuntime(
                {"model": params, "stats": docs[STATS]}, self.view, graph=True
            )
        else:
            from experiments.act_state import (
                ACTPolicy,
                Control,
                Processor,
                configuration,
            )

            cfg = configuration("cpu", "TE")
            net = ACTPolicy(cfg)
            net.load_state_dict(params, strict=True)
            self.runtime = Control(net.eval(), Processor(cfg, docs[STATS]))
        return self

    def reset(self):
        require(self.runtime is not None, "adapter not loaded")
        if self.cuda:
            self.runtime.reset("te01")
        else:
            self.runtime.reset()

    def predict(self, obs, pair=None):
        require(self.runtime is not None, "adapter not loaded")
        state = np.asarray(obs["state"])
        require(
            state.shape in ((14,), (20,)) and np.isfinite(state[:14]).all(),
            "invalid joint input",
        )
        # The P1-C snapshot includes 6 previous commands. ACT only consumes the first 14.
        if state.shape == (14,):
            state = np.pad(state, (0, 6))
        if self.cuda:
            require(
                pair is not None and set(self.runtime.cameras) <= set(pair),
                "missing required camera",
            )
            return self.runtime(state, pair)
        require("privileged" in obs, "missing privileged observation")
        return self.runtime({"state": state, "privileged": obs["privileged"]})

    def unload(self):
        if self.runtime is None:
            return
        if self.cuda:
            torch.cuda.synchronize()
            rt = self.runtime
            if rt.graph is not None:
                rt.graph.reset()
            rt.graph = rt.output = rt.rgb = rt.q = None
            rt.te = rt.net = rt.proc = rt.backbone = None
            rt.queue.clear()
            del rt
        self.runtime = None
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
        self.cuda = False
        self.view = None
