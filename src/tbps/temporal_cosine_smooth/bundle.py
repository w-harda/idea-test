"""Install SmoothImageGenerator and fresh G_Adam before training; H remains untouched."""
from copy import deepcopy
import torch
from tbps.artifacts import digest
from tbps.alternating.state import snapshot, tree_sha
from tbps.temporal_cosine.objectives import require
from .generator import build_generator
from .settings import SmoothSettings


def configure_fresh_bundle(bundle, f, c, settings: SmoothSettings):
    require(isinstance(settings, SmoothSettings), "SmoothSettings required")
    require(bundle.state["cursor"] == {"round": 0, "g_updates": 0, "h_visits": 0, "h_updates": 0},
            "fresh round-zero bundle required")
    require(not bundle.g_adam.state_dict()["state"] and not bundle.h_adam.state_dict()["state"],
            "refuse replacing trained optimizer")
    before_h = tree_sha(bundle.h.state_dict())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(f["seed"])
        generator = build_generator(bundle.g, settings)
    kwargs = {k: v for k, v in bundle.g_adam.defaults.items() if k != "params"}
    optimizer = torch.optim.Adam(generator.parameters(), **kwargs)
    c["smooth_control"] = settings.record()
    c["training_configuration"]["smooth_control"] = settings.record()
    parents = dict(bundle.state["parents"])
    parents["G"] = tree_sha(generator.state_dict())
    parents["protocol"] = digest({"prototype": c["prototype"], "smooth_control": settings.record()})
    state = snapshot(
        generator, bundle.h, optimizer, bundle.h_adam,
        g_rng=bundle.state["G_RNG"], h_rng=bundle.state["H_RNG"],
        cursor=bundle.state["cursor"], parents=parents,
    )
    require(before_h == tree_sha(bundle.h.state_dict()), "H changed during smooth G configuration")
    bundle.g, bundle.g_adam, bundle.state = generator, optimizer, state
    bundle.report = {
        **bundle.report,
        "initial_G": parents["G"],
        "smooth_control": settings.record(),
        "H_unchanged": True,
    }
    return c
