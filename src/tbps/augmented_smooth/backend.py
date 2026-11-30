"""SmoothAttractionBackend: standard 3-view KL Push-Pull & H SCST + SmoothImageGeneratorV2."""
from contextlib import contextmanager
import torch
from tbps.artifacts import read_json
from tbps.alternating.native_sources import native_session
from tbps.alternating.state import clone_tree, tree_sha
from tbps.augmented_attraction.backend import AttractionBackend
from tbps.augmented_attraction.views import apply_views, recipe
from .settings import SmoothSettings


class SmoothAttractionBackend(AttractionBackend):
    def load_reward_inputs(self):
        self.smooth_settings = SmoothSettings.from_dict(self.c["smooth_control"])
        super().load_reward_inputs()

    def g_update(self, row, condition):
        from .multiview_training import train_single_sample
        self.grant.validate(self.c, "smoke")
        self.g.requires_grad_(True)
        index = self.p["train_ids"].index(row)
        image = self.image(row)
        plan = recipe(self.view_settings, row, self.round_index, *image.shape[-2:])
        views = apply_views(image.detach().cpu(), plan).to(image.device)
        with torch.no_grad():
            clean = self.encoder(views).detach().clone()
        clean[0] = self.clean[index].to(clean)
        gradients = []
        before = self.g_fingerprint()
        teacher = self.h_fingerprint()

        def observe(event):
            gradients.append({
                "record": event["record"],
                "gradient_sha256": tree_sha({n: p.grad for n, p in self.g.named_parameters() if p.grad is not None}),
            })

        raw = train_single_sample(
            self.g, self.encoder, self.ga, views, condition.payload,
            observer=observe, profile=self.profile_g, clean_features=clean,
            smooth_settings=self.smooth_settings,
        )
        result = {k: v for k, v in raw.items() if k not in ("serial_adversarial", "joint_adversarial")}
        result.update(
            G_before=before,
            G_after=self.g_fingerprint(),
            gradient_observations=gradients,
            G_input_view_samples=3 * result["optimizer_steps"],
            encoder_adv_view_samples=3 * result["optimizer_steps"],
            encoder_clean_view_samples=3,
            smooth_control=self.smooth_settings.record(),
        )
        result["attraction"] = {
            "teacher_H_state": teacher,
            "condition_identity": condition.identity.key,
            "anchor_sha256": self.anchor_sha,
            "candidate_count": len(self.clean),
            "settings": dict(self.c["attraction"]),
            "partner_text_feature": condition.payload["z_t"].detach().cpu().reshape(-1).tolist(),
            "view_recipe": plan,
            "clean_view_sha256": tree_sha(views.detach().cpu()),
        }
        self.cursor["g_updates"] += result["optimizer_steps"]
        return result


@contextmanager
def loaded(c, bundle, grant):
    from tbps.models.irra import IRRAAdapter
    from tbps.models.irra_source import IRRASource
    torch.cuda.manual_seed_all(42)
    cuda = clone_tree(torch.cuda.get_rng_state_all())
    for side in ("G", "H"):
        bundle.state[side + "_RNG"]["cuda"] = clone_tree(cuda)
    source = IRRASource.from_dict(read_json(c["sources"]["dataset_config"]["path"])["irra"])
    adapter = IRRAAdapter.from_source(source, device="cuda:0", allow_model_load=True)
    with native_session(c, reuse=bundle.modules) as session:
        backend = SmoothAttractionBackend(c, bundle, grant, adapter)
        backend.native_session = session
        try:
            yield backend
        finally:
            backend.close()
