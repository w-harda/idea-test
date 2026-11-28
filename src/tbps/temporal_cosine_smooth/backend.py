"""Smooth five-view G training backend with CPU FP64 TV verification and previous-round cosine references."""
from contextlib import contextmanager
import math
import torch
from tbps.artifacts import read_json
from tbps.alternating.state import clone_tree, tree_sha
from tbps.alternating.native_sources import native_session
from tbps.temporal_cosine.backend import AttractionBackend
from tbps.temporal_cosine.objectives import TemporalProfile, require
from tbps.temporal_cosine.views import recipe, apply_views
from .settings import SmoothSettings
from .smooth_loss import recompute_tv_cpu


class SmoothCosineBackend(AttractionBackend):
    def load_reward_inputs(self):
        super().load_reward_inputs()
        self.smooth_settings = SmoothSettings.from_dict(self.c["smooth_control"])

    def g_update(self, row, condition):
        from .multiview_training import train_single_sample
        self.grant.validate(self.c, "smoke")
        self.g.requires_grad_(True)
        index = self.p["train_ids"].index(row)
        image = self.image(row)
        plan = recipe(self.view_settings, row, self.round_index, *image.shape[-2:])
        views = apply_views(image.detach().cpu(), plan).to(image.device)
        clean_cpu = views.detach().cpu()
        with torch.no_grad():
            clean = self.encoder(views).detach().clone()
        clean[0] = self.clean[index].to(clean)
        require(self.h_fingerprint() == self.previous_h_sha, "G conditions must use the round-start H")
        with torch.no_grad():
            previous_images = [
                self.native.get("inference_once").generate_once(self.previous_generator, views[j:j + 1])
                for j in range(5)
            ]
            previous_features = self.encoder(torch.cat([x["adversarial"] for x in previous_images])).detach().clone()
        self.counts["G_reference"] += 5
        require(self.counts["G_reference"] <= self.c["smoke"]["max_G_reference_samples"],
                "previous G forward budget")
        previous_text = condition.payload["z_t"].detach().cpu().reshape(1, -1).clone()
        self.temporal_rows[row] = {
            "image": previous_features.cpu().clone(),
            "text": previous_text,
            "clean_image": self.clean[index:index + 1].clone(),
            "clean_views": clean.cpu().clone(),
            "recipe": plan,
        }
        bound_profile = TemporalProfile(self.profile_g, previous_features)
        gradients = []
        before = self.g_fingerprint()
        teacher = self.h_fingerprint()

        def observe(event):
            tv_cpu = recompute_tv_cpu(clean_cpu, event["adversarial"].detach().cpu(), self.smooth_settings)
            rec = event["record"]
            require(
                math.isclose(rec["smooth"]["tv_raw"], tv_cpu["tv_raw"], rel_tol=2e-4, abs_tol=5e-5)
                and math.isclose(rec["smooth"]["tv_weighted"], tv_cpu["tv_weighted"], rel_tol=2e-4, abs_tol=5e-5),
                "GPU TV loss mismatch against CPU FP64",
            )
            rec["smooth_cpu"] = tv_cpu
            gradients.append({
                "record": rec,
                "gradient_sha256": tree_sha({n: p.grad for n, p in self.g.named_parameters() if p.grad is not None}),
            })

        raw = train_single_sample(
            self.g, self.encoder, self.ga, views, condition.payload,
            observer=observe, profile=bound_profile, clean_features=clean,
            smooth_settings=self.smooth_settings,
        )
        for rec, obs in zip(raw["records"], gradients):
            rec["smooth_cpu"] = obs["record"]["smooth_cpu"]
        result = {k: v for k, v in raw.items() if k not in ("serial_adversarial", "joint_adversarial")}
        result.update(
            G_before=before,
            G_after=self.g_fingerprint(),
            gradient_observations=gradients,
            G_input_view_samples=5 * result["serial_passes"],
            encoder_adv_view_samples=5 * result["serial_passes"],
            encoder_clean_view_samples=5,
            smooth_control=self.smooth_settings.record(),
            method="GH-Temporal-Cosine-Smooth-Aug5-v1",
        )
        result["attraction"] = {
            "teacher_H_state": teacher,
            "condition_identity": condition.identity.key,
            "anchor_sha256": self.anchor_sha,
            "candidate_count": len(self.clean),
            "settings": dict(self.c["attraction"]),
            "partner_text_feature": condition.payload["z_t"].detach().cpu().reshape(-1).tolist(),
            "view_recipe": plan,
            "clean_view_sha256": tree_sha(clean_cpu),
        }
        result["temporal"] = {
            "previous_G": self.previous_g_sha,
            "previous_H": self.previous_h_sha,
            "reference_round": self.round_index - 1,
            "bootstrap": "seed42_initial_models" if self.round_index == 1 else None,
            "previous_image_views": previous_features.cpu().tolist(),
            "previous_text": previous_text[0].tolist(),
            "clean_image": self.clean[index].tolist(),
            "clean_views": clean.cpu().tolist(),
            "reference_G_samples": 5,
            "reference_encoder_samples": 5,
        }
        self.cursor["g_updates"] += result["optimizer_steps"]
        return result


@contextmanager
def loaded(c, bundle, grant):
    require(bundle.report.get("smooth_control") == c["smooth_control"],
            "fresh smooth bundle required before loading backend")
    from tbps.models.irra import IRRAAdapter
    from tbps.models.irra_source import IRRASource
    torch.cuda.manual_seed_all(42)
    cuda = clone_tree(torch.cuda.get_rng_state_all())
    for side in ("G", "H"):
        bundle.state[side + "_RNG"]["cuda"] = clone_tree(cuda)
    source = IRRASource.from_dict(read_json(c["sources"]["dataset_config"]["path"])["irra"])
    adapter = IRRAAdapter.from_source(source, device="cuda:0", allow_model_load=True)
    with native_session(c, reuse=bundle.modules) as session:
        backend = SmoothCosineBackend(c, bundle, grant, adapter)
        backend.native_session = session
        try:
            yield backend
        finally:
            backend.close()
