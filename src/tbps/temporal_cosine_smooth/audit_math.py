"""Independent FP64 CPU math audit for 5-view cosine, TV regularization, dual-hash H continuity, and bank pixels."""
import math
import torch
from torch.nn import functional as F
from tbps.artifacts import digest
from tbps.alternating.state import tree_sha
from tbps.temporal_cosine.objectives import require
from tbps.temporal_cosine.views import ViewSettings, recipe
from .settings import SmoothSettings
from .smooth_loss import recompute_tv_cpu

ATOL = 5e-5
RTOL = 2e-4


def audit_attraction(log, cfg, contracts, constraints, anchors, bank_features, view_bank,
                     augmentation, smooth_settings: SmoothSettings, train_pids=None,
                     h_legacy_before=None, h_legacy_after=None):
    require(anchors.ndim == 2 and bank_features.shape == anchors.shape
            and view_bank.shape == (len(anchors), 5, anchors.shape[1]),
            "all original ordered candidates and five partner views")
    require(torch.equal(view_bank[:, 0], bank_features) and torch.isfinite(view_bank).all(),
            "exact original view bank and finite five views")
    ids = log["bank"]["ordered_train_ids"]
    require(len(ids) == len(anchors) and len(ids) == len(set(ids)), "unique complete Train candidates")
    positions = {row: i for i, row in enumerate(ids)}
    anchor_sha = tree_sha(anchors)
    s = ViewSettings(**augmentation)
    view_sha = tree_sha(view_bank)
    require(len(log["bank_view_inputs"]) == len(ids), "all bank view input identities")
    bindings = {}
    for i, (row, item) in enumerate(zip(ids, log["bank_view_inputs"])):
        plan = recipe(s, row, log["round"], 384, 128)
        require(item["row"] == row and item["recipe_sha256"] == digest(plan)
                and item["feature_sha256"] == tree_sha(view_bank[i]),
                "ordered bank views, recipe, feature SHA")
        require(len(item["view_linf"]) == 5 and all(math.isfinite(x) and 0 <= x <= 8 / 255 for x in item["view_linf"]),
                "all Bank view strict budget records")
        bindings[row] = item

    c = F.normalize(anchors.double(), dim=1)
    max_error = 0.0
    g_steps = 0
    h_steps = 0

    def matrix(values):
        x = torch.tensor(values, dtype=torch.float64)
        require(x.ndim == 2 and x.shape[1] == c.shape[1] and torch.isfinite(x).all()
                and (x.norm(dim=1) > 0).all(), "complete finite feature vectors")
        return x

    def evaluate(current, previous, partner, clean_image):
        push = F.cosine_similarity(current, previous, dim=1)
        pull = F.cosine_similarity(current, partner, dim=1)
        cosine = F.cosine_similarity(current, clean_image, dim=1)
        loss = cfg["push_weight"] * push - cfg["pull_weight"] * pull + cfg["clean_cosine_weight"] * cosine
        return {"push_cosine": push, "pull_cosine": pull, "clean_image_cosine": cosine,
                "loss": loss, "reward": -loss}

    def close(actual, expected, label):
        nonlocal max_error
        a, b = float(actual), float(expected)
        require(math.isfinite(a) and math.isfinite(b), "finite " + label)
        max_error = max(max_error, abs(a - b))
        require(math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL), label)

    def compare(logged, values, label):
        require(len(logged["per_view"]) == 5, "all per-view terms present")
        for k, v in values.items():
            close(logged[k], v.mean(), label + " mean " + k)
            for j in range(5):
                close(logged["per_view"][j][k], v[j], label + " individual " + k)

    batch = []

    def flush():
        if not batch:
            return
        v = evaluate(
            matrix([z for row in batch for z in row[0]]),
            matrix([z for row in batch for z in row[1]]),
            matrix([row[2] for row in batch for _ in range(5)]),
            matrix([z for row in batch for z in row[4]]),
        )
        for i, row in enumerate(batch):
            compare(row[3], {k: x[i * 5:(i + 1) * 5] for k, x in v.items()}, "G")
        batch.clear()

    references = {}
    previous = log["G_before"]
    for g, condition, row in zip(log["G"], log["conditions"], log["g_orders"][0]):
        require(g["row_id"] == condition["row"] == row and g["G_before"] == previous, "G row/state continuity")
        require(g["smooth_control"] == smooth_settings.record(), "logged smooth_control exact")
        expected_passes = g["K"] + 1
        expected_steps = 1 if smooth_settings.accumulate_sample_steps else expected_passes
        require(g["K"] == len(condition["identity"]["selected_g_ids"])
                and len(g["records"]) == expected_passes == g["serial_passes"]
                and g["optimizer_steps"] == expected_steps,
                "original K+1 passes and expected G optimizer steps")
        md = g["attraction"]
        require(md["settings"] == cfg and md["teacher_H_state"] == log["condition_H_state"]
                and md["anchor_sha256"] == anchor_sha and md["candidate_count"] == len(anchors),
                "current H/frozen anchors")
        require(md["condition_identity"] == digest(condition["identity"])
                and md["view_recipe"] == recipe(s, row, log["round"], 384, 128),
                "current H context and exact view recipe")
        require(md["clean_view_sha256"] == bindings[row]["input_sha256"],
                "G and current Bank share exact augmented inputs")
        require(len(g["gradient_observations"]) == len(g["records"]), "actual gradient record coverage")
        temporal = g["temporal"]
        require(temporal["previous_G"] == log["G_before"] and temporal["previous_H"] == log["H_before"]
                and temporal["reference_round"] == log["round"] - 1,
                "round-start reference identities")
        require(temporal["previous_text"] == md["partner_text_feature"], "same H previous text for both phases")
        require(temporal["clean_image"] == anchors[positions[row]].tolist(), "paired original clean image")
        require(temporal["reference_G_samples"] == temporal["reference_encoder_samples"] == 5,
                "reference sample accounting")
        references[row] = temporal
        clean = None
        require(len(temporal["clean_views"]) == 5 and temporal["clean_views"][0] == temporal["clean_image"],
                "all paired clean image references")
        for idx_rec, (rec, obs) in enumerate(zip(g["records"], g["gradient_observations"])):
            v = rec["attraction"]
            require(v["previous_view_features"] == temporal["previous_image_views"],
                    "G previous-view reference log")
            require(rec["finite_gradients"] and rec["G_gradient_l2"] >= 0 and rec["cumulative_linf"] <= 8 / 255,
                    "finite G/budget")
            require(v["phase"] == rec["phase"] and len(v["view_linf"]) == 5
                    and all(math.isfinite(x) and 0 <= x <= 8 / 255 for x in v["view_linf"]),
                    "all G views/phase/budget")
            require(all(obs["record"][k] == x for k, x in rec.items() if k != "attraction"),
                    "actual optimized G step")
            require(len(v["view_features"]) == len(v["clean_view_features"]) == 5
                    and v["image_feature"] == v["view_features"][0],
                    "five complete view features")
            require(torch.equal(torch.tensor(v["clean_view_features"][0]), anchors[positions[row]]),
                    "original clean anchor identity")
            require(v["clean_view_features"] == temporal["clean_views"], "G/H exact shared clean views")
            if clean is None:
                clean = v["clean_view_features"]
            require(clean == v["clean_view_features"], "same clean view references across K+1")
            expected_step_applied = (not smooth_settings.accumulate_sample_steps) or (idx_rec == len(g["records"]) - 1)
            require(rec["optimizer_step_applied"] is expected_step_applied, "step accumulation flag exact")
            close(rec["global"], v["loss"], "view averaged Global")
            attack_sum = sum(g["weights"]["lambda_" + k] * rec[k] for k in ("global", "local", "retain"))
            close(rec["attack_total"], attack_sum, "weighted G attack total")
            tv_cpu = rec["smooth_cpu"]
            require(rec["smooth"]["tv_weight"] == smooth_settings.tv_weight
                    and rec["smooth"]["tv_eps"] == smooth_settings.tv_eps,
                    "TV settings exact")
            close(rec["smooth"]["tv_raw"], tv_cpu["tv_raw"], "G tv_raw vs CPU FP64")
            close(rec["smooth"]["tv_weighted"], smooth_settings.tv_weight * tv_cpu["tv_raw"], "G tv_weighted")
            close(rec["total"], attack_sum + smooth_settings.tv_weight * tv_cpu["tv_raw"], "weighted G total + TV")
            batch.append((v["view_features"], temporal["previous_image_views"],
                          md["partner_text_feature"], v, v["clean_view_features"]))
            g_steps += 1
            if len(batch) >= 32:
                flush()
        previous = g["G_after"]
    flush()
    require(previous == log["G_after"] and len(log["G"]) == len(log["conditions"]) == len(log["g_orders"][0]),
            "all G coverage")

    require(isinstance(h_legacy_before, str) and len(h_legacy_before) == 64
            and isinstance(h_legacy_after, str) and len(h_legacy_after) == 64,
            "explicit legacy H SHA endpoints required")
    previous_h = h_legacy_before
    for h, row in zip(log["H"], log["h_orders"][0]):
        require(h["row_id"] == row, "H row identity")
        if h.get("fixed_NOOP"):
            require(h["optimizer_steps_this_step"] == 0 and h["IRRA_text_samples"] == 0, "original fixed NOOP")
            continue
        require(h["optimizer_steps_this_step"] == 1 and h["IRRA_text_samples"] == 3 and h["gradient_norm"] >= 0,
                "one SCST update/three texts")
        require(h["H_state_sha256_before"] == previous_h, "H legacy policy continuity")
        previous_h = h["H_state_sha256_after"]
        md = h["attraction"]
        require(md["settings"] == cfg and md["teacher_G_state"] == log["G_before"]
                and md["current_bank_G_state"] == log["G_after"]
                and md["anchor_sha256"] == anchor_sha and md["candidate_count"] == len(anchors),
                "current G teacher and anchors")
        require(md["view_bank_sha256"] == view_sha and md["R_sim_optimized"] is False
                and md["R_rank_optimized"] is (cfg["rank_weight"] > 0),
                "current five-view Bank and declared reward")
        temporal = h["temporal"]
        require(temporal == {k: v for k, v in references[row].items()
                             if k not in ("bootstrap", "reference_G_samples", "reference_encoder_samples")},
                "G and H share exact frozen references")
        partner = matrix(md["partner_view_features"])
        require(md["partner_view_features"] == temporal["previous_image_views"]
                and md["partner_image_feature"] == md["partner_view_features"][0],
                "H must pull toward previous G, not the refreshed current bank")
        previous_text = matrix([temporal["previous_text"]]).expand(5, -1)
        clean_image = matrix(temporal["clean_views"])
        text = matrix(md["text_features"])
        require(len(text) == 3, "original/sample/greedy text features")
        require(train_pids is not None and len(train_pids) == len(ids), "rank labels from verified Train identity")
        paired = positions[row]
        expected_positive = [i for i, pid in enumerate(train_pids) if pid == train_pids[paired]]
        require(md["paired_index"] == paired and md["positive_indices"] == expected_positive,
                "rank positive mask derived from Train PID, not policy output")
        mask = torch.tensor([i in expected_positive for i in range(len(ids))], dtype=torch.bool)
        require(mask.any() and not mask.all(), "rank needs positives and negatives")
        scores = text @ bank_features.double().T
        margins = scores[:, mask].max(1).values - scores[:, ~mask].max(1).values
        rewards = []
        for i, name in enumerate(("sampled", "greedy"), 1):
            values = evaluate(text[i:i + 1].expand(5, -1), previous_text, partner, clean_image)
            compare(md[name], values, "H " + name)
            reward = h[name + "_reward"]
            rank = margins[0] - margins[i]
            total = values["reward"].mean() + cfg["rank_weight"] * rank
            close(md["old_rewards_diagnostic_only"][i - 1]["R_rank"], rank, "raw native rank reward")
            close(reward["R_rank"], rank, "independent current-bank rank reward")
            close(reward["cosine_reward"], values["reward"].mean(), "H cosine reward")
            close(reward["total"], total, "actual H cosine plus rank reward")
            for k in ("push_cosine", "pull_cosine", "clean_image_cosine"):
                close(reward[k], values[k].mean(), "actual H Reward " + k)
            rewards.append(total)
        close(h["advantage"], rewards[0] - rewards[1], "SCST greedy baseline advantage")
        close(h["SCST_loss"], -float(h["advantage"]) * h["sequence_log_prob"], "actual SCST objective")
        h_steps += 1
    require(len(log["H"]) == len(log["h_orders"][0]), "all H coverage")
    if h_steps:
        require(previous_h == h_legacy_after, "final H legacy update matches round boundary")
    return {
        "G_passes_independently_recomputed": g_steps,
        "G_view_terms_independently_recomputed": 5 * g_steps,
        "H_steps_independently_recomputed": h_steps,
        "H_view_terms_independently_recomputed": 10 * h_steps,
        "candidate_count": len(anchors),
        "views": 5,
        "numeric_atol": ATOL,
        "numeric_rtol": RTOL,
        "max_absolute_scalar_difference": max_error,
        "image_budget_tolerance": 0,
        "neural_forward_backward_optimizer_JVP": 0,
    }


def audit_view_bank(root, ledger, c, smooth_settings: SmoothSettings):
    from pathlib import Path
    from tbps.artifacts import ArtifactStore, read_json
    from tbps.alternating.native_backend import assert_pixels
    from tbps.temporal_cosine.views import apply_views

    d = Path(root) / "B" / f"bank_{ledger['round']}"
    store = ArtifactStore(d, new_base=c["output_base"])
    all_features = []
    tv_levels = []
    mae_levels = []
    for i, (row, binding) in enumerate(zip(c["prototype"]["train_ids"], ledger["bank_view_inputs"])):
        store.verify(f"image_{i:04d}")
        v = torch.load(d / f"image_{i:04d}/data.pt", map_location="cpu", weights_only=True)
        md = read_json(d / f"image_{i:04d}/metadata.json")
        clean = torch.cat([v["original"], v["augmented_original"]])
        adv = torch.cat([v["adversarial"], v["augmented_adversarial"]])
        delta = torch.cat([v["effective_delta"], v["augmented_effective_delta"]])
        require(clean.shape == adv.shape == delta.shape == (5, 3, 384, 128), "complete latest RGB view pixels")
        require(torch.equal(apply_views(v["original"], md["view_recipe"]), clean), "exact CPU replay of augmentation")
        require(tree_sha(clean) == binding["input_sha256"] and digest(md["view_recipe"]) == binding["recipe_sha256"],
                "latest view input identities")
        for j in range(5):
            assert_pixels(clean[j:j + 1], adv[j:j + 1], delta[j:j + 1])
        require(tree_sha(v["view_features"]) == binding["feature_sha256"]
                and torch.equal(v["view_features"][:1], v["feature"]),
                "all latest view feature identities")
        tv_report = recompute_tv_cpu(clean, adv, smooth_settings)
        tv_levels.append(tv_report["tv_l1_levels"])
        mae_levels.append(tv_report["mae_rgb_levels"])
        all_features.append(v["view_features"])
    saved = torch.load(d / "completed/view_features.pt", map_location="cpu", weights_only=True)
    require(torch.equal(torch.stack(all_features), saved), "all latest view pixels/features ordered")
    return {
        "original_images": len(all_features),
        "total_view_images": 5 * len(all_features),
        "exact_recipe_pixel_replay": True,
        "all_views_Linf_max": max(max(x["view_linf"]) for x in ledger["bank_view_inputs"]),
        "bank_mean_mae_rgb_levels": sum(mae_levels) / len(mae_levels),
        "bank_mean_tv_l1_levels": sum(tv_levels) / len(tv_levels),
        "image_budget_tolerance": 0,
    }
