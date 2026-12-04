"""FP64 独立数学核验：G Push-Pull + Fixed-JVP，以及 H Push-Pull + S_raw 蒸馏 KL + 固定 JVP 属性破坏奖励。"""
import math
import torch
from torch.nn import functional as F
from tbps.artifacts import digest
from tbps.alternating.state import tree_sha
from tbps.augmented_attraction.audit_math import ATOL, RTOL, audit_view_bank
from tbps.augmented_attraction.objectives import require
from tbps.augmented_attraction.views import ViewSettings, recipe
from .sources import HSYNC_SETTINGS


def _recompute_distill_kl_fp64(raw_logits, target_probs, *, gamma, center_logits):
    x = torch.tensor(raw_logits, dtype=torch.float64)
    t = torch.tensor(target_probs, dtype=torch.float64)
    require(x.shape == t.shape and torch.isfinite(x).all() and (t > 0).all(), "finite logits and positive target")
    if len(x) <= 1:
        return 0.0, ([1.0] if len(x) == 1 else [])
    if center_logits:
        x = x - x.mean()
    s = F.softplus(x).clamp_min(1e-8)
    log_p = F.log_softmax(gamma * torch.log(s), dim=0)
    kl = float((t * (torch.log(t.clamp_min(1e-12)) - log_p)).sum())
    return kl, [float(v) for v in log_p.exp().tolist()]


def audit_attraction(log, cfg, contracts, constraints, anchors, bank_features, view_bank, augmentation, *, sync_targets=None, h_sync_cfg=None):
    hs = dict(h_sync_cfg or HSYNC_SETTINGS)
    require(cfg == {"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0}, "fixed standard Push-Pull weights")
    require(hs == HSYNC_SETTINGS, "locked H-Sync settings")
    require(
        anchors.ndim == 2 and bank_features.shape == anchors.shape and view_bank.shape == (len(anchors), 3, anchors.shape[1]),
        "all original ordered candidates and three partner views",
    )
    require(torch.equal(view_bank[:, 0], bank_features) and torch.isfinite(view_bank).all(), "exact original view bank and finite three views")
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
        require(item["row"] == row and item["recipe_sha256"] == digest(plan) and item["feature_sha256"] == tree_sha(view_bank[i]), "ordered bank views")
        require(len(item["view_linf"]) == 3 and all(math.isfinite(x) and 0 <= x <= 8 / 255 for x in item["view_linf"]), "all Bank view budget")
        bindings[row] = item

    c = F.normalize(anchors.double(), dim=1)
    max_error = 0.0
    g_steps = 0
    h_steps = 0

    def matrix(values):
        x = torch.tensor(values, dtype=torch.float64)
        require(x.ndim == 2 and x.shape[1] == c.shape[1] and torch.isfinite(x).all() and (x.norm(dim=1) > 0).all(), "complete finite feature vectors")
        return x

    def probs(x):
        return F.log_softmax(F.normalize(x, dim=1) @ c.T / cfg["temperature"], dim=1)

    def evaluate(current, clean, partner):
        pa, p0, pt = probs(current), probs(clean), probs(partner)
        pull = (pt.exp() * (pt - pa)).sum(1)
        push = (p0.exp() * (p0 - pa)).sum(1)
        baseline = (pt.exp() * (pt - p0)).sum(1)
        gain = baseline - pull
        reward = cfg["pull_weight"] * gain + cfg["push_weight"] * push
        return {
            "pull_kl": pull,
            "push_kl": push,
            "baseline_pull_kl": baseline,
            "pull_gain": gain,
            "reward": reward,
            "loss": -reward,
            "partner_cosine": F.cosine_similarity(current, partner, dim=1),
            "clean_cosine": F.cosine_similarity(current, clean, dim=1),
        }

    def close(actual, expected, label):
        nonlocal max_error
        a, b = float(actual), float(expected)
        require(math.isfinite(a) and math.isfinite(b), "finite " + label)
        max_error = max(max_error, abs(a - b))
        require(math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL), label)

    def compare(logged, values, label):
        require(len(logged["per_view"]) == 3, "all per-view terms present")
        for k, v in values.items():
            close(logged[k], v.mean(), label + " mean " + k)
            for j in range(3):
                close(logged["per_view"][j][k], v[j], label + " individual " + k)

    batch = []

    def flush():
        if not batch:
            return
        v = evaluate(
            matrix([z for row in batch for z in row[0]]),
            matrix([z for row in batch for z in row[1]]),
            matrix([row[2] for row in batch for _ in range(3)]),
        )
        for i, row in enumerate(batch):
            compare(row[3], {k: x[i * 3 : (i + 1) * 3] for k, x in v.items()}, "G")
        batch.clear()

    previous = log["G_before"]
    for g, condition, row in zip(log["G"], log["conditions"], log["g_orders"][0]):
        require(g["row_id"] == condition["row"] == row and g["G_before"] == previous, "G row/state continuity")
        require(g["K"] == len(condition["identity"]["selected_g_ids"]) and len(g["records"]) == g["K"] + 1 == g["optimizer_steps"], "original K+1 updates")
        ev = condition["evidence"]
        require(ev["fixed_initial_JVP"] is True and ev["new_JVPs"] == 0, "Fixed-JVP condition required")
        md = g["attraction"]
        require(
            md["settings"] == cfg
            and md["teacher_H_state"] == log["condition_H_state"]
            and md["anchor_sha256"] == anchor_sha
            and md["candidate_count"] == len(anchors),
            "current H/frozen anchors",
        )
        require(
            md["condition_identity"] == digest(condition["identity"]) and md["view_recipe"] == recipe(s, row, log["round"], 384, 128),
            "current H context and exact view recipe",
        )
        require(md["clean_view_sha256"] == bindings[row]["input_sha256"], "G and current Bank share exact augmented inputs")
        require(len(g["gradient_observations"]) == len(g["records"]), "actual gradient record coverage")
        clean = None
        for rec, obs in zip(g["records"], g["gradient_observations"]):
            v = rec["attraction"]
            require(rec["finite_gradients"] and rec["G_gradient_l2"] >= 0 and rec["cumulative_linf"] <= 8 / 255, "finite G/budget")
            require(
                v["phase"] == rec["phase"]
                and len(v["view_linf"]) == 3
                and all(math.isfinite(x) and 0 <= x <= 8 / 255 for x in v["view_linf"]),
                "all G views/phase/budget",
            )
            require(all(obs["record"][k] == x for k, x in rec.items() if k != "attraction"), "actual optimized G step")
            require(len(v["view_features"]) == len(v["clean_view_features"]) == 3 and v["image_feature"] == v["view_features"][0], "three complete view features")
            require(torch.equal(torch.tensor(v["clean_view_features"][0]), anchors[positions[row]]), "original clean anchor identity")
            if clean is None:
                clean = v["clean_view_features"]
            require(clean == v["clean_view_features"], "same clean view references across K+1")
            close(rec["global"], v["loss"], "view averaged Global")
            close(rec["total"], sum(g["weights"]["lambda_" + k] * rec[k] for k in ("global", "local", "retain")), "weighted G total")
            batch.append((v["view_features"], v["clean_view_features"], md["partner_text_feature"], v))
            g_steps += 1
            if len(batch) >= 32:
                flush()
        previous = g["G_after"]
    flush()
    require(previous == log["G_after"] and len(log["G"]) == len(log["conditions"]) == len(log["g_orders"][0]), "all G coverage")

    previous_h = None
    for h, row in zip(log["H"], log["h_orders"][0]):
        require(h["row_id"] == row, "H row identity")
        if h.get("fixed_NOOP"):
            require(h["optimizer_steps_this_step"] == 0 and h["IRRA_text_samples"] == 0, "original fixed NOOP")
            continue
        require(h["optimizer_steps_this_step"] == 1 and h["IRRA_text_samples"] == 3 and h["gradient_norm"] >= 0, "one H update/three texts")
        if previous_h is not None:
            require(h["H_state_sha256_before"] == previous_h, "H policy continuity")
        previous_h = h["H_state_sha256_after"]
        md = h["attraction"]
        require(
            md["settings"] == cfg
            and md["teacher_G_state"] == log["G_after"]
            and md["anchor_sha256"] == anchor_sha
            and md["candidate_count"] == len(anchors),
            "current G teacher and anchors",
        )
        require(md["view_bank_sha256"] == view_sha and md["R_sim_optimized"] is False and md["R_rank_optimized"] is False, "current three-view Bank")
        partner = matrix(md["partner_view_features"])
        require(torch.equal(partner.float(), view_bank[positions[row]]) and md["partner_image_feature"] == md["partner_view_features"][0], "H partner views exact")
        text = matrix(md["text_features"])
        require(len(text) == 3, "original/sample/greedy text features")

        sync_md = h["h_sync"]
        require(
            sync_md["distill_gamma"] == hs["distill_gamma"]
            and sync_md["distill_label_smoothing"] == hs["distill_label_smoothing"]
            and sync_md["distill_center_logits"] == hs["distill_center_logits"]
            and sync_md["distill_weight"] == hs["distill_weight"]
            and sync_md["attr_reward_weight"] == hs["attr_reward_weight"]
            and sync_md["attr_reward_mode"] == hs["attr_reward_mode"],
            "H-Sync metadata mismatch",
        )
        if sync_targets is not None:
            st = sync_targets[row]
            require(sync_md["K_G"] == st["K_G"] and sync_md["jvp_sha256"] == st["jvp_sha256"], "locked initial clean JVP identity")
            require(len(sync_md["target_probs"]) == len(st["target_probs_list"]), "distill target dim mismatch")
            for pa, pb in zip(sync_md["target_probs"], st["target_probs_list"]):
                close(pa, pb, "H target_probs vs upstream S_raw")
            v_hat = st["v_hat"].double()
            sw = st["score_weights"].double()
            k_g = st["K_G"]
        else:
            v_hat = None
            sw = None
            k_g = sync_md["K_G"]

        totals = []
        for i, name in enumerate(("sampled", "greedy"), 1):
            values = evaluate(text[i : i + 1].expand(3, -1), text[:1].expand(3, -1), partner)
            compare(md[name], values, "H " + name)
            reward = h[name + "_reward"]
            r_pp = values["reward"].mean()
            close(reward["pushpull_reward"], r_pp, "H pushpull reward")
            close(md[name]["pushpull_reward"], r_pp, "H diag pushpull reward")
            for k in ("pull_kl", "push_kl", "baseline_pull_kl", "pull_gain"):
                close(reward[k], values[k].mean(), "actual H Reward " + k)
            if v_hat is not None:
                dz = text[i] - text[0]
                r_attr = float((sw * (v_hat @ dz).abs()).sum()) if k_g > 0 else 0.0
                close(reward["attr_reward"], r_attr, "H fixed-JVP attr_reward")
                close(md[name]["attr_reward"], r_attr, "H diag attr_reward")
            else:
                r_attr = float(reward["attr_reward"])
            r_tot = float(r_pp) + hs["attr_reward_weight"] * r_attr
            close(reward["total"], r_tot, "H total_reward")
            close(md[name]["total_reward"], r_tot, "H diag total_reward")
            totals.append(r_tot)

        close(h["advantage"], totals[0] - totals[1], "SCST greedy baseline advantage")
        close(h["SCST_loss"], -float(h["advantage"]) * h["sequence_log_prob"], "actual SCST objective")
        exp_kl, exp_sp = _recompute_distill_kl_fp64(
            sync_md["raw_attr_logits"],
            sync_md["target_probs"],
            gamma=hs["distill_gamma"],
            center_logits=hs["distill_center_logits"],
        )
        close(h["distill_kl"], exp_kl, "H Scheme1 S_raw distill KL")
        require(len(sync_md["student_probs"]) == len(exp_sp), "student_probs dim")
        for pa, pb in zip(sync_md["student_probs"], exp_sp):
            close(pa, pb, "H student_probs")
        close(h["total_H_loss"], float(h["SCST_loss"]) + hs["distill_weight"] * float(h["distill_kl"]), "total H loss")
        h_steps += 1

    require(len(log["H"]) == len(log["h_orders"][0]), "all H coverage")
    return {
        "G_steps_independently_recomputed": g_steps,
        "G_view_terms_independently_recomputed": 3 * g_steps,
        "H_steps_independently_recomputed": h_steps,
        "H_view_terms_independently_recomputed": 6 * h_steps,
        "H_sync_distill_and_attr_recomputed": h_steps,
        "candidate_count": len(anchors),
        "views": 3,
        "numeric_atol": ATOL,
        "numeric_rtol": RTOL,
        "max_absolute_scalar_difference": max_error,
        "image_budget_tolerance": 0,
        "neural_forward_backward_optimizer_JVP": 0,
    }
