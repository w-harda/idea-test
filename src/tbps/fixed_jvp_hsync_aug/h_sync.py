"""H侧双重属性同步：方案1(S_raw重要性KL蒸馏) + 方案2A(零额外前向固定JVP破坏奖励)。"""
from dataclasses import dataclass, asdict
import math
import torch
from torch.nn import functional as F
from tbps.artifacts import read_json
from tbps.alternating.contracts import Anchor, require
from tbps.alternating.state import tree_sha
from tbps.augmented_attraction.objectives import scalars


@dataclass(frozen=True)
class SyncedAlignmentReward:
    total: float
    pushpull_reward: float
    attr_reward: float
    pull_kl: float
    push_kl: float
    baseline_pull_kl: float
    pull_gain: float


def build_row_sync_target(entry_qual, g_entry, *, gamma=3.0, label_smoothing=0.05):
    require(entry_qual["eligible"], "sync target requires eligible train row")
    md = read_json(g_entry["metadata_path"])
    pt = torch.load(g_entry["tensor_path"], map_location="cpu", weights_only=True)
    h_attrs = [Anchor(**a) for a in entry_qual["attributes"]]
    m = len(h_attrs)
    require(m >= 1, "eligible row must contain attributes")
    ranked = md["source_selection"]["ranked_attributes"]
    raw_scores = [0.0] * m
    matched_indices = []
    for a in ranked:
        anc = Anchor(**{k: a[k] for k in Anchor.__dataclass_fields__})
        hits = [idx for idx, b in enumerate(h_attrs) if anc == b]
        require(len(hits) == 1, "unique Anchor mapping from G ranked_attributes to H attributes")
        idx = hits[0]
        s = float(a["S_raw"])
        require(math.isfinite(s) and s > 0.0, "positive finite S_raw required")
        raw_scores[idx] = s
        matched_indices.append(idx)
    p_raw = torch.zeros(m, dtype=torch.float64)
    if matched_indices:
        peak = max(math.log(raw_scores[idx]) for idx in matched_indices)
        u = [math.exp(gamma * (math.log(raw_scores[idx]) - peak)) for idx in matched_indices]
        total = math.fsum(u)
        for idx, val in zip(matched_indices, u):
            p_raw[idx] = val / total
    else:
        p_raw.fill_(1.0 / m)
    p_target = (1.0 - label_smoothing) * p_raw + label_smoothing / m
    require(math.isclose(float(p_target.sum()), 1.0, abs_tol=1e-9), "target distribution sums to 1")
    jvps = pt["attribute_jvps"].detach().float().clone()
    weights = pt["score_weights"].detach().float().clone()
    k_g = int(pt["K"])
    if k_g > 0:
        norms = jvps.norm(dim=1, keepdim=True)
        require((norms > 0).all(), "nonzero attribute JVPs required")
        v_hat = (jvps / norms).clone()
    else:
        v_hat = jvps.clone()
    return {
        "row_id": g_entry["row_id"],
        "K_G": k_g,
        "target_probs": p_target.float(),
        "target_probs_list": [float(x) for x in p_target.tolist()],
        "raw_s_scores": raw_scores,
        "v_hat": v_hat,
        "score_weights": weights,
        "jvp_sha256": tree_sha(jvps),
    }


def distill_kl_loss(policy, example, target_probs, *, gamma=3.0, center_logits=True):
    _, _, attrs = policy(example)
    attr_logits = policy.attribute_head(attrs).flatten()
    m = int(attr_logits.numel())
    if m <= 1:
        return attr_logits.sum() * 0.0, [float(x) for x in attr_logits.detach().tolist()], ([1.0] if m == 1 else [])
    centered = attr_logits - attr_logits.mean() if center_logits else attr_logits
    s = F.softplus(centered).clamp_min(1e-8)
    log_p_h = F.log_softmax(gamma * torch.log(s), dim=0)
    t = target_probs.to(device=log_p_h.device, dtype=log_p_h.dtype)
    require(t.shape == log_p_h.shape and bool((t > 0).all()), "positive matching distill target probs")
    kl = (t * (torch.log(t.clamp_min(1e-12)) - log_p_h)).sum()
    return kl, [float(x) for x in attr_logits.detach().cpu().tolist()], [float(x) for x in log_p_h.exp().detach().cpu().tolist()]


class SyncedBoundAlignmentReward:
    def __init__(self, base, profile, partner_image, sync_target, attr_reward_weight):
        self.base, self.runtime, self.profile = base, base.runtime, profile
        self.partner = partner_image.detach().clone()
        self.sync_target = sync_target
        self.attr_reward_weight = float(attr_reward_weight)

    def evaluate_many(self, original, variants):
        raw = self.base.evaluate_many(original, variants)
        self.features = self.base.features.detach().clone()
        require(len(self.features) == 3 and len(raw) == 2, "original/sample/greedy only")
        require(self.partner.shape == (3, self.features.shape[1]), "three current paired G image views")
        self.raw_rewards = [asdict(v) for v in raw]
        self.alignment = []
        rewards = []
        clean_feat = self.features[0].double()
        v_hat = self.sync_target["v_hat"].double()
        w = self.sync_target["score_weights"].double()
        k_g = self.sync_target["K_G"]
        for current in self.features[1:]:
            terms = self.profile.terms(current[None].expand(3, -1), self.features[:1].expand(3, -1), self.partner)
            values = scalars(terms)
            values["per_view"] = [scalars({k: v[j : j + 1] for k, v in terms.items()}) for j in range(3)]
            if k_g > 0:
                dz = current.double() - clean_feat
                r_attr = float((w * (v_hat @ dz).abs()).sum())
            else:
                r_attr = 0.0
            r_pushpull = float(values["reward"])
            r_total = r_pushpull + self.attr_reward_weight * r_attr
            values["pushpull_reward"] = r_pushpull
            values["attr_reward"] = r_attr
            values["attr_reward_weight"] = self.attr_reward_weight
            values["total_reward"] = r_total
            self.alignment.append(values)
            rewards.append(
                SyncedAlignmentReward(
                    total=r_total,
                    pushpull_reward=r_pushpull,
                    attr_reward=r_attr,
                    pull_kl=values["pull_kl"],
                    push_kl=values["push_kl"],
                    baseline_pull_kl=values["baseline_pull_kl"],
                    pull_gain=values["pull_gain"],
                )
            )
        return tuple(rewards)

    def diagnostics(self):
        return {
            **self.base.diagnostics(),
            "attraction": {
                "sampled": self.alignment[0],
                "greedy": self.alignment[1],
                "old_rewards_diagnostic_only": self.raw_rewards,
                "R_sim_optimized": False,
                "R_rank_optimized": False,
                "objective": "pull_current_G_image_push_original_text_plus_fixed_jvp_attr",
                "candidate_count": len(self.profile.anchors),
                "text_features": self.features.tolist(),
                "partner_image_feature": self.partner[0].tolist(),
                "partner_view_features": self.partner.tolist(),
            },
        }


def train_step(phase, policy, optimizer, example, sampler, bind_reward, step, row_id, profile, partner_image, sync_target, h_sync_cfg):
    phase.check_optimizer(policy, optimizer)
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("H log-prob must retain ordinary autograd graph")
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    before = {k: p.detach().clone() for k, p in policy.named_parameters()}
    h_before = phase.state_sha(policy)
    with torch.no_grad():
        greedy = policy.rollout(example, "greedy")
    sampled = policy.rollout(example, "sample", generator=sampler)
    if sampled.budget_k != greedy.budget_k or not sampled.log_prob.requires_grad:
        raise ValueError("H sampling/autograd contract mismatch")
    for out in (sampled, greedy):
        if phase.replay(example, out.edits, out.budget_k) != out.adversarial:
            raise ValueError("current H Unicode trace mismatch")
    evaluator = SyncedBoundAlignmentReward(bind_reward(sampled.budget_k), profile, partner_image, sync_target, h_sync_cfg["attr_reward_weight"])
    sr, gr = evaluator.evaluate_many(example.caption, (sampled.adversarial, greedy.adversarial))
    scst_l, advantage = phase.scst_loss(sampled.log_prob, sr.total, gr.total)
    distill_l, raw_logits, student_probs = distill_kl_loss(
        policy,
        example,
        sync_target["target_probs"],
        gamma=h_sync_cfg["distill_gamma"],
        center_logits=h_sync_cfg["distill_center_logits"],
    )
    distill_w = float(h_sync_cfg["distill_weight"])
    total_loss = scst_l + distill_w * distill_l
    total_loss.backward()
    grads = {n: p.grad for n, p in policy.named_parameters() if p.grad is not None}
    if not grads or any(not torch.isfinite(x).all() for x in grads.values()):
        raise ValueError("missing/nonfinite H gradients")
    gradient = math.sqrt(sum(float(x.double().square().sum()) for x in grads.values()))
    group_grads = {}
    for prefix in ("attribute_head", "position_head", "replacement_head", "byte_embedding", "encoder"):
        group_grads[prefix] = math.sqrt(sum(float(x.double().square().sum()) for n, x in grads.items() if n.startswith(prefix + ".")))
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("nonfinite updated H parameter")
    changes = [(p.detach().double() - before[n].double()) for n, p in policy.named_parameters()]
    log = {
        "step": step,
        "row_id": row_id,
        "H_state_sha256_before": h_before,
        "H_state_sha256_after": phase.state_sha(policy),
        "sampled_reward": asdict(sr),
        "greedy_reward": asdict(gr),
        "advantage": float(advantage),
        "SCST_loss": float(scst_l.detach()),
        "distill_kl": float(distill_l.detach()),
        "distill_weight": distill_w,
        "total_H_loss": float(total_loss.detach()),
        "sequence_log_prob": float(sampled.log_prob.detach()),
        "gradient_norm": gradient,
        "group_gradient_norm": group_grads,
        "parameter_delta_l2": math.sqrt(sum(float(x.square().sum()) for x in changes)),
        "parameter_delta_max_abs": max(float(x.abs().max()) for x in changes),
        "K": sampled.budget_k,
        "sampled": sampled.record(),
        "greedy": greedy.record(),
        "sampled_action_stats": phase.action_stats(sampled),
        "greedy_action_stats": phase.action_stats(greedy),
        "optimizer_steps_this_step": 1,
        "h_sync": {
            "K_G": sync_target["K_G"],
            "jvp_sha256": sync_target["jvp_sha256"],
            "target_probs": sync_target["target_probs_list"],
            "student_probs": student_probs,
            "raw_attr_logits": raw_logits,
            "distill_gamma": float(h_sync_cfg["distill_gamma"]),
            "distill_label_smoothing": float(h_sync_cfg["distill_label_smoothing"]),
            "distill_center_logits": bool(h_sync_cfg["distill_center_logits"]),
            "distill_weight": distill_w,
            "attr_reward_weight": float(h_sync_cfg["attr_reward_weight"]),
            "attr_reward_mode": h_sync_cfg["attr_reward_mode"],
        },
        **evaluator.diagnostics(),
    }
    evaluator.runtime.assert_frozen()
    return log, evaluator.features.detach().clone()
