"""验证固定初始干净JVP语义与完整Push-Pull KL + SCST FP64独立重算审计。"""
from tbps.augmented_attraction.audit_math import audit_attraction as _baseline, audit_view_bank
from tbps.augmented_attraction.objectives import require


def audit_attraction(log, cfg, contracts, constraints, anchors, bank_features, view_bank, augmentation):
    require(cfg == {"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0}, "fixed standard Push-Pull weights")
    result = _baseline(log, cfg, contracts, constraints, anchors, bank_features, view_bank, augmentation)
    fixed_count = 0
    for g, cond in zip(log["G"], log["conditions"]):
        ev = cond["evidence"]
        require(ev["fixed_initial_JVP"] is True and ev["new_JVPs"] == 0, "every condition must freeze initial clean JVP")
        require(g["attraction"]["condition_identity"] == __import__("tbps.artifacts", fromlist=["digest"]).digest(cond["identity"]), "G condition binding")
        fixed_count += 1
    result["fixed_jvp"] = {
        "jvp_policy": "fixed_initial_clean_jvp_with_updated_adv_zt",
        "new_JVPs": 0,
        "conditions_checked": fixed_count,
    }
    return result
