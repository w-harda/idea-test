"""Independent CPU training & Joint Test audit with dual-hash H verification and TV math audit."""
from pathlib import Path
from tbps.artifacts import ArtifactStore, FileRef, sha_file, read_json, json_bytes
from tbps.alternating.contracts import require
from tbps.alternating.state import tree_sha
from tbps.alternating.native_sources import native_session
from tbps.alternating.parents import no_optimizer_steps
from tbps.alternating.configured_audit import verify_bank
from .sources import load
from .settings import SmoothSettings
from .rounds import legacy_sha


def validate_action(action, contracts, constraints):
    example = contracts.from_text_spans(action["original"], action["attributes"])
    records = tuple(constraints.EditRecord(**{**x, "source_span": tuple(x["source_span"])}) for x in action["edits"])
    require(constraints.replay(example, records, action["budget_k"]) == action["adversarial"],
            "original Natural-K Unicode replay")
    words = [contracts.word_at(example.caption, x.position) for x in records]
    require(len(words) == len(set(words)) and len(words) <= action["budget_k"],
            "one character per selected/shared word")
    return len(words)


def audit(path, scope, endpoint=None):
    import torchvision.transforms.functional
    import time
    import resource
    started = time.monotonic()
    f, c = load(path, scope)
    smooth = SmoothSettings.from_dict(f["smooth_control"])
    import torch
    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(), "independent CPU process required")
    root = Path(f["outputs"][scope])
    store = ArtifactStore(root, new_base=f["output_base"])
    require(not list(root.glob("FAIL*")) and not store.pending(), "FAIL/pending retained")
    from .store import read_ledger
    endpoint = 1 if scope == "smoke" else (endpoint or 60)
    receipt = "generated" if endpoint == (1 if scope == "smoke" else 60) else "stopped_" + str(endpoint)
    store.verify(receipt)
    report = read_json(root / receipt / "report.json")
    require((report["complete"] or endpoint < 60 and report["cursor"]["round"] == endpoint)
            and report["frozen_sources"] and report["historical_G_H_loads"] == 0
            and report["configuration_sha256"] == sha_file(path),
            "complete fresh GPU receipt")
    store.verify("initial_state")
    initial = torch.load(root / "initial_state/state.pt", map_location="cpu", weights_only=False)
    proof = read_json(root / "initial_state/proof.json")
    require(initial["cursor"] == {"round": 0, "g_updates": 0, "h_visits": 0, "h_updates": 0}
            and not initial["G_Adam"]["state"] and not initial["H_Adam"]["state"]
            and proof["trained_checkpoint_loads"] == 0
            and initial["schedulers"] == {"G": None, "H": None}
            and proof.get("smooth_control") == f["smooth_control"],
            "fresh empty smooth initial state")
    require(tree_sha(initial["G"]) == proof["initial_G"] and tree_sha(initial["H"]) == proof["initial_H"],
            "fresh initial model fingerprints")
    if scope == "smoke":
        store.verify("dynamic_budget_probe")
        multi = read_json(root / "dynamic_budget_probe/report.json")
        require(multi["status"] == "ORIGINAL_DYNAMIC_K_MULTIWORD_PASS"
                and len(multi["changed_word_positions"]) >= 2, "multiword budget proof")
    require(endpoint == 1 if scope == "smoke" else endpoint in f["test_rounds"], "predeclared CPU audit endpoint")
    n = endpoint
    expected_passes = 27 if scope == "smoke" else 8068
    expected_g_updates = len(c["prototype"]["samples"]) if smooth.accumulate_sample_steps else expected_passes
    expected_h = 7 if scope == "smoke" else 2037
    bs = ArtifactStore(root / "boundaries", new_base=f["output_base"])
    ls = ArtifactStore(root / "ledgers", new_base=f["output_base"])
    bs.verify("completed" if n == (1 if scope == "smoke" else 60) else f"stopped_{n:04d}")
    previous_g = proof["initial_G"]
    previous_h = proof["initial_H"]
    previous_h_legacy = legacy_sha(initial["H"])
    prev = initial["cursor"]
    rows = []
    max_edits = 0
    outputs = 0
    from tbps.alternating.parents import cpu_restore_only
    allowed = list((root / "checkpoints").glob("round_*/*.pt")) + list((root / "boundaries").glob("round_*/state.pt"))
    allowed += list((root / "B").glob("bank_*/image_*/data.pt")) + list((root / "B").glob("bank_*/G_state/state.pt"))
    allowed += list((root / "B").glob("bank_*/completed/features.pt"))
    allowed += list((root / "B").glob("bank_*/completed/view_features.pt"))
    allowed += list((root / "ledgers").glob("round_*/bank_view_features.pt"))
    allowed += [root / "attraction_reference/anchors.pt"] + list((root / "ledgers").glob("round_*/bank_features.pt"))
    with cpu_restore_only(allowed), native_session(c) as session, no_optimizer_steps(), torch.no_grad():
        contracts = session.import_module("contracts")
        constraints = session.import_module("constraints")
        store.verify("attraction_reference")
        reference = read_json(root / "attraction_reference/identity.json")
        anchors = torch.load(root / "attraction_reference/anchors.pt", map_location="cpu", weights_only=True)
        require(reference["ordered_train_ids"] == c["prototype"]["train_ids"]
                and reference["settings"] == f["attraction"]
                and reference["clean_receipt"] == c["prototype"]["clean_gallery_sha256"]
                and reference["anchor_sha256"] == tree_sha(anchors),
                "fixed Train anchors/identity")
        for i in range(1, n + 1):
            ls.verify(f"round_{i:04d}")
            log = read_ledger(root / "ledgers" / f"round_{i:04d}/ledger.json")
            require(log["G_before"] == previous_g and log["H_before"] == previous_h
                    and log["H_legacy_before"] == previous_h_legacy and log["start_cursor"] == prev,
                    "continuous dual-hash updated-state chain")
            require(log["g_orders"] == [c["prototype"]["samples"]] and log["h_orders"] == [c["prototype"]["samples"]],
                    "fixed full data order")
            gu = sum(x["optimizer_steps"] for x in log["G"])
            sp = sum(x["serial_passes"] for x in log["G"])
            hu = sum(x["optimizer_steps_this_step"] for x in log["H"])
            require(sp == expected_passes and gu == expected_g_updates
                    and hu == expected_h and len(log["H"]) == len(c["prototype"]["samples"]),
                    "original pass and smooth update accounting")
            require(log["end_cursor"] == {
                "round": i,
                "g_updates": prev["g_updates"] + gu,
                "h_visits": prev["h_visits"] + len(log["H"]),
                "h_updates": prev["h_updates"] + hu,
            }, "zero-origin cumulative accounting")
            require(log["condition_H_state"] == previous_h and all(log["isolation"].values()),
                    "current H and freeze isolation")
            fp = log["isolation_fingerprints"]
            require(fp["inactive_H_before_G"] == fp["inactive_H_after_G"]
                    and fp["inactive_G_before_H"] == fp["inactive_G_after_H"],
                    "inactive Optimizer/model exact")
            require(log["bank"]["g_state_sha256"] == log["G_after"]
                    and log["bank"]["ordered_train_ids"] == c["prototype"]["train_ids"],
                    "current full G bank")
            for cond in log["conditions"]:
                ev = cond["evidence"]
                ident = cond["identity"]
                action = cond["G_rollout"]
                native = action["native_action"]
                if native.get("fixed_NOOP"):
                    require(action["original"] == action["adversarial"] and not action["edits"]
                            and action["K"] == 0, "qualified original G-context NOOP")
                else:
                    validate_action(native, contracts, constraints)
                from tbps.alternating.contracts import text_sha
                require(text_sha(action["original"]) == ident["original_caption_sha256"]
                        and text_sha(action["adversarial"]) == ident["context_caption_sha256"],
                        "G rollout/context caption SHA")
                if ident["original_caption_sha256"] != ident["context_caption_sha256"]:
                    require(ev["fresh_localization"] and ev["old_JVP_relabelled"] is False
                            and ev["new_JVPs"] == len(ident["selected_g_ids"]), "fresh context")
                    require(all(q["zero_exact"] and q["central_fd_relative_error"] <= 0.02 for q in ev["JVP_checks"]),
                            "real JVP/FD")
            for h in log["H"]:
                if h.get("fixed_NOOP"):
                    continue
                require(h["bank_sha256"] == log["bank"]["adversarial_sha256"], "H reward latest bank")
                for mode in ("sampled", "greedy"):
                    count = validate_action(h[mode], contracts, constraints)
                    max_edits = max(max_edits, count)
                    outputs += 1
            from .audit_math import audit_attraction
            bp = root / "ledgers" / f"round_{i:04d}/bank_features.pt"
            require(sha_file(bp) == log["bank_features_sha256"] == log["bank_manifest_snapshot"]["files_sha256"]["features.pt"],
                    "preserved original Bank feature bytes")
            bank_features = torch.load(bp, map_location="cpu", weights_only=True)
            require(tree_sha(bank_features) == log["bank"]["adversarial_sha256"], "all current-G Bank features exact")
            vp = root / "ledgers" / f"round_{i:04d}/bank_view_features.pt"
            require(sha_file(vp) == log["bank_view_features_sha256"] == log["bank_manifest_snapshot"]["files_sha256"]["view_features.pt"],
                    "sealed five-view Bank feature bytes")
            view_bank = torch.load(vp, map_location="cpu", weights_only=True)
            qualification = read_json(Path(c["prototype"]["history_root"]) / "qualification/train.json")["entries"]
            require([e["identity"]["row_id"] for e in qualification] == c["prototype"]["train_ids"],
                    "rank label source order")
            math_report = audit_attraction(
                log, f["attraction"], contracts, constraints, anchors, bank_features, view_bank,
                f["augmentation"], smooth, train_pids=[e["identity"]["pid"] for e in qualification],
                h_legacy_before=log["H_legacy_before"], h_legacy_after=log["H_legacy_after"],
            )
            previous_g, previous_h, previous_h_legacy, prev = (
                log["G_after"], log["H_after"], log["H_legacy_after"], log["end_cursor"]
            )
            rows.append({
                "round": i, "G_serial_passes": sp, "G_updates": gu, "H_updates": hu, "cursor": prev,
                "bank": log["bank"], "numeric_cosine_smooth_audit": math_report,
                "new_JVPs": sum(x["evidence"]["new_JVPs"] for x in log["conditions"]), "seconds": log["seconds"],
            })
            if i < n:
                bs.verify(f"retired_{i:04d}")
                retired = read_json(bs.root / f"retired_{i:04d}/retirement.json")
                require(retired["bank_manifest"] == log["bank_manifest_snapshot"], "retired Bank identity exact")
                require(not (root / "boundaries" / f"round_{i:04d}").exists(), "old full state retention")
        bs.verify(f"round_{n:04d}")
        last = torch.load(root / "boundaries" / f"round_{n:04d}/state.pt", map_location="cpu", weights_only=False)
        require(last["cursor"] == prev and tree_sha(last["G"]) == previous_g
                and tree_sha(last["H"]) == previous_h and legacy_sha(last["H"]) == previous_h_legacy,
                "latest dual-hash resume state")
        from tbps.ablations.gv2_epoch_state import adam_steps
        require(adam_steps(last["G_Adam"]) == [prev["g_updates"]] and max(adam_steps(last["H_Adam"])) == prev["h_updates"],
                "latest dual Adam steps")
        require(last["schedulers"] == {"G": None, "H": None}
                and last["training_configuration"] == c["training_configuration"],
                "full configuration/Scheduler settings")
        latest_log = read_ledger(root / "ledgers" / f"round_{n:04d}/ledger.json")
        bank = verify_bank(root, latest_log, c)
        from .audit_math import audit_view_bank
        bank["augmentation"] = audit_view_bank(root, latest_log, c, smooth)
        for i in ([1] if scope == "smoke" else [x for x in f["test_rounds"] if x <= n]):
            cp = ArtifactStore(root / "checkpoints", new_base=f["output_base"])
            cp.verify(f"round_{i:02d}")
            log = read_ledger(root / "ledgers" / f"round_{i:04d}/ledger.json")
            for side in ("G", "H"):
                value = torch.load(root / "checkpoints" / f"round_{i:02d}" / (side + ".pt"),
                                   map_location="cpu", weights_only=False)
                require(value["schema"] == "gh-temporal-cosine-smooth-aug5-eval-weight-1"
                        and value["round"] == i and value["model"] == side
                        and value["configuration_sha256"] == sha_file(path)
                        and value["smooth_control"] == f["smooth_control"]
                        and value["training_ledger_sha256"] == sha_file(root / "ledgers" / f"round_{i:04d}/ledger.json")
                        and tree_sha(value["state_dict"]) == log[side + "_after"],
                        "paired evaluation Checkpoint identity")
                if side == "H":
                    require(legacy_sha(value["state_dict"]) == log["H_legacy_after"],
                            "paired evaluation H checkpoint legacy SHA")

    require(report["counts"]["G_reference"] == 5 * n * len(c["prototype"]["samples"]),
            "previous-G reference forward accounting")
    require(report["counts"]["G"] == 5 * n * (expected_passes + 2048), "actual five-view G forwards")
    require(report["counts"]["IRRA_image"] == 5 * n * (expected_passes + 2048 + 2 * len(c["prototype"]["samples"])),
            "actual clean/adversarial five-view image encodings")
    result = {
        "status": "GH_TEMPORAL_COSINE_SMOOTH_AUG_" + scope.upper() + "_CPU_AUDIT_PASS",
        "configuration_sha256": sha_file(path),
        "smooth_control": f["smooth_control"],
        "rounds": rows,
        "fresh_initialization": proof,
        "word_budget": "original Dynamic-K; each native word <=1 character",
        "maximum_observed_H_edited_words": max_edits,
        "H_action_outputs_checked": outputs,
        "latest_bank_audit": bank,
        "rolling_old_tensor_audit": "sealed ledgers/retirement manifests; latest tensors independently checked",
        "not_Test_metrics": True,
        "elapsed_seconds": time.monotonic() - started,
        "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "rounds_covered": n,
        "cursor": prev,
        "attraction_math_checked": True,
        "tv_math_checked": True,
        "dual_hash_H_checked": True,
    }
    ArtifactStore(Path(f["audits"][scope]) if scope == "smoke" else Path(f["audits"][scope]) / f"round_{n:02d}",
                  new_base=f["output_base"]).publish("completed", {"report.json": json_bytes(result)},
                                                     {"configuration": sha_file(path), "scope": scope})
    return result


def audit_test(path, round_index, *, smoke=False):
    import torchvision.transforms.functional
    f, c = load(path, "test")
    import torch
    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(), "separate CPU Test audit")
    from .evaluation import manifest_for
    from tbps.alternating.native_backend import assert_pixels
    from tbps.engines.metrics import ranking
    from tbps.alternating.parents import cpu_restore_only
    root = Path(f["test_output"]) / ("smoke" if smoke else f"round_{round_index:02d}")
    store = ArtifactStore(root, new_base=f["output_base"])
    require(not (root / "FAIL").exists(), "Test failure retained")
    store.verify("completed")
    summary = read_json(root / "completed/summary.json")
    require(summary["round"] == round_index and summary["configuration_sha256"] == sha_file(path)
            and summary["frozen_Target"], "Test paired endpoint/protocol")
    manifest = manifest_for(c, smoke)
    attack = ArtifactStore(root / "attack", new_base=f["output_base"])
    attack.verify("completed")
    engine = ArtifactStore(root / "results", new_base=f["output_base"])
    engine.verify("engine")
    protocol = read_json(root / "results/engine/protocol.json")
    require(protocol["modes"] == ["Joint"] and protocol["query_chunk"] == 128
            and protocol["dataset_manifest"] == __import__("json").loads(json_bytes(__import__("dataclasses").asdict(manifest))),
            "same native Joint protocol")
    allowed = list((root / "attack").glob("image_*/data.pt")) + [root / "results/engine/scores/Joint.pt"]
    max_linf = 0.0
    max_edits = 0
    with cpu_restore_only(allowed), native_session(c) as session:
        contracts = session.import_module("contracts")
        constraints = session.import_module("constraints")
        for i, g in enumerate(manifest.gallery):
            attack.verify(f"image_{i:04d}")
            v = torch.load(root / "attack" / f"image_{i:04d}/data.pt", map_location="cpu", weights_only=True)
            assert_pixels(v["original"], v["adversarial"], v["effective_delta"])
            max_linf = max(max_linf, float(v["effective_delta"].double().abs().max()))
        for i, q in enumerate(manifest.queries):
            attack.verify(f"text_{i:04d}")
            a = read_json(root / "attack" / f"text_{i:04d}/action.json")
            require(a["original"] == q.caption and a["adversarial"] == a["native_action"]["adversarial"],
                    "Test original Caption binding")
            max_edits = max(max_edits, validate_action(a["native_action"], contracts, constraints))
        scores = torch.load(root / "results/engine/scores/Joint.pt", map_location="cpu", weights_only=True)
        values, _ = ranking(scores, manifest.evaluation_identity())
        require(all(values[k] == v for k, v in summary["metrics"].items()), "independent native ranking")
    result = {
        "status": "GH_TEMPORAL_COSINE_SMOOTH_AUG_JOINT_TEST_CPU_AUDIT_PASS",
        "round": round_index,
        "scope": "smoke" if smoke else "official_test",
        "configuration_sha256": sha_file(path),
        "gallery": len(manifest.gallery),
        "query": len(manifest.queries),
        "max_Linf": max_linf,
        "maximum_edited_words": max_edits,
        "metrics": summary["metrics"],
        "native_ranking_exact": True,
    }
    ArtifactStore(root / "cpu_audit", new_base=f["output_base"]).publish(
        "completed", {"report.json": json_bytes(result)},
        {"configuration": sha_file(path), "round": round_index},
        sources=(FileRef(str(root / "completed/manifest.json"), sha_file(root / "completed/manifest.json")),),
    )
    return result
