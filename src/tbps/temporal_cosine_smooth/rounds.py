"""Round execution loop recording dual-hash H endpoints and smooth sample-step accounting."""
from dataclasses import asdict
import hashlib
import time
from tbps.artifacts import FileRef, json_bytes, sha_file
from tbps.alternating.contracts import require
from tbps.alternating.state import clone_tree


def legacy_sha(state):
    digest = hashlib.sha256()
    for name, x in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str((tuple(x.shape), x.dtype)).encode())
        digest.update(x.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_rounds(b, journal, parent, rounds, *, start=0, stop_after=None, stop_requested=lambda: False):
    state = clone_tree(parent)
    b.restore_complete(state)
    cfg = b.training
    accum = bool(b.c["smooth_control"]["accumulate_sample_steps"])
    for index in range(start + 1, rounds + 1):
        begin = time.monotonic()
        journal.begin(index, state)
        b.begin_round(index)
        before = clone_tree(state["cursor"])
        gb = b.g_fingerprint()
        hb = b.h_fingerprint()
        h_legacy_before = legacy_sha(b.h.state_dict())
        counts_before = dict(b.counts)
        glog, hlog, gorders, horders = [], [], [], []

        b.enter_phase_rng("G")
        inactive_h = b.frozen_phase("H")
        b.leave_phase_rng("G")
        for gp in range(1, cfg["g_passes_per_round"] + 1):
            rows = b.orders(index, "G", gp)
            gorders.append(rows)
            require(len(rows) == len(set(rows)) and set(rows) == set(b.p["samples"]), "G pass full membership")
            b.progress("H_ROLLOUT", index, 0, len(rows))
            b.enter_phase_rng("H")
            traces = [b.h_rollout(b.public_text(row)) for row in rows]
            b.leave_phase_rng("H")
            require(b.h_fingerprint() == hb, "rollout updated H")
            b.progress("NEW_CONTEXT_JVP", index, 0, len(rows))
            conditions = [b.condition("B", row, trace) for row, trace in zip(rows, traces)]
            del traces
            b.enter_phase_rng("G")
            b.progress("G_TRAIN", index, 0, len(rows))
            for pos, (row, condition) in enumerate(zip(rows, conditions), 1):
                log = b.g_update(row, condition)
                expected_passes = condition.payload["K"] + 1
                expected_steps = 1 if accum else expected_passes
                require(log["serial_passes"] == expected_passes, "original K+1 serial passes")
                require(log["optimizer_steps"] == expected_steps, "expected G optimizer steps")
                log.update(row_id=row, pass_index=gp)
                glog.append(log)
                if pos % 32 == 0:
                    b.progress("G_TRAIN", index, pos, len(rows))
            b.leave_phase_rng("G")
            require(b.frozen_phase("H") == inactive_h, "G phase changed H or H Adam")
            del conditions

        inactive_h_after = b.frozen_phase("H")
        b.gs.step()
        g_end = time.monotonic()
        ga = b.g_fingerprint()
        b.progress("FULL_TRAIN_BANK", index, 0, 2048)
        bank = b.refresh_bank(b.p["train_ids"], "B", index)
        bank.validate(b.p["train_ids"], ga, index, "B",
                      space=b.p["source_space_sha256"], clean=b.p["clean_gallery_sha256"])
        b.install_new_reward_bank(bank)
        bank_end = time.monotonic()

        b.enter_phase_rng("H")
        inactive_g = b.frozen_phase("G")
        for hp in range(1, cfg["h_passes_per_round"] + 1):
            rows = b.orders(index, "H", hp)
            horders.append(rows)
            require(len(rows) == len(set(rows)) and set(rows) == set(b.p["samples"]), "H pass full membership")
            b.progress("H_SCST_TRAIN", index, 0, len(rows))
            for pos, row in enumerate(rows, 1):
                log = b.h_update(row, bank)
                log.update(row_id=row, pass_index=hp)
                hlog.append(log)
                if pos % 32 == 0:
                    b.progress("H_SCST_TRAIN", index, pos, len(rows))
            require(b.frozen_phase("G") == inactive_g, "H phase changed G or G Adam")
        b.leave_phase_rng("H")
        b.hs.step()

        state = b.complete_state(index)
        gu = sum(x["optimizer_steps"] for x in glog)
        hu = sum(x["optimizer_steps_this_step"] for x in hlog)
        require(
            state["cursor"] == {
                "round": index,
                "g_updates": before["g_updates"] + gu,
                "h_visits": before["h_visits"] + len(hlog),
                "h_updates": before["h_updates"] + hu,
            },
            "absolute update accounting",
        )
        h_legacy_after = legacy_sha(b.h.state_dict())
        ledger = {
            "round": index,
            "G_before": gb,
            "G_after": ga,
            "H_before": hb,
            "H_after": b.h_fingerprint(),
            "H_legacy_before": h_legacy_before,
            "H_legacy_after": h_legacy_after,
            "condition_H_state": hb,
            "G_changed": gb != ga,
            "H_changed": hb != b.h_fingerprint(),
            "start_cursor": before,
            "end_cursor": state["cursor"],
            "G": glog,
            "H": hlog,
            "g_orders": gorders,
            "h_orders": horders,
            "bank": asdict(bank),
            "conditions": b.conditions_log,
            "forward_counts_before": counts_before,
            "forward_counts_cumulative": dict(b.counts),
            "isolation": {
                "H_and_H_Adam_unchanged_during_G": True,
                "G_and_G_Adam_unchanged_during_H": True,
                "IRRA_reader_frozen": True,
                "inactive_gradients_none": True,
            },
            "isolation_fingerprints": {
                "inactive_H_before_G": inactive_h,
                "inactive_H_after_G": inactive_h_after,
                "inactive_G_before_H": inactive_g,
                "inactive_G_after_H": b.frozen_phase("G"),
            },
            "seconds": {
                "G_and_context": g_end - begin,
                "bank": bank_end - g_end,
                "H": time.monotonic() - bank_end,
                "total": time.monotonic() - begin,
            },
            "learning_rates": {"G": b.ga.param_groups[0]["lr"], "H": b.ha.param_groups[0]["lr"]},
        }
        journal.commit(index, state, ledger, b.bank_ref(index))
        if index % cfg["checkpoint_interval_rounds"] == 0 or index == rounds:
            p = journal.root / f"round_{index:04d}" / "manifest.json"
            journal.store.publish(
                f"checkpoint_{index:04d}",
                {"checkpoint.json": json_bytes({"round": index, "boundary": True,
                                                "state_manifest": asdict(FileRef(str(p), sha_file(p)))})},
                {"configuration": journal.config},
                sources=(FileRef(str(p), sha_file(p)),),
            )
        b.progress("ROUND_COMMITTED", index, len(glog), len(glog))
        print("GH_TEMPORAL_COSINE_SMOOTH_ROUND_COMPLETE", index, state["cursor"], ledger["seconds"], flush=True)
        if (stop_after is not None and index >= stop_after) or stop_requested():
            journal.stop_boundary(index)
            return state, False
    journal.finish(state, rounds)
    return state, True
