"""Fixed-JVP + H-Sync 后端：G沿用初始干净JVP与当前z_t，H新增S_raw蒸馏与固定JVP属性奖励。"""
from contextlib import contextmanager
import torch
from tbps.artifacts import read_json
from tbps.alternating.contracts import require
from tbps.alternating.native_sources import native_session
from tbps.alternating.state import clone_tree
from tbps.fixed_jvp_aug.backend import FixedJVPBackend
from .h_sync import build_row_sync_target, train_step
from .sources import HSYNC_SETTINGS, JVP_POLICY


class FixedJVPHSyncBackend(FixedJVPBackend):
    def load_reward_inputs(self):
        require(self.c.get("jvp_policy") == JVP_POLICY, "fixed initial JVP policy required")
        require(self.c.get("h_sync") == HSYNC_SETTINGS, "locked H-Sync settings required")
        super().load_reward_inputs()
        hs = self.c["h_sync"]
        self.h_sync_targets = {
            row: build_row_sync_target(
                self.entries[row],
                self.gentries[row],
                gamma=hs["distill_gamma"],
                label_smoothing=hs["distill_label_smoothing"],
            )
            for row in self.p["samples"]
            if self.entries[row]["eligible"]
        }

    def h_update(self, row, bank):
        self.grant.validate(self.c, "smoke")
        require(bank == self.last_bank, "current G reward bank required")
        require(bank.g_state_sha256 == self.g_fingerprint(), "stale G parameters invalidate H partner bank")
        self.cursor["h_visits"] += 1
        e = self.entries[row]
        if not e["eligible"]:
            return {"row_id": row, "fixed_NOOP": True, "optimizer_steps_this_step": 0, "IRRA_text_samples": 0}
        self.h.requires_grad_(True)
        example = self.native.get("formal_training.data").example_from(e)
        query = self.catalog.get_train(row)
        index = self.p["train_ids"].index(row)

        def bind(k):
            return self.reward.bind(query, self.runtime, example, k)

        log, _ = train_step(
            self.native.get("phase4_training"),
            self.h,
            self.ha,
            example,
            self.sampler,
            bind,
            self.cursor["h_visits"],
            row,
            self.profile_cpu,
            self.current_view_features[index],
            self.h_sync_targets[row],
            self.c["h_sync"],
        )
        self.cursor["h_updates"] += 1
        log["bank_sha256"] = bank.adversarial_sha256
        log["attraction"].update(
            teacher_G_state=bank.g_state_sha256,
            anchor_sha256=self.anchor_sha,
            settings=dict(self.c["attraction"]),
            view_bank_sha256=self.view_bank_sha,
        )
        return log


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
        backend = FixedJVPHSyncBackend(c, bundle, grant, adapter)
        backend.native_session = session
        try:
            yield backend
        finally:
            backend.close()
