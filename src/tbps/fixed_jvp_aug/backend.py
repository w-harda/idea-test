"""固定初始干净JVP条件；仅对H改写后的对抗文本重编码z_t，不调用SlotReader与TextTransport JVP。"""
from contextlib import contextmanager
from dataclasses import asdict
import torch
from tbps.artifacts import FileRef, digest, json_bytes, read_json
from tbps.alternating.conditions import PreparedCondition
from tbps.alternating.contracts import Anchor, ConditionIdentity, require, text_sha
from tbps.alternating.native_sources import native_session, source_key
from tbps.alternating.state import clone_tree, tree_sha
from tbps.alternating.token_bridge import token_audit
from tbps.augmented_attraction.backend import AttractionBackend
from .sources import JVP_POLICY


class FixedJVPBackend(AttractionBackend):
    def load_reward_inputs(self):
        require(self.c.get("jvp_policy") == JVP_POLICY, "fixed initial JVP policy required")
        require(
            self.c["attraction"] == {"temperature": 0.07, "pull_weight": 1.0, "push_weight": 1.0},
            "standard Push-Pull attraction weights required",
        )
        super().load_reward_inputs()

    def condition(self, arm, row, trace):
        require(arm == "B", "fixed-JVP cooperative pass uses arm B control flow")
        original = self.original[row]
        anchors = tuple(
            Anchor(**{k: getattr(a, k) for k in Anchor.__dataclass_fields__})
            for a in self.instances[row]
        )
        pairs = {
            (a, b)
            for a, bs in self.native.get("constraints").CONFUSABLES.items()
            for b in bs
        }
        trace.validate(pairs)
        require(
            text_sha(trace.original)
            == original.identity.original_caption_sha256
            == original.identity.context_caption_sha256,
            "original condition identity",
        )
        require(len(anchors) == len(original.identity.selected_g_ids), "original G anchor coverage")
        mappings = tuple(trace.mapping(a) for a in anchors)
        orig_jvp_sha = tree_sha(original.payload["attribute_jvps"])
        orig_vlocal_sha = tree_sha(original.payload["v_local"])
        orig_zt_sha = tree_sha(original.payload["z_t"])

        if trace.original == trace.adversarial:
            ev = {
                "mode": "NOOP_identity_reuse",
                "parent_condition_key": original.identity.key,
                "action_sha256": trace.action_sha256,
                "new_JVPs": 0,
                "new_text_encodings": 0,
                "fixed_initial_JVP": True,
                "fresh_localization": False,
                "old_JVP_relabelled": False,
                "initial_attribute_jvps_sha256": orig_jvp_sha,
                "payload_attribute_jvps_sha256": orig_jvp_sha,
                "initial_v_local_sha256": orig_vlocal_sha,
                "payload_v_local_sha256": orig_vlocal_sha,
                "z_t_source": "original_clean_caption",
                "z_t_sha256": orig_zt_sha,
                "original_z_t_sha256": orig_zt_sha,
            }
            out = PreparedCondition(original.identity, original.payload, ev)
        else:
            ta = token_audit(self.bundle.probe, trace.adversarial)
            require(not ta["truncated"], "truncated adversarial caption unavailable")
            before_text = self.counts["IRRA_text"]
            before_reader = self.counts["reader"]
            before_jvp = self.counts["JVP"]
            with torch.no_grad():
                z_t = (
                    self.victim.encode_texts([trace.adversarial])
                    .detach()
                    .cpu()
                    .float()
                    .reshape(-1)
                    .clone()
                )
            require(self.counts["IRRA_text"] == before_text + 1, "expected 1 IRRA text encoding for adv z_t")
            require(self.counts["reader"] == before_reader == 0, "SlotReader must remain unused")
            require(self.counts["JVP"] == before_jvp == 0, "JVP recomputation must remain 0")

            identity_dict = {
                k: original.payload[k]
                for k in ("row_id", "image_rel_path", "caption_index", "split", "role", "pid", "caption")
            }
            identity_dict["caption"] = trace.adversarial
            ids = list(original.payload["selected_instance_ids"])
            scores = original.payload["S_raw"].tolist()
            weights = original.payload["score_weights"].tolist()
            payload = self.native.get("condition_schema").build(
                identity_dict,
                ids,
                scores,
                weights,
                original.payload["attribute_jvps"],
                z_t,
            )
            require(
                torch.equal(payload["attribute_jvps"], original.payload["attribute_jvps"]),
                "initial attribute_jvps must remain unchanged",
            )
            require(
                torch.equal(payload["v_local"], original.payload["v_local"]),
                "initial v_local must remain unchanged",
            )
            require(
                payload["selected_instance_ids"] == original.payload["selected_instance_ids"]
                and torch.equal(payload["S_raw"], original.payload["S_raw"])
                and torch.equal(payload["score_weights"], original.payload["score_weights"]),
                "initial attribute selection and weights must remain unchanged",
            )
            cond_identity = ConditionIdentity(
                text_sha(trace.original),
                text_sha(trace.adversarial),
                original.identity.selected_g_ids,
                original.identity.scores,
                original.identity.source_space_sha256,
                digest(mappings),
            )
            ev = {
                "mode": "fixed_initial_jvp_updated_zt",
                "parent_condition_key": original.identity.key,
                "action_sha256": trace.action_sha256,
                "context_caption_sha256": cond_identity.context_caption_sha256,
                "source_space_sha256": cond_identity.source_space_sha256,
                "new_JVPs": 0,
                "new_text_encodings": 1,
                "fixed_initial_JVP": True,
                "fresh_localization": False,
                "old_JVP_relabelled": False,
                "token_audit": ta,
                "initial_attribute_jvps_sha256": orig_jvp_sha,
                "payload_attribute_jvps_sha256": tree_sha(payload["attribute_jvps"]),
                "initial_v_local_sha256": orig_vlocal_sha,
                "payload_v_local_sha256": tree_sha(payload["v_local"]),
                "z_t_source": "current_H_adversarial_caption",
                "z_t_sha256": tree_sha(payload["z_t"]),
                "original_z_t_sha256": orig_zt_sha,
            }
            out = PreparedCondition(cond_identity, payload, ev)

        require(self.counts["JVP"] == 0 and self.counts["reader"] == 0, "zero JVP/reader invariant")
        evidence = {
            "row": row,
            "identity": asdict(out.identity),
            "evidence": out.evidence,
            "payload_content_sha256": tree_sha(out.payload),
        }
        self.store.publish(
            f"condition_{len(self.conditions_log):04d}",
            {"condition.pt": __import__("tbps.alternating.formal_state", fromlist=["tensor_bytes"]).tensor_bytes(out.payload), "evidence.json": json_bytes(evidence)},
            {"source": source_key(self.c), "condition": out.identity.key},
            sources=(FileRef(self.gentries[row]["tensor_path"], self.gentries[row]["tensor_sha256"]),),
        )
        self.conditions_log.append(evidence)
        return out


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
        backend = FixedJVPBackend(c, bundle, grant, adapter)
        backend.native_session = session
        try:
            yield backend
        finally:
            backend.close()
