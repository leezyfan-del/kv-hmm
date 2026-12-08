"""Read-only observations at the scheduler's first cache match and final output."""

import hashlib
import json
import logging
import sys
import time
import uuid
from array import array

logger = logging.getLogger(__name__)


def create_shadow_recorder(args, tp_rank, pp_rank):
    if not args.hmm_shadow_log or tp_rank or pp_rank:
        return None
    if args.dp_size != 1 or args.disaggregation_mode != "null":
        logger.warning("HMM shadow tracking requires one DP replica and colocated prefill/decode")
        return None
    try:
        from .runtime import ShadowRecorder

        return ShadowRecorder(args.hmm_shadow_log, args.hmm_shadow_model)
    except Exception:
        logger.exception("Could not start HMM shadow tracking")
        return None


def begin_observation(received, req, args, session=None):
    workflow_id = received.workflow_id or req.session_id
    if not workflow_id or req.sampling_params.max_new_tokens == 0:
        return None
    # Embedding-backed requests can carry placeholder token IDs. Those IDs
    # cannot identify the underlying KV content.
    if req.input_embeds is not None or req.multimodal_inputs is not None:
        return None
    generation = None
    if not received.workflow_id and session is not None:
        if session.hmm_generation is None:
            session.hmm_generation = uuid.uuid4().hex
        generation = session.hmm_generation
    return RequestObservation(
        workflow_id,
        "workflow" if received.workflow_id else "session",
        received.hmm_arrived_at if received.hmm_arrived_at is not None else time.time(),
        (args.model_path, args.revision, req.lora_id),
        generation,
    )


class RequestObservation:
    def __init__(self, workflow_id, identity_source, arrived_at, namespace, generation):
        self.workflow_id = workflow_id
        self.identity_source = identity_source
        self.arrived_at = arrived_at
        self.namespace = namespace
        self.session_generation = generation
        self.match = None
        self.active_prediction = None

    def prefix_id(self, token_ids):
        tokens = array("q", token_ids)
        if sys.byteorder != "little":
            tokens.byteswap()
        digest = hashlib.blake2b(digest_size=16)
        digest.update(json.dumps(self.namespace).encode() + b"\x00")
        digest.update(tokens)
        return digest.hexdigest()

    def record_active(self, model_sha256, decision, templates, tree, find_node):
        """Snapshot the admission-time forecast. All other roles have zero posterior."""
        try:
            probabilities = decision.next_probabilities
            targets = []
            for role in sorted(probabilities, key=probabilities.get, reverse=True)[:2]:
                target = {"agent": role, "probability": probabilities[role]}
                tokens = templates.get(role)
                if tokens:
                    node = find_node(tree, tokens)
                    mapped = 0
                    ancestor = node
                    while ancestor is not tree.root_node:
                        mapped += len(ancestor.key)
                        ancestor = ancestor.parent
                    target.update(template=self.prefix_id(tokens), template_tokens=len(tokens),
                                  mapped_tokens=mapped,
                                  node_id=node.id if node is not tree.root_node else None)
                targets.append(target)
            self.active_prediction = {
                "model_sha256": model_sha256,
                "clone_posterior": (decision.clone_posterior.tolist()
                                    if decision.clone_posterior is not None else None),
                "next_agents": probabilities, "top_targets": targets,
                "distances": decision.distances, "abstained": decision.abstained,
            }
        except Exception:
            logger.exception("Failed to record active HMM forecast")

    def capture(self, req):
        # The scheduler can match again after H2D, chunking, or retraction.
        # Later matches can include the request's own newly materialized KV.
        if self.match is not None:
            return
        try:
            device = len(req.prefix_indices)
            host = req.host_hit_length
            length = device + host
            if length > len(req.origin_input_ids):
                raise ValueError("initial match exceeds prompt length")
            if length:
                node = req.last_host_node if host else req.last_node
                prefix = self.prefix_id(req.origin_input_ids[:length])
                node_id = getattr(node, "id", None)
            else:
                prefix, node_id = "<miss>", None
            self.match = {
                "prefix": prefix,
                "matched_tokens": length,
                "device_matched_tokens": device,
                "host_matched_tokens": host,
                "node_id": node_id,
            }
        except Exception:
            # Disable tracking on this request, including subsequent matches.
            req.hmm_observation = None
            logger.exception("Failed to capture HMM prefix match")

    def finish(self, req, recorder):
        try:
            if self.match is None or req.finished_reason.is_error:
                return
            recorder.submit({
                **self.match,
                **({"active_prediction": self.active_prediction} if self.active_prediction is not None else {}),
                "rid": req.rid,
                "workflow_id": self.workflow_id,
                "identity_source": self.identity_source,
                "session_generation": self.session_generation,
                "agent_id": req.agent_id,
                "arrived_at": self.arrived_at,
                "finished_at": time.time(),
                "output_tokens": len(req.output_ids),
                "stop_reason": req.finished_reason.to_json()["type"],
            })
        except Exception:
            logger.exception("Failed to submit HMM request observation")
        finally:
            req.hmm_observation = None
