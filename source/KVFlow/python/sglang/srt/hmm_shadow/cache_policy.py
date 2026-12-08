"""Admission, retention and bounded lookahead for KVFlow's hierarchical radix cache."""
import logging
import json
import os
import time
from collections import Counter

from .agent_policy import AgentDistanceHMM, AgentReusePlanner

logger = logging.getLogger(__name__)


class HMMCachePolicy:
    branch_trace = None
    boundary_confirmations = 3

    def __init__(self, args):
        if (not args.enable_hierarchical_cache or args.enable_lora or args.dp_size != 1
                or args.tp_size != 1 or args.disaggregation_mode != "null"
                or args.hicache_storage_backend is not None):
            raise ValueError("--hmm-cache-model requires TP=DP=1 and colocated hierarchical KV cache")
        if args.pp_size > 1:
            from .pipeline import check_pipeline_args
            check_pipeline_args(args)
        model = AgentDistanceHMM.load(args.hmm_cache_model)
        self.planner = AgentReusePlanner(model, confidence=args.hmm_cache_confidence,
                                         idle_seconds=args.hmm_cache_idle_seconds)
        self.workflow_starts = None
        if (args.pp_size == 1 and args.hmm_cache_prefix_lookahead
                and "workflow_end_probabilities" in model.metadata):
            from .workflow_starts import WorkflowStartForecaster
            self.workflow_starts = WorkflowStartForecaster(model, args.hmm_cache_idle_seconds)
        self.trim = not args.hmm_cache_keep_tails and args.page_size == 1
        self.previous_prompt = {}
        self.prefix_lookahead = args.hmm_cache_prefix_lookahead
        self.templates = {}
        self.boundary_support = {}
        self.distances = {}
        self.pending_graph = None
        self.stats = Counter()
        path = os.getenv("KVFLOW_HMM_BRANCH_TRACE")
        self.branch_trace = open(path, "x", buffering=1) if path else None


    def reset(self):
        self.planner.reset()
        if self.workflow_starts is not None:
            self.workflow_starts.reset()
        self.previous_prompt.clear()
        self.templates.clear()
        self.boundary_support.clear()
        self.distances = {}
        self.pending_graph = None

    def graph_candidates(self, groups):
        """Refine ambiguous step-one graph edges, leaving certain deadlines intact.

        The graph-control API has no instance ID. Integrate over initial clones
        of the announced current agent instead of borrowing another session's state.
        """
        current, candidates = groups.get(0, []), groups.get(1, [])
        if len(current) != 1 or len(candidates) < 2:
            return groups
        model = self.planner.model
        if current[0] not in model.agents:
            return groups
        posterior = model.update(None, current[0])
        next_prob = (posterior @ model.transition).reshape(-1, model.clones).sum(axis=1)
        best = int(next_prob.argmax())
        target = model.agents[best]
        if target not in candidates or next_prob[best] < self.planner.confidence:
            return groups
        self.stats["graph_branches_skipped"] += len(candidates) - 1
        return {**groups, 1: [target]}

    def observe(self, scheduler, req, workflow_key, *, arrival=None):
        graph = self.pending_graph
        if graph is not None and graph.get(req.agent_id) == 0:
            self.pending_graph = None
        else:
            graph = None
        if req.agent_id is None or req.input_embeds is not None or req.multimodal_inputs:
            return
        if self.prefix_lookahead and req.agent_id in self.planner.model.agents:
            self.remember_template(req, standalone=not workflow_key)
        if not workflow_key:
            if self.workflow_starts is not None:
                self.workflow_starts.reset()
            return
        req.hmm_batch_eligible = True
        result = self.planner.observe(workflow_key, req.agent_id, graph, arrival=arrival)
        self.distances = result.distances
        if req.hmm_observation is not None:
            req.hmm_observation.record_active(self.planner.model.file_sha256, result, self.templates,
                                              scheduler.tree_cache, self.template_node)
        self.stats["observations"] += 1
        groups = {}
        for role, distance in result.distances.items():
            groups.setdefault(distance, []).append(role)
        # The version increment invalidates lazy node priorities in AgentManager.
        scheduler.agent_manager.update_agent_timestep(result.distances, groups)
        if not result.abstained:
            role = max(result.next_probabilities, key=result.next_probabilities.get)
            if graph is None or graph.get(role) in (0, 1):
                req.hmm_next_agent = role
            self.stats["confident"] += 1
        if self.prefix_lookahead:
            template = self.templates.get(req.agent_id)
            # Template stability and next-role uncertainty are separate. A
            # terminal role can have a well-established prompt boundary.
            if (self.trim and template and self.boundary_support[req.agent_id] >= self.boundary_confirmations
                    and len(template) < len(req.origin_input_ids)):
                req.hmm_retain_tokens = len(template)
                self.stats["bounded_admissions"] += 1
            ranked = sorted(result.next_probabilities, key=result.next_probabilities.get, reverse=True)
            if len(ranked) > 1:
                first, second = ranked[:2]
                p = result.next_probabilities
                if p[first] + p[second] >= 0.85 and p[second] >= 0.08:
                    if graph is None or graph.get(first) in (0, 1):
                        req.hmm_next_agent = first
                    if graph is None or graph.get(second) in (0, 1):
                        req.hmm_alternate_agent = second
            if self.workflow_starts is not None:
                targets = self.workflow_starts.observe(workflow_key, req.agent_id, result.clone_posterior,
                                                       arrival if arrival is not None else time.monotonic())
                if targets and graph is None and req.hmm_next_agent is None:
                    req.hmm_next_agent = targets[0]
                    if len(targets) > 1:
                        req.hmm_alternate_agent = targets[1]
                    req.hmm_workflow_start_prefetch = True
                    self.stats["workflow_start_forecasts"] += 1
            return
        if self.trim and result.next_probabilities:
            # Learn the reusable boundary from the actual token inputs. The
            # cache can be completely cold when we observe either request.
            prompt = req.origin_input_ids[:8192]
            old = self.previous_prompt.get(req.agent_id)
            self.previous_prompt[req.agent_id] = prompt
            if old is not None:
                common = 0
                for left, right in zip(old, prompt):
                    if left != right:
                        break
                    common += 1
                if common >= 32 and common < len(req.origin_input_ids) and not result.abstained:
                    req.hmm_retain_tokens = common
                    self.stats["bounded_admissions"] += 1

    def remember_template(self, req, standalone):
        # Role-level token templates can be learned on unlabelled warm traffic.
        # Such requests never advance a workflow's posterior.
        prompt = req.origin_input_ids[:8192]
        previous = self.previous_prompt.get(req.agent_id)
        self.previous_prompt[req.agent_id] = prompt
        if previous is None:
            return
        shared = 0
        for left, right in zip(previous, prompt):
            if left != right:
                break
            shared += 1
        if shared < 32:
            self.templates.pop(req.agent_id, None)
            self.boundary_support.pop(req.agent_id, None)
            return
        template = prompt[:shared]
        support = 1
        if template == self.templates.get(req.agent_id):
            support = min(self.boundary_confirmations, self.boundary_support[req.agent_id] + 1)
        if standalone and shared == len(previous) == len(req.origin_input_ids):
            # Repeated complete standalone prompts expose their boundary directly.
            support = self.boundary_confirmations
        self.templates[req.agent_id] = template
        self.boundary_support[req.agent_id] = support

    @staticmethod
    def template_node(tree, tokens):
        # Walk attached edges without touching recency or splitting Radix nodes.
        # If a compact edge extends past the proven boundary, use its parent.
        node, offset = tree.root_node, 0
        while offset < len(tokens):
            probe = tokens[offset:offset + tree.page_size]
            child = node.children.get(tree.get_child_key_fn(probe))
            if child is None:
                break
            end = offset + len(child.key)
            if end > len(tokens) or child.key != tokens[offset:end]:
                break
            node, offset = child, end
        return node

    def host_retention_scores(self, tree):
        """Score only the attached portion of each confidently predicted template."""
        scores = {}
        for role, distance in self.distances.items():
            score = self.planner.horizon + 1 - distance
            tokens = self.templates.get(role)
            if score <= 0 or not tokens:
                continue
            node = self.template_node(tree, tokens)
            while node is not tree.root_node and score > scores.get(node.id, 0):
                scores[node.id] = score
                node = node.parent
        if scores:
            self.stats["host_ranked_evictions"] += 1
        return scores

    def branch_snapshot(self, tree, role):
        template = self.templates.get(role, ())
        node = self.template_node(tree, template)
        segments = []
        while node is not tree.root_node:
            state = "host" if node.evicted else ("loading" if node.loading else "device")
            segments.append([node.id,len(node.key),state])
            node = node.parent
        return dict(role=role,segments=segments[::-1],
                    free=tree.token_to_kv_pool_allocator.available_size(), evictable=tree.evictable_size())

    def branch_event(self, req, event, **data):
        if not req.hmm_batch_eligible:
            return
        self.branch_trace.write(json.dumps(dict(rid=req.rid,agent=req.agent_id,time_ns=time.monotonic_ns(),
                                                event=event,workflow_start=getattr(req, "hmm_workflow_start_prefetch", False),**data))+"\n")

    def trace_prefetch(self, scheduler, req, role, alternate):
        if not self.branch_trace:
            return self._prefetch(scheduler, req, role, alternate)
        tree = scheduler.tree_cache
        before = self.branch_snapshot(tree, role)
        self.branch_event(req,"prefetch_before",alternate=alternate,state=before)
        n = self.stats["prefetch_tokens"]
        self._prefetch(scheduler,req,role,alternate)
        self.branch_event(req,"prefetch_after",alternate=alternate,state=self.branch_snapshot(tree,role),
                          submitted=self.stats["prefetch_tokens"]-n)

    def after_prefill(self, scheduler, req):
        role = req.hmm_next_agent
        req.hmm_next_agent = None
        if role is None or scheduler.server_args.disable_prefetch or scheduler.server_args.disable_kv_pf:
            return
        is_start = getattr(req, "hmm_workflow_start_prefetch", False)
        if is_start:
            previous_tokens = self.stats["prefetch_tokens"]
        self.trace_prefetch(scheduler, req, role, alternate=False)
        alternate = getattr(req, "hmm_alternate_agent", None)
        req.hmm_alternate_agent = None
        if alternate is not None:
            self.trace_prefetch(scheduler, req, alternate, alternate=True)
        if is_start:
            self.stats["workflow_start_prefetch_tokens"] += self.stats["prefetch_tokens"] - previous_tokens

    def _prefetch(self, scheduler, req, role, alternate):
        tree = scheduler.tree_cache
        nodes = scheduler.agent_manager.agent_to_last_nodes.get(role, ())
        # Ignore detached old branches. Choose the most recently matched path
        # for this role, including resident paths, so a warm role causes no I/O.
        template = self.templates.get(role) if self.prefix_lookahead else None
        if template:
            node = self.template_node(tree, template)
            if node is tree.root_node:
                return
        else:
            node = max((n for n in nodes if n is not tree.root_node and self._attached(tree, n)),
                       key=lambda n: (n.last_access_time, n.id), default=None)
        if node is None or not node.evicted or not node.backuped or node.loading:
            return
        free = tree.token_to_kv_pool_allocator.available_size()
        if alternate:
            # Spend bandwidth on a less likely sibling only for a verified
            # template with a short missing suffix or genuinely unused slots.
            missing = 0
            parent = node
            while parent is not tree.root_node and parent.evicted:
                missing += len(parent.key)
                parent = parent.parent
            if not template or missing > max(len(template) // 2, free):
                return
        available = free + tree.evictable_size()
        reserve = max(1, req.sampling_params.max_new_tokens - len(req.output_ids))
        loaded = tree.load_back(node, mem_quota=max(0, available - reserve), priority=2, check_reserve=True)
        if loaded is not None:
            self.stats["prefetches"] += 1
            self.stats["prefetch_tokens"] += len(loaded)
            tree.load_cache_event.set()
            logger.debug("[HMM] prefetch role=%s node=%s tokens=%s", role, node.id, len(loaded))

    @staticmethod
    def _attached(tree, node):
        while node is not tree.root_node:
            parent = node.parent
            if parent is None or not node.key or parent.children.get(tree.get_child_key_fn(node.key)) is not node:
                return False
            node = parent
        return True
