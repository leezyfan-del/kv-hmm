"""Admission, retention and bounded lookahead for KVFlow's hierarchical radix cache."""
import heapq
import logging
import json
import os
import time
from collections import Counter, OrderedDict, defaultdict, deque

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
                and ("workflow_end_probabilities" in (model.metadata or {})
                     or (len(model.agents) >= 3 and hasattr(model, "transition")))):
            from .workflow_starts import WorkflowStartForecaster
            self.workflow_starts = WorkflowStartForecaster(model, args.hmm_cache_idle_seconds)
        self.trim = not args.hmm_cache_keep_tails and args.page_size == 1
        self.previous_prompt = {}
        self.prefix_lookahead = args.hmm_cache_prefix_lookahead
        self.templates = {}
        self.boundary_support = {}
        self._role_prompts = defaultdict(lambda: deque(maxlen=4))
        self._role_template_supports = defaultdict(OrderedDict)
        self.queued_agents = {}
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
        self._role_prompts.clear()
        self._role_template_supports.clear()
        self.queued_agents.clear()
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

    def _under_device_pressure(self, tree, free_ratio_threshold: float = 0.25) -> bool:
        if tree is None:
            return True
        alloc = getattr(tree, "token_to_kv_pool_allocator", None)
        if alloc is None:
            return True
        if getattr(tree, "_backed_eviction_count", 0) > 0:
            return True
        avail = alloc.available_size()
        headroom = avail + tree.evictable_size()
        cap = getattr(alloc, "size", None) or (headroom + tree.protected_size())
        if cap < 4096:
            return True
        return headroom < free_ratio_threshold * cap

    def observe(self, scheduler, req, workflow_key, *, arrival=None):
        agent_id = req.agent_id
        if agent_id is None and req.input_embeds is None and not req.multimodal_inputs and scheduler is not None:
            node = self.template_node(scheduler.tree_cache, req.origin_input_ids[:min(len(req.origin_input_ids) - 1, 512)])
            if node is not scheduler.tree_cache.root_node:
                depth = 0
                cur = node
                while cur is not scheduler.tree_cache.root_node:
                    depth += len(cur.key)
                    cur = cur.parent
                if depth >= 32:
                    agent_id = f"__prefix_{node.id}"
                    req.hmm_inferred_agent = agent_id

        graph = self.pending_graph
        if graph is not None and graph.get(agent_id) == 0:
            self.pending_graph = None
        else:
            graph = None
        if agent_id is None or req.input_embeds is not None or req.multimodal_inputs:
            return
        if self.prefix_lookahead and agent_id in self.planner.model.agents:
            self.remember_template(req, standalone=not workflow_key, agent_id=agent_id)
        if not workflow_key:
            if self.workflow_starts is not None:
                self.workflow_starts.reset()
            return
        req.hmm_batch_eligible = True
        result = self.planner.observe(workflow_key, agent_id, graph, arrival=arrival)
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
        top_two = heapq.nlargest(2, result.next_probabilities.items(), key=lambda kv: kv[1])
        if not result.abstained and top_two:
            role = top_two[0][0]
            if graph is None or graph.get(role) in (0, 1):
                req.hmm_next_agent = role
            self.stats["confident"] += 1
        if self.prefix_lookahead:
            template = self.templates.get(agent_id)
            # Template stability and next-role uncertainty are separate. A
            # terminal role can have a well-established prompt boundary.
            if (self.trim and template and self.boundary_support[agent_id] >= self.boundary_confirmations
                    and len(template) < len(req.origin_input_ids)
                    and self._under_device_pressure(scheduler.tree_cache if scheduler is not None else None, 0.25)):
                req.hmm_retain_tokens = len(template)
                self.stats["bounded_admissions"] += 1
            if len(top_two) > 1:
                (first, p_first), (second, p_second) = top_two[0], top_two[1]
                alt_thresh = float((self.planner.model.metadata or {}).get("alt_prefetch_threshold", 0.30))
                if p_first >= 0.75:
                    if graph is None or graph.get(first) in (0, 1):
                        req.hmm_next_agent = first
                elif p_first + p_second >= 0.85 and p_second >= alt_thresh:
                    if graph is None or graph.get(first) in (0, 1):
                        req.hmm_next_agent = first
                    if graph is None or graph.get(second) in (0, 1):
                        req.hmm_alternate_agent = second
                        req.hmm_alternate_prob = p_second
            if self.workflow_starts is not None:
                targets = self.workflow_starts.observe(workflow_key, agent_id, result.clone_posterior,
                                                       arrival if arrival is not None else time.monotonic())
                if targets and graph is None and req.hmm_next_agent is None:
                    req.hmm_next_agent = targets[0]
                    if len(targets) > 1:
                        req.hmm_alternate_agent = targets[1]
                        req.hmm_alternate_prob = 0.45
                    req.hmm_workflow_start_prefetch = True
                    self.stats["workflow_start_forecasts"] += 1
            return
        if self.trim and result.next_probabilities:
            # Learn the reusable boundary from the actual token inputs. The
            # cache can be completely cold when we observe either request.
            prompt = req.origin_input_ids[:8192]
            old = self.previous_prompt.get(agent_id)
            self.previous_prompt[agent_id] = prompt
            if old is not None:
                common = 0
                for left, right in zip(old, prompt):
                    if left != right:
                        break
                    common += 1
                if (common >= 32 and common < len(req.origin_input_ids) and not result.abstained
                        and self._under_device_pressure(scheduler.tree_cache if scheduler is not None else None, 0.25)):
                    req.hmm_retain_tokens = common
                    self.stats["bounded_admissions"] += 1

    def remember_template(self, req, standalone, agent_id=None):
        # Role-level token templates can be learned on unlabelled warm traffic.
        # Such requests never advance a workflow's posterior.
        if agent_id is None:
            agent_id = req.agent_id
        prompt = req.origin_input_ids[:8192]
        confirmed = self.templates.get(agent_id)
        role_supports = getattr(self, "_role_template_supports", None)
        if role_supports is None:
            role_supports = self._role_template_supports = defaultdict(OrderedDict)
        agent_supports = role_supports[agent_id]
        if not standalone:
            for tkey, sup in reversed(list(agent_supports.items())):
                if sup >= self.boundary_confirmations and len(prompt) >= len(tkey):
                    tlist = list(tkey)
                    if prompt[: len(tlist)] == tlist:
                        self.templates[agent_id] = tlist
                        self.boundary_support[agent_id] = sup
                        self.previous_prompt[agent_id] = prompt
                        return
        role_prompts = getattr(self, "_role_prompts", None)
        if role_prompts is None:
            role_prompts = self._role_prompts = defaultdict(lambda: deque(maxlen=4))
        history = role_prompts[agent_id]
        previous = self.previous_prompt.get(agent_id)
        self.previous_prompt[agent_id] = prompt
        candidates = list(history) if history else ([previous] if previous is not None else [])
        history.append(prompt)
        if not candidates:
            return
        best_shared = 0
        best_prev = candidates[-1]
        for prev in candidates:
            shared = 0
            for left, right in zip(prev, prompt):
                if left != right:
                    break
                shared += 1
            if shared > best_shared:
                best_shared = shared
                best_prev = prev
        if best_shared < 32:
            if not agent_supports:
                self.templates.pop(agent_id, None)
                self.boundary_support.pop(agent_id, None)
            return
        template = prompt[:best_shared]
        tkey = tuple(template)
        for existing in list(agent_supports.keys()):
            if existing != tkey and existing[:32] == tkey[:32]:
                agent_supports.pop(existing, None)
        prev_sup = agent_supports.get(tkey, self.boundary_support.get(agent_id, 0) if template == confirmed else 0)
        support = min(self.boundary_confirmations, prev_sup + 1)
        if standalone and best_shared == len(best_prev) == len(req.origin_input_ids):
            # Repeated complete standalone prompts expose their boundary directly.
            support = self.boundary_confirmations
        agent_supports[tkey] = support
        agent_supports.move_to_end(tkey)
        while len(agent_supports) > 4:
            agent_supports.popitem(last=False)
        self.templates[agent_id] = template
        self.boundary_support[agent_id] = support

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

    def update_waiting_queue_scores(self, waiting_queue):
        self.queued_agents.clear()
        for pos, req in enumerate(waiting_queue[:4]):
            agent_id = req.agent_id or getattr(req, "hmm_inferred_agent", None)
            if agent_id is not None:
                bonus = max(25.0, 100.0 - 5.0 * pos)
                if bonus > self.queued_agents.get(agent_id, 0.0):
                    self.queued_agents[agent_id] = bonus

    def device_retention_score(self, node, tree) -> float:
        """Continuous retention value for GPU eviction: higher stays longer."""
        score = 0.0
        if node.agents:
            for agent_id in node.agents:
                score += self.planner.agent_demand(agent_id)
                q_bonus = self.queued_agents.get(agent_id, 0.0)
                if q_bonus:
                    score += q_bonus
                if self.pending_graph is not None:
                    d = self.pending_graph.get(agent_id)
                    if d in (0, 1):
                        score += 50.0
        parent = getattr(node, "parent", None)
        is_locked_boundary = (
            parent is not None
            and parent is not tree.root_node
            and getattr(parent, "lock_ref", 0) > 0
            and len(node.key) <= 4
        )
        is_reusable = node.hit_count >= 2 or len(node.children) > 0 or is_locked_boundary
        if not node.backuped and not is_reusable:
            # Disposable unverified private tails are evicted before any reusable prefix.
            return score * 0.01
        if is_locked_boundary:
            score += 50.0
        if not node.backuped and score > 0.25:
            # Recomputing an unbacked reusable prefix is slower than reloading from host.
            score *= 1.5
        score += 1e-3 * min(len(node.key), 8192) / 8192.0
        score += 1e-4 * min(node.hit_count, 100) / 100.0
        return score

    def should_write_backup(self, node, tree) -> bool:
        """Defer D2H backup until reuse is observed or tree structure requires it."""
        if not (len(node.children) > 0 or node.hit_count >= 2):
            return False
        parent = getattr(node, "parent", None)
        if parent is not None and parent is not tree.root_node and getattr(parent, "backuped", False):
            return True
        if len(node.key) < 512 and not self._under_device_pressure(tree, 0.30):
            return False
        return True

    def should_backup_on_evict(self, node, score: float) -> bool:
        """Safety-net D2H write-back on GPU eviction only for valuable prefixes."""
        if len(node.key) < 64:
            parent = getattr(node, "parent", None)
            return (
                node.hit_count >= 2
                and parent is not None
                and (
                    getattr(parent, "backuped", False)
                    or (len(node.key) == 1 and getattr(parent, "hit_count", 0) >= 2)
                )
            )
        return node.hit_count >= 2 or score >= 0.35

    def host_retention_scores(self, tree):
        """Score only the attached portion of each confidently predicted template."""
        scores = {}
        demands = self.planner.all_demands()
        roles = set(demands.keys()) | set(self.distances.keys())
        for role in roles:
            tokens = self.templates.get(role)
            if not tokens:
                continue
            score = demands.get(role, 0.0)
            dist = self.distances.get(role)
            if dist is not None and dist <= self.planner.horizon:
                score += (self.planner.horizon + 1 - dist) * 0.05
            if score <= 0:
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

    def after_prefill(self, scheduler, req):
        role = req.hmm_next_agent
        req.hmm_next_agent = None
        alternate = getattr(req, "hmm_alternate_agent", None)
        req.hmm_alternate_agent = None
        alt_prob = getattr(req, "hmm_alternate_prob", 0.0)
        req.hmm_alternate_prob = 0.0
        if role is None or scheduler.server_args.disable_prefetch or scheduler.server_args.disable_kv_pf:
            return
        is_start = getattr(req, "hmm_workflow_start_prefetch", False)
        running_batch = getattr(scheduler, "running_batch", None)
        cur_batch = getattr(scheduler, "cur_batch", None)
        inflight = len(running_batch.reqs) if running_batch is not None and getattr(running_batch, "reqs", None) else 0
        if cur_batch is not None and cur_batch is not running_batch and getattr(cur_batch, "reqs", None):
            inflight += len(cur_batch.reqs)
        if inflight > 2 and len(getattr(scheduler, "waiting_queue", ())) >= 4:
            return
        rem = max(1, req.sampling_params.max_new_tokens - len(req.output_ids))
        # On high-concurrency long decodes, defer prefetching just-in-time before completion
        # so prefetched next-stage prefixes do not pin scarce GPU KV slots for seconds.
        if getattr(scheduler, "verified_decode", None) is not None:
            if inflight > 2 and rem > 128:
                req.hmm_jit_prefetch = (role, alternate, alt_prob, is_start, 96)
                return
        elif inflight > 2 and rem > 48:
            req.hmm_jit_prefetch = (role, alternate, alt_prob, is_start, 24)
            return
        self._dispatch_prefetch(scheduler, req, role, alternate, alt_prob, is_start)

    def fire_jit_prefetch(self, scheduler, req, *, force: bool = False):
        pending = getattr(req, "hmm_jit_prefetch", None)
        if pending is None:
            return
        role, alternate, alt_prob, is_start, trigger_rem = pending
        rem = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
        if not force and rem > trigger_rem:
            return
        req.hmm_jit_prefetch = None
        if scheduler.server_args.disable_prefetch or scheduler.server_args.disable_kv_pf:
            return
        self._dispatch_prefetch(scheduler, req, role, alternate, alt_prob, is_start)

    def _dispatch_prefetch(self, scheduler, req, role, alternate, alt_prob, is_start):
        if is_start:
            previous_tokens = self.stats["prefetch_tokens"]
        self.trace_prefetch(scheduler, req, role, alternate=False)
        if alternate is not None:
            self.trace_prefetch(scheduler, req, alternate, alternate=True, alt_prob=alt_prob)
        if is_start:
            self.stats["workflow_start_prefetch_tokens"] += self.stats["prefetch_tokens"] - previous_tokens

    def trace_prefetch(self, scheduler, req, role, alternate, alt_prob=0.0):
        if not getattr(self, "branch_trace", None):
            return self._prefetch(scheduler, req, role, alternate, alt_prob=alt_prob)
        tree = scheduler.tree_cache
        before = self.branch_snapshot(tree, role)
        self.branch_event(req,"prefetch_before",alternate=alternate,state=before)
        n = self.stats["prefetch_tokens"]
        self._prefetch(scheduler,req,role,alternate,alt_prob=alt_prob)
        self.branch_event(req,"prefetch_after",alternate=alternate,state=self.branch_snapshot(tree,role),
                          submitted=self.stats["prefetch_tokens"]-n)

    def _cold_evictable_tokens(self, tree, min_keep_score: float) -> int:
        """Count evictable device tokens strictly less valuable than min_keep_score (bottom-up)."""
        if not hasattr(tree, "_collect_leaves_device"):
            return tree.evictable_size()
        cold = 0
        virtually_evicted = set()
        stack = list(tree._collect_leaves_device())
        while stack:
            node = stack.pop()
            if (
                node is tree.root_node
                or node.evicted
                or node.lock_ref > 0
                or node.loading
                or node.id in virtually_evicted
            ):
                continue
            if self.device_retention_score(node, tree) < min_keep_score:
                cold += len(node.key)
                virtually_evicted.add(node.id)
                parent = node.parent
                if (
                    parent is not None
                    and parent is not tree.root_node
                    and not parent.evicted
                    and all(c.evicted or c.id in virtually_evicted for c in parent.children.values())
                ):
                    stack.append(parent)
        return cold

    def _running_decode_reserve(self, scheduler, req) -> int:
        running_batch = getattr(scheduler, "running_batch", None)
        reqs = getattr(running_batch, "reqs", None) if running_batch is not None else None
        if not reqs:
            return max(1, req.sampling_params.max_new_tokens - len(req.output_ids))
        total = 0
        found = False
        for r in reqs:
            sp = getattr(r, "sampling_params", None)
            if sp is not None:
                total += max(1, sp.max_new_tokens - len(getattr(r, "output_ids", ())))
                found = True
        return total if found else max(1, req.sampling_params.max_new_tokens - len(req.output_ids))

    def stage_waiting_queue_prefetch(self, scheduler, waiting_reqs, max_stage: int = 2):
        """Proactively stage evicted prefixes for head waiting requests when headroom permits."""
        if scheduler.server_args.disable_prefetch or scheduler.server_args.disable_kv_pf:
            return
        tree = scheduler.tree_cache
        if len(getattr(tree, "ongoing_load_back", ())) >= 2:
            return
        running_batch = getattr(scheduler, "running_batch", None)
        reqs = getattr(running_batch, "reqs", None) if running_batch is not None else None
        running_reserve = 0
        finishing_soon = 0
        if reqs:
            for r in reqs:
                rem = max(1, r.sampling_params.max_new_tokens - len(r.output_ids))
                running_reserve += rem
                if rem <= 24:
                    finishing_soon += 1
        batch_full = bool(running_batch is not None and getattr(running_batch, "batch_is_full", False))
        free = tree.token_to_kv_pool_allocator.available_size()
        if batch_full:
            if finishing_soon > 0:
                target_stage = min(max_stage, finishing_soon)
            elif free >= running_reserve + 2048:
                target_stage = 1
            else:
                return
        else:
            target_stage = max_stage
        scan_limit = min(4, max(target_stage + 1, 2))
        already_staged = 0
        staged = 0
        for req in waiting_reqs[:scan_limit]:
            if already_staged + staged >= target_stage:
                break
            agent_id = getattr(req, "agent_id", None) or getattr(req, "hmm_inferred_agent", None)
            if self.queued_agents and agent_id is not None and agent_id not in self.queued_agents:
                continue
            if not getattr(req, "is_fetched", False):
                req.init_next_round_input(tree)
                tree._update_agent_to_last_nodes(req, req.last_host_node)
                req.is_fetched = True
                req._hmm_last_match_ver = getattr(tree, "_mut_version", 0)
                req._hmm_last_match_len = len(getattr(req, "origin_input_ids", ())) + len(getattr(req, "output_ids", ()))
            node = getattr(req, "last_host_node", None)
            if node is None or node is tree.root_node:
                continue
            status = tree.get_node_chain_status(node)
            if status != tree.REQ_IS_EVICTED:
                already_staged += 1
                continue
            missing = 0
            cur = node
            while cur is not tree.root_node and cur.evicted:
                if not cur.backuped or cur.loading:
                    missing = 0
                    break
                missing += len(cur.key)
                cur = cur.parent
            if missing <= 0:
                continue
            req_need = max(1, req.sampling_params.max_new_tokens - len(req.output_ids))
            if batch_full and finishing_soon <= (already_staged + staged) and free < missing + running_reserve + req_need + 512:
                continue
            headroom = free + self._cold_evictable_tokens(tree, 10.0) - running_reserve - req_need
            if missing > headroom:
                continue
            loaded = tree.load_back(node, mem_quota=max(0, free + tree.evictable_size() - running_reserve), priority=1, check_reserve=True)
            if loaded is not None:
                self.stats["queued_prefetches"] += 1
                self.stats["prefetch_tokens"] += len(loaded)
                tree.load_cache_event.set()
                free = tree.token_to_kv_pool_allocator.available_size()
                staged += 1
                if len(getattr(tree, "ongoing_load_back", ())) >= 2:
                    break

    def _prefetch(self, scheduler, req, role, alternate, alt_prob=0.0):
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
        missing = 0
        parent = node
        while parent is not tree.root_node and parent.evicted:
            missing += len(parent.key)
            parent = parent.parent
        free = tree.token_to_kv_pool_allocator.available_size()
        planner = getattr(self, "planner", None)
        reserve = self._running_decode_reserve(scheduler, req)
        if alternate:
            role_score = max(planner.agent_demand(role), alt_prob) if planner is not None else alt_prob
            cold = self._cold_evictable_tokens(tree, role_score) if planner is not None else 0
            # High-probability alternate branches (>= 0.30, e.g. 50/50 split) can safely use
            # cold evictable GPU slots; lower-probability branches only use free / short tails.
            alt_thresh = float((planner.model.metadata or {}).get("alt_prefetch_threshold", 0.30)) if planner is not None else 0.30
            if alt_prob >= alt_thresh and template:
                if missing > free + cold or missing > (free + tree.evictable_size() - reserve):
                    return
            elif not template or missing > max(len(template) // 2, free):
                return
        elif planner is not None and missing > free:
            floor = 0.35 if getattr(req, "hmm_workflow_start_prefetch", False) else 0.5
            role_score = max(planner.agent_demand(role), floor)
            cold = self._cold_evictable_tokens(tree, role_score)
            if missing > free + cold:
                return
        available = free + tree.evictable_size()
        loaded = tree.load_back(node, mem_quota=max(0, available - reserve), priority=2 if alternate else 1, check_reserve=True)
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
