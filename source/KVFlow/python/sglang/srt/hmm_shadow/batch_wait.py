"""Bounded prefill coalescing for independent active-policy requests."""
import time


class IdlePrefillWindow:
    def __init__(self, wait_ms):
        self.seconds = wait_ms / 1000
        self.arrival_grace = min(self.seconds, 0.003)

    def defer(self, scheduler):
        # Invoked after the scheduler's existing first match for queued requests.
        # Never delay an active decode, chunk continuation, embedding or abort.
        if scheduler.running_batch.reqs or scheduler.chunked_req is not None:
            return False
        capacity = scheduler.get_num_allocatable_reqs(0)
        if capacity < 2:
            return False
        queue = scheduler.waiting_queue[:capacity]
        if not queue or any(not req.hmm_batch_eligible or req.finished() or req.output_ids for req in queue):
            return False
        oldest = min(req.queue_time_start for req in queue)
        deadline = oldest + (self.arrival_grace if len(queue) == 1 else self.seconds)
        if time.perf_counter() >= deadline:
            return False

        # Stage demand loads for real arrivals. The regular admission path
        # matches again immediately before building the batch and owns KV locks.
        tree = scheduler.tree_cache
        waiting_for_load = False
        for req in queue:
            node = req.last_host_node
            status = tree.get_node_chain_status(node)
            if status == tree.REQ_IS_EVICTED:
                # KV eviction, loading and node splits can invalidate a queued
                # request's earlier match. Resolve it before staging any copy.
                req.init_next_round_input(tree)
                node = req.last_host_node
                if tree.get_node_chain_status(node) == tree.REQ_IS_EVICTED:
                    tree.load_back(node, priority=0, check_reserve=True)
                status = tree.get_node_chain_status(node)
                if status == tree.REQ_IS_EVICTED:
                    # No slot available. Let the normal adder run a smaller batch.
                    return False
            waiting_for_load |= status == tree.REQ_IS_LOADING

        if len(queue) > 1 and not waiting_for_load:
            return False
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return False
        # Yield the GIL to the H2D worker while returning to the event loop
        # frequently enough to receive the other request or an abort.
        time.sleep(min(remaining, 0.00025))
        return True
