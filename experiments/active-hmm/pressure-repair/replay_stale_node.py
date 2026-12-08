"""A retained client-tracking node after host eviction and host-slot reuse."""
import json
from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
from sglang.srt.mem_cache.radix_cache import TreeNode

tree = HiRadixCache.__new__(HiRadixCache)
root = TreeNode()
root.key, root.value = [], []
target = TreeNode()
target.parent, target.key, target.host_value = root, [8], torch.tensor([2])
root.children[8] = target
tree.root_node = root
tree.get_child_key_fn = lambda key: key[0]
tree.agent_manager = SimpleNamespace(agent_to_last_nodes={'role': {target}})
tree.load_back_threshold = 0
tree.ongoing_load_back, tree.evictable_size_ = {}, 0
tree.inc_lock_ref = tree.dec_lock_ref = lambda _: 0
copied = []
host = {2: 88}
def evict(indices):
    for i in indices.tolist(): del host[i]
    return len(indices)
def load(host_indices, **kwargs):
    copied.extend(host[i] for i in host_indices.tolist())
    return torch.arange(len(host_indices))
tree.cache_controller = SimpleNamespace(evict_host=evict, load=load)
tree.evict_host(1)
host[2] = 999 # Slot 2 now belongs to a different prefix.
allocated = tree.load_back(target, priority=2)
print(json.dumps(dict(tracked_after_eviction=target in tree.agent_manager.agent_to_last_nodes['role'],
                      stale_host_reference=target.host_value is not None,
                      copied_wrong_content=copied, allocated_orphan=allocated is not None,
                      evictable_count=tree.evictable_size_, reachable_children=len(root.children))))
