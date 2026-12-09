"""Request-local suffix lookup for proposing text already present in available context."""
from collections import OrderedDict, deque

_PROMPT_INDEX_CACHE: OrderedDict = OrderedDict()
_PROMPT_CACHE_MAX = 64


def _pair_key(a: int, b: int):
    if 0 <= a < 2097152 and 0 <= b < 2097152:
        return (a << 21) | b
    return (a, b)


def _get_prompt_index(prompt_tail):
    key = tuple(prompt_tail)
    cached = _PROMPT_INDEX_CACHE.get(key)
    if cached is not None:
        _PROMPT_INDEX_CACHE.move_to_end(key)
        return cached
    positions = {}
    n = len(key)
    if n >= 2:
        prev = key[0]
        for idx in range(1, n):
            cur = key[idx]
            pk = _pair_key(prev, cur)
            bucket = positions.get(pk)
            if bucket is None:
                positions[pk] = [idx]
            else:
                if len(bucket) == 8:
                    del bucket[0]
                bucket.append(idx)
            prev = cur
        for pk, bucket in positions.items():
            positions[pk] = tuple(bucket)
    entry = (key, positions)
    _PROMPT_INDEX_CACHE[key] = entry
    if len(_PROMPT_INDEX_CACHE) > _PROMPT_CACHE_MAX:
        _PROMPT_INDEX_CACHE.popitem(last=False)
    return entry


def filter_repetition(probability, match):
    prior = 0.96 * probability + 0.02 * (1.0 - probability)
    if match is None:
        return prior
    repeat_mass = prior * (0.97 if match else 0.03)
    free_mass = (1.0 - prior) * (0.12 if match else 0.88)
    return repeat_mass / (repeat_mass + free_mass)


class ReferenceDraft:
    def __init__(self, prompt):
        prompt_tuple, prompt_positions = _get_prompt_index(prompt[-8192:] if prompt else ())
        self.tokens = list(prompt_tuple)
        self._prompt_positions = prompt_positions
        self._out_positions = {}
        self.seen_output = 0
        self.repetitive = 0.02
        self.next_guess = None

    def _append(self, token):
        tokens = self.tokens
        if tokens:
            pk = _pair_key(tokens[-1], token)
            matches = self._out_positions.get(pk)
            if matches is None:
                matches = self._out_positions[pk] = deque(maxlen=8)
            matches.append(len(tokens))
        tokens.append(token)

    def block(self, width):
        tokens = self.tokens
        if len(tokens) < 2:
            return []
        last = len(tokens) - 1
        best, best_len = 0, 0
        pk = _pair_key(tokens[-2], tokens[-1])
        remaining = 8
        for source in (self._out_positions.get(pk, ()), self._prompt_positions.get(pk, ())):
            for pos in reversed(source):
                remaining -= 1
                if pos != last:
                    matched = 2
                    limit = min(pos + 1, 32)
                    while matched < limit and tokens[pos - matched] == tokens[last - matched]:
                        matched += 1
                    if matched > best_len:
                        best, best_len = pos, matched
                if remaining == 0:
                    break
            if remaining == 0:
                break
        if not best_len:
            return []
        # A source overlapping the current suffix repeats with period last-best.
        distance = last - best
        return [tokens[best + 1 + (i % distance)] for i in range(width)]

    def update(self, outputs):
        for token in outputs[self.seen_output:]:
            match = None if self.next_guess is None else token == self.next_guess
            self.repetitive = filter_repetition(self.repetitive, match)
            self._append(token)
            candidate = self.block(1)
            self.next_guess = candidate[0] if candidate else None
        self.seen_output = len(outputs)
