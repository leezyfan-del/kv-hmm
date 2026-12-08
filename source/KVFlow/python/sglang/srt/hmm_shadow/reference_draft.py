"""Request-local suffix lookup for proposing text already present in available context."""
from collections import deque


def filter_repetition(probability, match):
    prior = 0.96 * probability + 0.02 * (1.0 - probability)
    if match is None:
        return prior
    repeat_mass = prior * (0.97 if match else 0.03)
    free_mass = (1.0 - prior) * (0.12 if match else 0.88)
    return repeat_mass / (repeat_mass + free_mass)


class ReferenceDraft:
    def __init__(self, prompt):
        self.tokens = []
        self.positions = {}
        self.seen_output = 0
        self.repetitive = 0.02
        self.next_guess = None
        for token in prompt[-8192:]:
            self._append(token)

    def _append(self, token):
        if self.tokens:
            pair = (self.tokens[-1], token)
            matches = self.positions.get(pair)
            if matches is None:
                matches = self.positions[pair] = deque(maxlen=8)
            matches.append(len(self.tokens))
        self.tokens.append(token)

    def block(self, width):
        tokens = self.tokens
        if len(tokens) < 2:
            return []
        last = len(tokens) - 1
        best, best_len = 0, 0
        for pos in reversed(self.positions.get((tokens[-2], tokens[-1]), ())):
            if pos == last:
                continue
            matched = 2
            while matched < min(pos + 1, 32) and tokens[pos - matched] == tokens[last - matched]:
                matched += 1
            if matched > best_len:
                best, best_len = pos, matched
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
