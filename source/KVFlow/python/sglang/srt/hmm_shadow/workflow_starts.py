"""Anticipate new workflow invocations only after observed serial handoffs."""
import numpy as np


def estimate_end_probabilities(model, complete_trajectories):
    """Fit Beta(1, 1)-smoothed end rates from known complete role sequences."""
    visits = np.zeros_like(model.initial)
    ends = np.zeros_like(visits)
    count = 0
    for roles in complete_trajectories:
        if not isinstance(roles, list) or not roles:
            raise ValueError("Each completed workflow needs a nonempty roles list")
        posterior = None
        for role in roles:
            if not isinstance(role, str) or role not in model.agents:
                raise ValueError(f"Unknown role in completed training workflow: {role!r}")
            posterior = model.update(posterior, role)
            visits += posterior
        ends += posterior
        count += 1
    if not count:
        raise ValueError("No completed training workflows")
    return ((1 + ends) / (2 + visits)).tolist()


class WorkflowStartForecaster:
    def __init__(self, model, idle_seconds):
        n = len(model.agents)
        meta = getattr(model, "metadata", None) or {}
        if "workflow_end_probabilities" in meta:
            endings = np.asarray(meta["workflow_end_probabilities"], dtype=float)
            if (endings.shape != (n * model.clones,) or not np.isfinite(endings).all()
                    or (endings < 0).any() or (endings > 1).any()):
                raise ValueError("Invalid per-clone workflow end probabilities")
            self.endings = dict(zip(model.agents, endings.reshape(n, model.clones)))
            self.min_handoffs = 2
        elif n >= 3 and hasattr(model, "transition"):
            tr = (
                np.asarray(model.transition, dtype=float)
                .reshape(n * model.clones, n, model.clones)
                .sum(axis=2)
            )
            thresh = min(0.35, 1.5 / n)
            endings = (tr.max(axis=1) <= thresh).astype(float).reshape(n, model.clones)
            self.endings = dict(zip(model.agents, endings))
            self.min_handoffs = 1
        else:
            self.endings = {}
            self.min_handoffs = 2
        self.idle_seconds = idle_seconds
        initial = model.initial.reshape(n, model.clones).sum(axis=1)
        ranked = np.argsort(-initial,kind="stable")
        selected = ranked[:1] if initial[ranked[0]] >= .85 else ranked[:2]
        self.targets = tuple(model.agents[i] for i in selected) if initial[selected].sum() >= .85 else ()
        self.reset()

    def reset(self):
        self.previous = None
        self.handoffs = 0

    def observe(self, owner, role, posterior, timestamp):
        if not self.targets or role not in self.endings or posterior is None:
            self.reset()
            return ()
        terminal = float(posterior @ self.endings[role]) >= .85
        if self.previous is not None:
            old_owner, old_terminal, last = self.previous
            if not 0 <= timestamp - last <= self.idle_seconds:
                self.handoffs = 0
            elif old_owner != owner:
                if old_terminal and role in self.targets:
                    self.handoffs = min(self.min_handoffs, self.handoffs + 1)
                else:
                    self.handoffs = 0
            elif old_terminal:
                # The inferred end was followed by another request in the same
                # instance (e.g. a reflection loop). Re-establish serial evidence.
                self.handoffs = 0
        self.previous = owner, terminal, timestamp
        return self.targets if self.handoffs >= self.min_handoffs and terminal else ()
