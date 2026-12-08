"""Completion-time observer for a single KVFlow scheduler replica."""
import atexit
import hashlib
import json
import logging
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .model import DiscreteHMM, MISS_PREFIX, Observation, UNKNOWN_PREFIX

logger = logging.getLogger(__name__)


@dataclass
class _History:
    sequence_id: str
    step: int
    finished_at: float
    posterior: object


class ShadowRecorder:
    """The scheduler submits CPU scalars. A single worker owns all HMM state and I/O."""

    def __init__(self, log_path, model_path=None, *, capacity=4096, queue_size=4096):
        if min(capacity, queue_size) < 1:
            raise ValueError("Shadow history and queue capacities must be positive")
        path = Path(log_path)
        self.model = None
        self.model_id = None
        if model_path:
            if path.resolve() == Path(model_path).resolve():
                raise ValueError("The HMM model and trace must use different paths")
            data = Path(model_path).read_bytes()
            self.model = DiscreteHMM.loads(data)
            self.model_id = hashlib.sha256(data).hexdigest()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("a", buffering=1, encoding="utf-8")
        self._server_run_id = uuid.uuid4().hex
        self._histories = OrderedDict()
        self._capacity = capacity
        self._queue = queue.Queue(maxsize=queue_size)
        self._closed = threading.Event()
        self._dropped = 0
        self._last_drop_count = 0
        self._worker = threading.Thread(target=self._run, name="hmm-shadow", daemon=True)
        self._worker.start()
        atexit.register(self.close)

    def submit(self, event):
        """Called by the single scheduler thread. Never wait for disk or queue space."""
        if self._closed.is_set():
            return
        try:
            self._queue.put_nowait((self._dropped, event))
        except queue.Full:
            self._dropped += 1
            if self._dropped & (self._dropped - 1) == 0:
                logger.warning("HMM shadow queue full, dropped %s observations", self._dropped)

    def close(self):
        self._closed.set()
        self._worker.join(timeout=5)
        atexit.unregister(self.close)

    def _run(self):
        try:
            while not self._closed.is_set() or not self._queue.empty():
                try:
                    dropped, event = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if dropped != self._last_drop_count:
                    # Lost observations may belong to any active workflow.
                    self._histories.clear()
                    self._last_drop_count = dropped
                self._record(event, dropped)
        except Exception:
            logger.exception("HMM shadow logging stopped; generation continues")
        finally:
            self._closed.set()
            self._stream.close()

    def _record(self, event, dropped):
        key = (event["identity_source"], event["workflow_id"], event.get("session_generation"))
        previous = self._histories.pop(key, None)
        # If the request was already in flight at the preceding completion,
        # that completion's output cannot be used to predict its prefix.
        overlap = previous is not None and event["arrived_at"] < previous.finished_at
        if overlap:
            previous = None
        gap = event["arrived_at"] - previous.finished_at if previous else None
        sequence_id = previous.sequence_id if previous else uuid.uuid4().hex
        step = previous.step + 1 if previous else 1
        posterior = None
        row = dict(event, schema_version=1, server_run_id=self._server_run_id,
                   sequence_id=sequence_id, step=step,
                   gap_seconds=gap, overlap_reset=overlap, dropped_total=dropped,
                   model_sha256=self.model_id)
        if self.model is not None:
            obs = Observation(event["prefix"], event["output_tokens"], event["stop_reason"], gap)
            posterior = self.model.update(previous.posterior if previous else None, obs)
            distribution = self.model.predict(posterior)
            miss = distribution.pop(MISS_PREFIX)
            unknown = distribution.pop(UNKNOWN_PREFIX)
            ranked = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[:5]
            row.update(posterior=posterior.tolist(),
                       next_prefixes=[{"prefix": p, "probability": v} for p, v in ranked],
                       miss_probability=miss, unknown_probability=unknown,
                       other_prefix_probability=max(0., 1. - miss - unknown - sum(v for _, v in ranked)))
        self._histories[key] = _History(sequence_id, step, event["finished_at"], posterior)
        if len(self._histories) > self._capacity:
            self._histories.popitem(last=False)
        row["recorded_at"] = time.time()
        self._stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
