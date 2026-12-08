"""Validate KVFlow shadow logs and identify causally ordered serial workflows."""

import hashlib
import json
import math
from collections import defaultdict

from .model import Observation


def read_trace(path):
    segments = defaultdict(list)
    owners = {}
    intervals = defaultdict(list)
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            checksum.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                seq = row["sequence_id"]
                owner = (row["identity_source"], row["workflow_id"])
                rows = segments[seq]
                start, end = row["arrived_at"], row["finished_at"]
                if not math.isfinite(start) or not math.isfinite(end) or end < start:
                    raise ValueError("invalid request interval")
                intervals[owner].append((start, end))
                if (row["schema_version"] != 1 or row["step"] != len(rows) + 1 or
                    owners.setdefault(seq, owner) != owner):
                    raise ValueError("unexpected schema, sequence owner or step")
                if not rows and row["gap_seconds"] is not None:
                    raise ValueError("a segment must start without a history")
                if rows and (row["gap_seconds"] is None or
                             row["arrived_at"] < rows[-1]["finished_at"]):
                    raise ValueError("segment contains overlapping or discontinuous requests")
                row["observation"] = Observation(row["prefix"], row["output_tokens"],
                                                 row["stop_reason"], row["gap_seconds"])
                rows.append(row)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not segments:
        raise ValueError(f"No observations in {path}")
    # A later arrival may finish first. Even the segment *before* an overlap
    # reset can then contain a false next-arrival label. Keep the entire
    # overlapping instance out of fitting and scoring in this serial model.
    parallel_owners = set()
    for owner, times in intervals.items():
        times.sort()
        if any(current[0] < previous[1] for previous, current in zip(times, times[1:])):
            parallel_owners.add(owner)
    serial = [rows for seq, rows in segments.items() if owners[seq] not in parallel_owners]
    return serial, set(owners.values()), checksum.hexdigest()


def owner_count(segments):
    return len({(rows[0]["identity_source"], rows[0]["workflow_id"]) for rows in segments})
