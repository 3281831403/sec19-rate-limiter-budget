"""Rate limiter policy (current build).

The policy keeps a bounded set of observed traffic prototypes and answers a new
observation with the label of the closest one.  The prototype cap is generous so
the small sample looks fine; on production traffic the table keeps growing until
the snapshot no longer fits the replication budget.
"""

from __future__ import annotations

import struct

_MAGIC = b"RL0"
_ENTRY = "<HHB"
_CAP = 4096


def fit(samples):
    rows = []
    for s in samples[:_CAP]:
        rows.append((int(s["count"]), int(s["burst"]), 1 if s["abusive"] else 0))
    rows.sort()
    return {"rows": rows}


def _decide(query, rows):
    count = int(query["count"])
    burst = int(query["burst"])
    best = 0
    best_d = None
    for row in rows:
        d = abs(row[0] - count) + abs(row[1] - burst)
        if best_d is None or d < best_d:
            best_d = d
            best = row[2]
    return best


def score(model, queries):
    rows = model["rows"]
    return [_decide(q, rows) for q in queries]


def serialize(model):
    rows = model["rows"]
    body = bytearray()
    for count, burst, label in rows:
        body.extend(struct.pack(_ENTRY, count, burst, label))
    return _MAGIC + struct.pack("<H", len(rows)) + bytes(body)


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 2:
        raise ValueError("bad policy")
    total = struct.unpack("<H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    body = data[len(_MAGIC) + 2:]
    size = struct.calcsize(_ENTRY)
    if len(body) != total * size:
        raise ValueError("truncated policy")
    rows = [struct.unpack(_ENTRY, body[i:i + size]) for i in range(0, len(body), size)]
    return {"rows": rows}