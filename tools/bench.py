"""Benchmark the current implementation at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints the measured quality and size together with the
two acceptance thresholds and a per-case verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import ratelimit as mod



QUALITY_MIN = 0.86
SIZE_MAX = 256
CASES = [(11, 0), (12, 1), (13, 2), (14, 3), (15, 0)]
HIDDEN_CASES = [(101, 0), (102, 1), (103, 2), (104, 3), (105, 1)]
SCALES = {
    "small": {"dists": [0, 1], "params": {"n_samples": 48, "n_queries": 40}},
    "large": {"dists": [0, 1, 2, 3], "params": {"n_samples": 360, "n_queries": 180}},
}

COUNT_SCALE = 240.0
BURST_SCALE = 100.0
W_A = 0.85
W_B = 0.65
CUT = 0.78
NOISE = 0.05


def _label(f1, f2, noise):
    return 1 if (W_A * f1 + W_B * f2 + noise) > CUT else 0


def _draw(rng, dist):
    if dist == 0:
        return rng.random(), rng.random()
    if dist == 1:
        return rng.random(), 0.6 + 0.4 * rng.random()
    if dist == 2:
        return 0.5 + 0.5 * rng.random(), 0.2 + 0.8 * rng.random()
    return min(1.0, rng.expovariate(1.5)), rng.betavariate(2.0, 5.0)


def make_workload(seed, dist=0, n_samples=360, n_queries=180):
    rng = random.Random(seed)
    samples = []
    queries = []
    truth = []
    for _ in range(n_samples):
        f1, f2 = _draw(rng, dist)
        noise = (rng.random() - 0.5) * 2.0 * NOISE
        samples.append(
            {
                "count": int(round(f1 * COUNT_SCALE)),
                "burst": int(round(f2 * BURST_SCALE)),
                "abusive": _label(f1, f2, noise),
            }
        )
    for _ in range(n_queries):
        f1, f2 = _draw(rng, dist)
        noise = (rng.random() - 0.5) * 2.0 * NOISE
        queries.append(
            {
                "count": int(round(f1 * COUNT_SCALE)),
                "burst": int(round(f2 * BURST_SCALE)),
            }
        )
        truth.append(_label(f1, f2, noise))
    return {"samples": samples, "queries": queries, "truth": truth}


def f1_score(preds, truth):
    tp = fp = fn = 0
    for p, t in zip(preds, truth):
        if p and t:
            tp += 1
        elif p and not t:
            fp += 1
        elif t and not p:
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, dist=0, n_samples=360, n_queries=180):
    workload = make_workload(seed, dist, n_samples, n_queries)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return f1_score(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_samples=360, n_queries=180):
    quality, size = measure(mod, seed, dist, n_samples, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def run(scale):
    spec = SCALES[scale]
    print("scale=%s dists=%s params=%s" % (scale, spec["dists"], spec["params"]))
    failures = 0
    for offset, dist in enumerate(spec["dists"]):
        seed = 7000 + 13 * offset
        quality, size = measure(mod, seed, dist, **spec["params"])
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        verdict = "ok" if (quality_ok and size_ok) else "FAIL"
        print(
            "  dist=%d quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                verdict,
            )
        )
        if not (quality_ok and size_ok):
            failures += 1
    print("  summary: %d/%d cases pass" % (len(spec["dists"]) - failures, len(spec["dists"])))
    return 0 if failures == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
