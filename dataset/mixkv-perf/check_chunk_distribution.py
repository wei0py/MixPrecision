"""Compare first-token distributions for aligned, grouped 1:3 BF16/INT8 requests."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate):
    if (
        reference.ndim != 2
        or reference.shape != candidate.shape
        or not reference.size
        or reference.shape[0] % 4
    ):
        raise ValueError("Expected aligned batches divisible by four")

    def normalized(x):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite distribution")
        x = x.astype(np.float64)
        return x - np.logaddexp.reduce(x, axis=1, keepdims=True)

    ref = normalized(reference)
    test = normalized(candidate)
    kl = (np.exp(ref) * (ref - test)).sum(axis=1)
    tv = 0.5 * np.abs(np.exp(ref) - np.exp(test)).sum(axis=1)
    same = ref.argmax(1) == test.argmax(1)
    cut = len(ref) // 4
    result = {}
    for group, idx in [("bf16", slice(None, cut)), ("int8", slice(cut, None))]:
        result[group] = {
            "count": len(kl[idx]),
            "same_top1": int(same[idx].sum()),
            "mean_kl": float(kl[idx].mean()),
            "max_kl": float(kl[idx].max()),
            "mean_tv": float(tv[idx].mean()),
            "kl": kl[idx].tolist(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("reference", "original", "chunk"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    reference = np.load(args.reference, allow_pickle=False)
    print(
        json.dumps(
            {
                name: compare(
                    reference, np.load(getattr(args, name), allow_pickle=False)
                )
                for name in ("original", "chunk")
            }
        )
    )
