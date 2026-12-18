"""Optional long regression. Refit every update of the first seed in all six conditions."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from bpe_replay import real, synthetic
from bpe_replay.redpajama import prepare

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"


def compare(fresh, expected, label):
    recorded = np.load(REF / expected)
    np.testing.assert_allclose(fresh["starts"], recorded["starts"][:1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(fresh["lp1"], recorded["lp1"], atol=1e-12, rtol=0)
    x, y = fresh["paths"], recorded["paths"][..., :1, :, :]
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)
    print(
        f"{label} verified {x.size // 3:,} updates. Max difference {np.max(np.abs(x - y)):.3g}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["synthetic", "redpajama"])
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "redpajama")
    args = parser.parse_args()
    t0 = perf_counter()
    if args.study == "synthetic":
        compare(synthetic.run(synthetic.generate(), seeds=(7301,)), "synthetic.npz", "Synthetic")
    else:
        samples = ROOT / ".cache/samples-18471-5000"
        prepare(args.raw, samples)
        for mode, size in [("copies", 1000), ("independent", 1000), ("independent", 5000)]:
            fit = real.run(real.Design(samples, size, mode, 128), steps=200, seeds=(7301,), workers=3)
            compare(fit, f"redpajama_{mode}_{size}.npz", f"{mode} {size}")
    print(f"Elapsed {perf_counter() - t0:.2f} seconds")
