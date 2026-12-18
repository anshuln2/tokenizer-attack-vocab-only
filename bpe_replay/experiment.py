"""Shared orchestration for the replay notebook and command line.

Replay verifies the reference archives by refitting LP1 and the first two steps
of the first seed. Both compute modes ignore archived estimates entirely.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import METHODS, real, redpajama, synthetic

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
MODES = ("replay", "quick", "full")


def load_config(mode):
    if mode not in MODES:
        raise ValueError(f"Choose one of {MODES}")
    name = "quick" if mode == "quick" else "full"
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())


def settings(cfg, mode):
    """Validate the requested design and choose a directory for generated files."""
    if mode not in MODES:
        raise ValueError(f"Choose one of {MODES}")
    if not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Choose distinct seed IDs.")
    if any(type(x) is not int or x < 0 for x in cfg["seeds"]) or cfg["workers"] < 1:
        raise ValueError("Use nonnegative integer seeds and at least one worker.")
    for key in ("synthetic", "redpajama"):
        section = cfg[key]
        points = section["checkpoints"]
        if (
            not points
            or sorted(set(points)) != points
            or any(type(t) is not int or t < 1 for t in points)
        ):
            raise ValueError("Use increasing, positive integer checkpoints.")
        if type(section["merges"]) is not int or section["merges"] < 1:
            raise ValueError("Choose a positive integer merge budget.")
    real_args = cfg["redpajama"]
    rates = cfg["synthetic"]["etas"]
    if (
        not rates
        or len(set(rates)) != len(rates)
        or any(not 0 < x <= 1 for x in [*rates, real_args["eta"]])
    ):
        raise ValueError("Choose distinct synthetic rates and a real rate in (0, 1].")
    sizes = [real_args[k] for k in ("small", "large")]
    if not 0 < sizes[0] < sizes[1] or any(type(x) is not int or x % 10 for x in sizes):
        raise ValueError("Choose increasing multiples of ten for the target sizes.")
    if mode == "replay":
        standard = json.loads((REF / "archives.json").read_text())["settings"]
        if any(cfg[k] != standard[k] for k in ("synthetic", "redpajama", "seeds")):
            raise ValueError(
                "Edited model settings require quick or full mode to compute fresh estimates."
            )
    output = ROOT / "outputs" / mode
    output.mkdir(parents=True, exist_ok=True)
    (output / "settings.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return output


def raw_directory():
    """A fresh checkout stores any download locally. Reuse an existing BPE data folder if present."""
    if os.getenv("REDPAJAMA_DIR"):
        return Path(os.environ["REDPAJAMA_DIR"]).expanduser().resolve()
    local, sibling = ROOT / "data/redpajama", ROOT.parent / "data/redpajama"
    if not local.exists() and all((sibling / f"{key}.jsonl").exists() for key in redpajama.SOURCES):
        return sibling
    return local


def sample_directory(cfg):
    real_args = cfg["redpajama"]
    return ROOT / ".cache" / f"samples-{real_args['sample_seed']}-{real_args['large']}"


def _read(filename):
    expected = json.loads((REF / "archives.json").read_text())["sha256"][filename]
    if hashlib.sha256((REF / filename).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {filename}. Restore the original archive or refit.")
    with np.load(REF / filename, allow_pickle=False) as archive:
        return dict(archive)


def _check_replay(saved, fresh, cfg, section):
    """Require exact design metadata and check the newly generated part of each path."""
    args = cfg[section]
    shape = (len(METHODS), len(cfg["seeds"]), args["checkpoints"][-1], 3)
    if section == "synthetic":
        shape = (len(args["etas"]), *shape)
        np.testing.assert_array_equal(saved["etas"], args["etas"])
    else:
        for k in ("true_order", "size", "mode", "merges", "eta", "sample_seed"):
            np.testing.assert_array_equal(saved[k], fresh[k])
    if saved["paths"].shape != shape:
        raise ValueError("Reference shape disagrees with the configuration.")
    np.testing.assert_array_equal(saved["seeds"], cfg["seeds"])
    for left, right in [
        (saved["starts"][:1], fresh["starts"]),
        (saved["lp1"], fresh["lp1"]),
        (saved["paths"][..., :1, :2, :], fresh["paths"]),
    ]:
        np.testing.assert_allclose(left, right, atol=1e-10, rtol=0)


def _save(path, data):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def _jobs(cfg, section, mode):
    if mode == "replay":
        return dict(seeds=cfg["seeds"][:1], steps=2, workers=1)
    return dict(seeds=cfg["seeds"], steps=cfg[section]["checkpoints"][-1], workers=cfg["workers"])


def synthetic_study(data, cfg, mode, out):
    """Return a list of conditions in the same order as the learning rates."""
    args = cfg["synthetic"]
    fits = synthetic.run(
        data, etas=args["etas"], merges=args["merges"], **_jobs(cfg, "synthetic", mode)
    )
    if mode == "replay":
        saved = _read("synthetic.npz")
        _check_replay(saved, fits, cfg, "synthetic")
        fits = saved
    else:
        _save(out / "synthetic.npz", fits)
    return [
        dict(paths=path, eta=eta, starts=fits["starts"], lp1=fits["lp1"], seeds=fits["seeds"])
        for path, eta in zip(fits["paths"], fits["etas"])
    ]


def real_study(samples, cfg, mode, out):
    """Hold the small target fixed across reference designs, then increase N."""
    args = cfg["redpajama"]
    results = []
    for kind, size in [
        ("copies", args["small"]),
        ("independent", args["small"]),
        ("independent", args["large"]),
    ]:
        name = f"redpajama_{kind}_{size}.npz"
        design = real.Design(samples, size, kind, args["merges"])
        fit = real.run(design, eta=args["eta"], **_jobs(cfg, "redpajama", mode))
        if mode == "replay":
            saved = _read(name)
            _check_replay(saved, fit, cfg, "redpajama")
            fit = saved
        else:
            _save(out / name, fit)
        results.append(fit)
        action = "Verified" if mode == "replay" else "Computed"
        print(
            f"{action} {kind} · {size:,} target excerpts · {len(design.observed)} spellings", flush=True
        )
    np.testing.assert_array_equal(results[0]["true_order"], results[1]["true_order"])
    return results
