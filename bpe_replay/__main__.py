"""Run either study headlessly and export the same figures and CSVs as the notebook."""

import argparse
import os
from pathlib import Path
from time import perf_counter


def main():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    from . import experiment as exp
    from . import redpajama, synthetic
    from .summary import chart_set, summarize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=exp.MODES, default="replay")
    parser.add_argument("--study", choices=("synthetic", "redpajama", "both"), default="both")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--raw", type=Path, default=exp.raw_directory())
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing RedPajama files into --raw."
    )
    args = parser.parse_args()
    cfg = exp.load_config(args.mode)
    if args.workers is not None:
        cfg["workers"] = args.workers
    output = exp.settings(cfg, args.mode)
    for study in ("synthetic", "redpajama"):
        if args.study not in (study, "both"):
            continue
        print(f"Starting {study} in {args.mode} mode", flush=True)
        t0 = perf_counter()
        section = cfg[study]
        if study == "synthetic":
            data = synthetic.generate(section["merges"])
            results = exp.synthetic_study(data, cfg, args.mode, output)
            truth, names = data["truth"], ["Garden", "Sailing", "Weather"]
            labels = [f"η = {eta:g}" for eta in section["etas"]]
        else:
            samples = exp.sample_directory(cfg)
            redpajama.prepare(
                args.raw,
                samples,
                capacity=section["large"],
                seed=section["sample_seed"],
                download=args.download,
            )
            results = exp.real_study(samples, cfg, args.mode, output)
            truth, names = [0.5, 0.3, 0.2], ["Wikipedia", "GitHub", "arXiv"]
            labels = [f"{str(r['mode']).capitalize()} · {int(r['size']):,}" for r in results]
        fields = (results, names, truth, labels)
        folder = output / study
        rows = summarize(*fields, section["checkpoints"], folder)
        for row in rows:
            if row["T"] in (0, max(section["checkpoints"])):
                print(f"{row['condition']:23} {row['method']:3}  {row['average_mae_pp']:.2f} pp")
        chart_set(*fields, section["checkpoints"], folder, inline=False)
        print(f"Elapsed {perf_counter() - t0:.1f} s. Results in {folder}", flush=True)


if __name__ == "__main__":
    main()
