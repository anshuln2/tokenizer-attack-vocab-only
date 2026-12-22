# Recovering a BPE training mixture

**[Explore the interactive analysis](analysis/README.md)** for simplex trajectories, merge replay, sampling, averaging, and direct vocabulary search. The report includes precomputed results for all ten seeds.

**[Open the executed notebook](notebooks/replay.ipynb)** to inspect both experiments, including the fitted rules, seed-level comparisons, LP1 benchmarks and six figures. The embedded outputs can be read without running any code.

A target tokenizer is trained on a known three-source mixture. LP1 sees the target merge order. V0, V1 and V2 see the resulting spellings and three labeled reference panels. Every method recovers a three-dimensional vector of byte shares.

## Start here

Use Python 3.13 with the pinned numerical packages. The real-text study builds a small local extension on first use and needs a C++17 compiler and Python development headers. The synthetic study runs entirely in Python. The following commands assume a Linux shell in the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks/replay.ipynb
```

The first configuration cell selects the mode. Run all cells after changing it.

| Mode | How results are produced |
| --- | --- |
| `replay` | Default. Generate synthetic notes, prepare and audit the real data, retrain target tokenizers and refit LP1. Compare two fresh updates of the first seed against each archived condition. Recompute tables and figures from all archived iterates. |
| `quick` | Compute both studies from scratch with two seeds, ten updates, 24 merges and smaller real panels. Use this to test changes. |
| `full` | Compute every trajectory from scratch. The standard ten-seed design has 180,000 synthetic and 18,000 real-text updates. Earlier runs took about half an hour in total on a six-core machine with ten workers. |

The [full configuration](configs/full.json) and [quick configuration](configs/quick.json) control seeds, workers, checkpoints, merge budgets, learning rates and real-data target sizes. The largest checkpoint sets the trajectory length. Edit the notebook overrides for a one-off run. Choose a compute mode for custom model settings. Replay checks the supplied design and archive hashes to prevent mislabeling old results.

## Data

The [synthetic generator](bpe_replay/synthetic.py) makes 500 garden, 300 sailing and 200 weather notes. All have 44 bytes. Repeating each note 6, 10 or 15 times gives each reference panel exactly 3,000 notes.

The real data are a bounded sample of 12,024 original records from [RedPajama-Data-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T). The domain selection follows [Hayase et al., §4.1](https://arxiv.org/pdf/2407.16607#page=6). The [manifest](reference/redpajama_manifest.json) fixes source URLs, ranges and checksums.

- Set `REDPAJAMA_DIR` or the notebook variable `RAW_DIR` to a folder containing `wikipedia.jsonl`, `github.jsonl` and `arxiv.jsonl` from this sample.
- The default lookup checks `data/redpajama/` and then the sibling BPE workspace's `../data/redpajama/`. A fresh checkout with missing files can download the pinned ranges, about 144 MiB. Notebook downloads are enabled by default. Set `ALLOW_DOWNLOAD = False` to require local files. The CLI downloads only with `--download`.
- The sampler splits documents before extracting nonoverlapping 256-byte windows. The independent references share no documents with the targets. Cached matrices in `.cache/` are validated against the settings and hashes.
- The training sizes are multiples of ten. Each independent panel requires three times the target size in windows from its own source. A request that exceeds the sample capacity raises an error instead of introducing duplicate windows.

## Run without Jupyter

```bash
# Offline generation and fresh fits for the synthetic study
python -m bpe_replay --mode quick --study synthetic

# Both studies with the saved trajectories and all figures
python -m bpe_replay --mode replay --download

# Full refit with an adjustable process count
python -m bpe_replay --mode full --workers 10 --download
```

The notebook and CLI write to `outputs/<mode>/`. Each study produces `comparison.csv`, `per_seed.csv`, `accuracy.png`, `convergence.png` and `endpoints.png`. Fresh fits also write compressed trajectory arrays. Runs in the same mode reuse these filenames. Copy the output folder before changing settings if you need separate versions.

## How the methods differ

| Method | Replay order | Comparison with a competing adjacent pair |
| --- | --- | --- |
| LP1 | True target order | Favor the scheduled pair. Fit once. |
| V0 | Emit ready fully observed rules first. Keep the other rules in native order, inserting newly enabled observed rules at the earliest legal gap. | Favor the scheduled pair. |
| V1 | Same scheduling procedure as V0 | Reverse when the scheduled product is absent from the target vocabulary and the competing product is present. |
| V2 | Keep native pseudo order | Same reversal condition as V1. |

All three iterative methods retrain pseudo-BPE at each update. A reversal changes the LP inequality. The scheduled substitution is still applied where possible. V0 denotes the dependency-aware version throughout this repository.

## What the saved runs show

The table gives mean per-seed absolute error in percentage points. For V0–V2 it uses the time average of post-update iterates at η = 1. LP1 uses one known-order fit.

| Data | T | LP1 | V0 | V1 | V2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic, copied | 2,000 | 0.36 | 2.14 | **1.39** | 1.50 |
| RedPajama, copied, 1,000 | 200 | 0.00 | 3.44 | 2.37 | **2.30** |
| RedPajama, independent, 1,000 | 200 | 1.14 | 5.86 | 2.79 | **1.46** |
| RedPajama, independent, 5,000 | 200 | 0.73 | 4.74 | **3.14** | 3.32 |

Bold indicates the lowest iterative MAE per row. The notebook also shows the last iterate, intermediate checkpoints, individual starting points and both other synthetic learning rates. Each experiment uses a fixed target and reference panel per setting. The ten seeds measure algorithm variation conditional on that data.

## Project layout

```text
notebooks/replay.ipynb      Executed walkthrough and editable settings
configs/                    Full and quick presets
bpe_replay/
  experiment.py             Orchestration and archive checks
  synthetic.py              Text generation and iterative updates
  _synthetic_fit.py         Synthetic pair counting and full LP construction
  redpajama.py              Document splitting, pretokenization and auditing
  _download.py              Pinned downloads and checksums
  real.py                   Byte-level simulation and parallel trajectory fits
  ordering.py               V0 and V1 rule scheduling
  engine.cpp, native.py     Incremental pair counts and local compilation
  lp.py                     Real-text LP solver with constraint generation
  summary.py, plots.py      CSV exports, notebook tables and figures
  __main__.py               Command-line entry point
reference/                  Compact trajectory archives and provenance
tests/                      Unit tests and optional full-length checks
```

## Verify the implementation

The first command runs offline tests with a miniature fixture for the download and sample checks. The optional checks refit seed 7301 for the entire horizon at every setting and compare each coordinate to the archived trajectories.

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/check_long_replay.py synthetic
PYTHONPATH=. python tests/check_long_replay.py redpajama --raw ../data/redpajama
```

Adjust `--raw` to your local directory. The original workspace files were used to construct the archives. All generation, fitting and reporting code needed for replay is included here.
