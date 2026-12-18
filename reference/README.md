# Reference trajectories

The four compressed NumPy archives contain post-update estimates from the earlier BPE comparisons. They are loaded with `allow_pickle=False`. [archives.json](archives.json) lists the exact reference design and SHA-256 digests. The notebook recomputes summary statistics and plots directly from these arrays. The quick and full modes fit their own trajectories.

| Archive | Origin in the original BPE workspace | Shape of `paths` |
|---|---|---|
| `synthetic.npz` | `simulation/lp1_v0_v1_v2_comparison/ten_seed_comparison/results.npz` | 3 rates × 3 methods × 10 seeds × 2,000 updates × 3 sources |
| `redpajama_copies_1000.npz` | `simulation/experiment/results/copies_1000_m128_t200/` | 3 methods × 10 seeds × 200 updates × 3 sources |
| `redpajama_independent_1000.npz` | `simulation/experiment/results/independent_1000_m128_t200/` | Same |
| `redpajama_independent_5000.npz` | `simulation/experiment/results/independent_5000_m128_t200/` | Same |

Methods are ordered V0, V1 and V2. Synthetic sources are Garden, Sailing and Weather. Real sources are Wikipedia, GitHub and arXiv. All shares are fractions. Each archive includes `starts`, `seeds`, `lp1` and `paths`. The first path index on the update axis represents update 1. The synthetic conversion moves the learning-rate axis first and removes the initial point from the update axis. Real archives also retain the target order, per-update times, LP1 time and sampling settings. The real 5,000-excerpt archive joins two consecutive 100-update segments.

The complete synthetic simulation used Python's random generator for pseudo sampling and NumPy for starts. The RedPajama simulation used NumPy for both with matched seeds, preserving the original first-draw overlap. The real stage uses a single document split at seed 18471. See the [RedPajama manifest](redpajama_manifest.json) for file provenance. The repository excludes the original JSONL files.
