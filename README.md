# Data Mixture Inference: What do BPE Tokenizers Reveal about their Training Data?

This repository contains all code for reproducing experiments from the paper [Data Mixture Inference: What do BPE Tokenizers Reveal about their Training Data?](https://arxiv.org/abs/2407.16607) Given a BPE tokenizer, our attack infers its training data distribution with high precision, recovering e.g., the proportion of different natural languages, code, and sources of data. In general, the attack will work for any set of data categories that are reasonably expected to cover the training data and have different "word" distributions. In controlled experiments, our attack performs 2 to 5 *orders of magnitude* better than baselines based on tokenizer encoding efficiency or analysis of the vocabulary. In robustness experiments (see §6), we show that the attack remains strong even when the attacker does not have access to the same data distribution, or when not all data categories are known to the attacker.

Please reach out to jhayase@cs.washington.edu and alisaliu@cs.washington.edu with any questions, including if you need help running the attack on new tokenizers.

# Small multilingual experiments using the paper's setup

The [progress report](REPORT.md) summarizes completed work and recorded results.

The experiment path uses the original `train_mixed_tokenizer.py` and
`train_tokenizer_or_dump_frequencies` in `utils.py`:

- Measure language weights by **UTF-8 bytes**.
- Shuffle each language's text-file list, select complete files, repeat files
  when necessary, and take a prefix of the final file to meet its byte budget.
- Preserve text inside files, including case, punctuation, digits, whitespace,
  and foreign-script words. Do not resample individual words or normalize text.
- Train byte-level BPE using `Digits(individual_digits=False)` followed by
  `ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)`.
- Use the paper's maximum vocabulary size of 30,000, including `[UNK]`.

A final prefix can extend by up to three bytes to finish a UTF-8 character.
`meta.json` records requested and actual byte counts and realized proportions.
Prefixes are retained under each trial's `.training_inputs/` so the training
input remains auditable; source files are never changed. Byte-level tokens
can be shared across scripts, as in the paper. We do not impose disjoint
alphabets in this setup.

## Environment

Training and vocabulary export need no Gurobi license. Gurobi is only needed
for the paper's solver in `run_solver.py`, which is not part of our estimator.
The lightweight training/analysis dependencies are declared in the `bilingual`
group in `pyproject.toml` and pinned in `requirements-bilingual.lock`:

```bash
# Inside a Slurm allocation on Klone; caches and environments stay on group storage.
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
# Create only if .venv does not already exist.
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --only-binary :all: requirements-bilingual.lock
uv pip check --python .venv/bin/python
```

Standard `.venv/bin/python` supports BPE training and vocabulary export.
The verified local `.venv-paper` environment described below reuses the
cached custom tokenizer build and is used for the current sweep. The custom
build is also needed for the paper's merge-frequency extraction. Use these
Python paths directly: plain `uv sync` or `uv run` selects the original project's
larger dependency set. To update the lightweight lock:

```bash
uv pip compile --group pyproject.toml:bilingual --python .venv/bin/python \
    --only-binary :all: -o requirements-bilingual.lock
```

## Small OPUS-100 experiment

The local directory `experiments/opus100_en_ru/paper_setup/` contains unchanged
English and Russian text from [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100).
Only two small public Parquet files were downloaded. The original validation
split supplies 2,000 training records per language, and the original test split
supplies 2,000 reference records. Each text shard concatenates 100 records with
blank lines, following the OSCAR preprocessing procedure. The source revision,
file hashes, preparation procedure, and dataset differences are in `manifest.json`.

| Setting | Paper's main experiments | Small local experiment |
| --- | --- | --- |
| Corpus | OSCAR-2301 | OPUS-100 English/Russian |
| Languages | 5–112 | 2 |
| Training bytes | 10 GB | 1 MB |
| Mixing and BPE | File prefixes; byte weights; byte-level BPE | Same procedure |
| Maximum vocabulary | 30,000 | 30,000 |

```bash
.venv-paper/bin/python train_mixed_tokenizer.py \
    --corpus_dir experiments/opus100_en_ru/paper_setup/train \
    --languages en,ru --alpha 0.3 --total_bytes 1000000 \
    --vocab_size 30000 --seed 10 \
    --output_dir experiments/opus100_en_ru/paper_setup/runs/example_alpha_030_seed_10
```

Here alpha is the English **byte** fraction. Omitting `--alpha` retains the
paper's random simplex weights; omitting `--languages` also samples categories.
The initial byte-based sweep uses alpha = 0.1, 0.3, 0.5, 0.7, 0.9 and seeds
0, 1, 2. Its artifacts are under `paper_setup/runs/` and its validation results
are in `paper_setup/summary.json`. Small corpora can exhaust available merges
before reaching the requested vocabulary limit; actual sizes are recorded.
This is a reduced-scale experiment on a different corpus, not a reproduction
of the paper's accuracy results. Alpha recovery is described below.

Each trial saves `tokenizer.json`, `vocab.json`, `merges.txt`, and `meta.json`.
Give a vocabulary-only estimator **only `vocab_only.json`**: it contains sorted
byte-level token strings with no IDs/ranks, and excludes the shared `[UNK]` token.
If the estimator is allowed reference data, use `paper_setup/reference/`.
Keep the ground-truth mixture metadata and merge list out of its inputs.
Trained output directories are never overwritten.

The earlier character-based, script-filtered pilot remains under
`experiments/opus100_en_ru/runs/`, but its manifest and summary are marked
**superseded**. Those results use a different experiment protocol and should
not be combined with the current byte-based sweep.

# Vocabulary tail estimator

[infer_mixture.py](infer_mixture.py) implements vocabulary comparison followed
by monolingual frequency measurements. It does not use Gurobi or the joint
tokenizer's merge list. The estimator receives a `vocab_only.json` list and two
reference text directories. The evaluation wrapper reads mixture metadata
only after the prediction has been saved.

The method has six steps:

1. Decode byte-level token strings back to UTF-8, then assign tokens with Latin
   letters to A and tokens with Cyrillic letters to B. Shared punctuation/digit
   tokens, incomplete UTF-8 fragments, mixed-script tokens, and other scripts
   are counted separately and excluded from boundary candidates.
2. Count the joint language-specific vocabulary sizes `n_A` and `n_B`.
   Train monolingual BPE models with the original pretokenizer, targeting
   `n_A + epsilon` and `n_B + epsilon` script-specific tokens. Increase the
   total vocabulary budget as needed to account for shared tokens, initial
   byte symbols, and foreign-script text. Stop if the reference corpus exhausts
   its merges. Models are cached by corpus content, requested size, and
   tokenizer version.
3. Subtract the monolingual initial script alphabet to estimate each language's
   merge boundary. Inspect a neighborhood from `tail` script merges before
   that boundary through `epsilon` after it. Using only joint vocabulary
   membership, select up to `tail` latest included and earliest excluded
   monolingual merges from that neighborhood.
4. Only after candidate selection, replay each monolingual merge list on its
   reference corpus. Record the selected pair's frequency immediately before
   its merge, normalized by the corpus's UTF-8 bytes. Replay includes shared
   merges too; frequencies are not final-token encoding counts. The replay
   counts overlapping pairs but applies merges without overlap, as BPE does.
5. Compare every selected A-included/B-excluded pair to obtain lower bounds,
   and every A-excluded/B-included pair to obtain upper bounds.
6. Report the intersection, conflict diagnostics, and a point estimate.

Precisely, for language `i`, let `V_i` be the script-classified subset of the
observed joint vocabulary and `n_i = |V_i|`. Let `a_i` count the monolingual
initial byte-alphabet tokens classified as language `i` (single-character
strings in the byte-level representation). The estimated number of learned
script tokens is `k_i = max(0, n_i - a_i)`. List monolingual merges in training
order, retaining only the first merge producing each distinct token of script
`i`; call this zero-indexed list `R_i`. Candidate selection is exactly:

```text
N_i = R_i[max(0, k_i - tail) : k_i + epsilon]  # Python slice, end exclusive
I_i = last  up to tail entries of N_i whose resulting token is in V_i
O_i = first up to tail entries of N_i whose resulting token is absent from V_i
```

The runs use `epsilon = 1024` and `tail = 32`. The monolingual vocabulary target
is `n_i + epsilon` **script-specific tokens**, rather than that many total
tokens; the total budget grows until this target is reached or merges are
exhausted. Candidate sets are fixed for all languages before measuring their
frequencies. A candidate retains its rank in the full monolingual merge list,
so replay still applies shared and other-script merges at their original ranks.

For candidate merge `r`, define its reference frequency as

$$
f_i(r) = \frac{c_i(r)}{B_i},
$$

where `c_i(r)` is its overlapping adjacent-pair count immediately **before its
own merge** during replay, and `B_i` is the actual UTF-8 byte count of the
reference corpus, including newlines. The same reference corpus trains the
monolingual model and supplies these counts. Thus `f_i` measures pair
occurrences per byte, not occurrences per word or final-token frequencies.
The unknown mixture weights throughout this README are also **byte fractions**.

For normalized monolingual frequencies, the constraints are

```text
alpha * a_in >= (1 - alpha) * b_out
(1 - alpha) * b_in >= alpha * a_out

lower = max[b_out / (a_in + b_out)]
upper = min[b_in / (a_out + b_in)]
```

With the default `--objective squared_hinge`, when `lower <= upper`, the point estimate is the interval midpoint. When the
constraints conflict, the raw endpoints remain visible and the point estimate
minimizes squared hinge violations on `[0, 1]`:

```text
sum(max(0, lower_threshold - alpha)^2)
  + sum(max(0, alpha - upper_threshold)^2)
```

This noise-handling rule weights each normalized comparison equally and uses
a scalar convex search. It is an implementation choice, not an additional
claim that conflicting inequalities are exact. Missing either constraint
direction produces `insufficient_evidence` and no point estimate. Such trials
are excluded from error and interval-coverage denominators and reported in
the status counts.

Use `--objective linear_slack` to minimize the sum of nonnegative slacks in
the original per-byte frequency inequalities instead:

```text
alpha * a_in + s_ab >= (1 - alpha) * b_out
(1 - alpha) * b_in + t_ab >= alpha * a_out
minimize sum(s_ab) + sum(t_ab), subject to s_ab,t_ab >= 0 and 0 <= alpha <= 1
```

There is one slack per comparison. This follows the linear-slack idea in
[the paper's §3.1](https://arxiv.org/html/2407.16607v2#S3.SS1), whose original
merge-list LP instead shares slacks by merge step and competing pair.
The two-language objective is a convex piecewise-linear function of alpha;
the implementation finds its minimum by sweeping frequency breakpoints, so
Gurobi and additional solver dependencies are unnecessary. This objective
does not divide individual inequalities by `a + b`; frequency scale therefore
affects their relative penalty, unlike the default squared normalized loss.

Linear-slack output includes `total_linear_slack` in occurrences per byte and
the entire minimizing range `optimal_alpha_lower` through `optimal_alpha_upper`.
The point estimate is its midpoint. A flat minimum is exposed rather than
reported as a unique recovered fraction. Strict constraint endpoints remain
visible for both objectives, and missing evidence still produces no estimate.
The minimizing range is not a statistical confidence interval.

The bounds rely on the monolingual merge trajectories approximating the
language-specific joint trajectories. Different scripts help identify token
membership, but shared bytes, foreign words, and finite reference samples can
break the exact prefix assumption. Outputs include prefix-mismatch counts,
candidate counts, corpus saturation, and raw pair counts so these failures
are inspectable. Strict intervals are algorithmic constraints, not calibrated
statistical confidence intervals.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv-paper/bin/python infer_mixture.py estimate \
    --vocab experiments/opus100_en_ru/paper_setup/runs/alpha_030/seed_0/vocab_only.json \
    --corpus-a experiments/opus100_en_ru/paper_setup/reference/en \
    --corpus-b experiments/opus100_en_ru/paper_setup/reference/ru \
    --epsilon 1024 --tail 32 \
    --cache experiments/inference_cache \
    --output experiments/inference_example.json

.venv-paper/bin/python infer_mixture.py evaluate \
    --runs experiments/opus100_en_ru/paper_setup/joint_v8000/runs \
    --reference experiments/opus100_en_ru/paper_setup/reference \
    --epsilon 1024 --tail 32 --seed 0 --max-trials 5 \
    --output experiments/inference_eval_example

.venv-paper/bin/python -m unittest discover -s tests -v
```

Evaluation records absolute error, MAE, RMSE, strict-interval coverage, and
the counts of feasible, conflicting, and insufficient-evidence results.
The first evaluation uses the original vocabulary limit; the additional
8,000-token trials use the same training bytes and file selections. Small
reference corpora can saturate before reaching the large vocabulary boundary.
See [REPORT.md](REPORT.md) for the measured results and artifact paths.

# Head stability across sampling

`script_examples/check_head_stability.py` tests whether early learned tokens
survive changes in the training sample. The current study fixes the vocabulary
limit at 8,000 and joint alpha at 0.5, with five file-sampling seeds in each of
the training and reference OPUS pools. It trains joint tokenizers and separate
English/Russian tokenizers on their exact marginal inputs. Joint budgets are
1 MB; each marginal has approximately 500 KB. A same-input repeat controls for
training variability. This study measures resampling stability; it does not
test the joint/monolingual interleaving claim.

The initial byte alphabet and `[UNK]` are excluded from learned-token heads.
For head size `k`, the study measures overlap between the two first-k token
sets, the mean fraction of those tokens present anywhere in the other full
vocabulary, and same-rank merge-pair agreement. It also records exact common
merge-prefix lengths, uninterrupted membership-prefix lengths, and whole
learned-vocabulary Dice overlap. Pairwise means and ranges are descriptive;
overlapping pairs are not independent statistical replications.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv-paper/bin/python -m script_examples.check_head_stability \
    --experiment experiments/opus100_en_ru/paper_setup \
    --output experiments/head_stability_repeat \
    --seeds 5 --total-bytes 1000000 --vocab-size 8000
```

Recorded results are under `experiments/opus100_en_ru/paper_setup/head_stability/`:
`summary.json`, `pairwise.json`, and `head_stability.png`/`.svg`. The small fixed
pools are reused and files are repeated, so within-pool comparisons are weaker
perturbations than switching OPUS splits. The [report](REPORT.md#head-stability-across-sampling)
contains the measurements and their interpretation.

# Exact marginal oracle test

`script_examples/check_exact_marginals.py` reuses the head study's independent
8k tokenizers, whose inputs are the exact English and Russian file multisets
used for the joint model, including repetitions and final prefixes. Historical
training-input fingerprints, byte counts, tokenizer versions, and preprocessing
settings are checked. This oracle diagnostic deliberately reads joint metadata
and merges; it is not an attack evaluation.

It compares projected language-specific joint merges with monolingual prefixes,
records vocabulary-prefix disagreements, and checks two frequency constructions:
the rank-implied last-in/first-out pair and the membership-selected tail pairs.
Raw counts from the exact samples already contain their mixture weights and
are compared directly. Normalized per-byte frequencies give the equivalent
alpha intervals. No minimum-violation estimate is used. Traces at the first
divergence measure both corpora's contributions in the same joint-prefix state.

```bash
.venv-paper/bin/python -m script_examples.check_exact_marginals \
    --study experiments/opus100_en_ru/paper_setup/head_stability \
    --pool train --seeds 5 --epsilon 1024 --tail 32 \
    --output experiments/exact_marginal_repeat
```

The unfiltered OPUS files are language-labeled but not script-pure. A separate
control keeps only whole ASCII-letter words from English and Cyrillic-letter
words from Russian, then puts one word on each line. Letter byte alphabets
are disjoint and the only shared byte, newline, cannot form a mergeable pair.
Both the joint and independent models are newly trained on these exact cleaned
inputs. The mixture fraction is recomputed after filtering. This control
changes preprocessing and is kept separate from the paper-style experiment.

```bash
.venv-paper/bin/python -m script_examples.check_exact_marginals \
    --disjoint-control-from experiments/opus100_en_ru/paper_setup/joint_v8000/runs/alpha_050/seed_0 \
    --epsilon 1024 --tail 32 \
    --output experiments/exact_disjoint_repeat
```

Recorded oracle results are in `paper_setup/exact_marginal_oracle/`; the
disjoint control is in `paper_setup/exact_marginal_disjoint_control/`.
See [REPORT.md](REPORT.md#exact-sample-independent-tokenizer-test) for outcomes
and a concrete example of cross-corpus counts changing a merge choice.

# Disjoint scripts with independent reference samples

The same diagnostic runner can remove access to exact samples while retaining
the pure-word preprocessing above. It purifies each existing training shard,
then reuses `train_mixed_tokenizer.py` to sample both joint and reference data
from that fixed pool: shuffled files, repetition as needed, final byte prefix.
No new data or held-out split is introduced. All training runs need a Slurm
allocation and the conservative thread settings shown above.

```bash
.venv-paper/bin/python -m script_examples.check_exact_marginals \
    --sampling-control-from experiments/opus100_en_ru/paper_setup/exact_marginal_disjoint_control \
    --sampling-corpus experiments/opus100_en_ru/paper_setup/train \
    --output experiments/disjoint_sampling_repeat \
    --seeds 3 --epsilon 1024 --tail 32
```

Five joint 8k tokenizers use alpha values 0.1, 0.3, 0.5, 0.7, 0.9 and one
million training bytes. Three independently drawn reference pairs each use
500,000 bytes per language; every reference pair evaluates all five joint
vocabularies. The estimator gets only the vocabulary export and reference
text. It saves both objective predictions before reading scoring metadata.
The prior exact-sample control is also rechecked through the same estimator.
Outputs retain source hashes, sampled-file metadata, candidate frequencies,
strict violations at the true alpha, objective values, and recovery errors.

The recorded run is `paper_setup/sampling_disjoint_8k/`. Trials share the
small underlying pool and joint/reference models, so the fifteen comparisons
are correlated. Repeating files meets the byte budget without creating new
independent observations. See the [report](REPORT.md#independent-sampling-with-disjoint-scripts)
for results.

# More languages: English, Russian, Greek, and Hebrew

`infer_mixture.py estimate-multilingual` extends the same vocabulary-only
candidate selection and monolingual frequency replay to distinct scripts.
The following specifies the exact estimator used in the four-language runs.
For `K` languages, fit all weights freely on the simplex

$$
\Delta_K = \left\{\boldsymbol\alpha\in\mathbb R^K:
\alpha_i\geq 0,\quad \sum_{i=1}^K\alpha_i=1\right\}.
$$

Using the candidate sets and per-byte frequencies defined above, form every
comparison `e = (i,p,j,q)` with `i != j`, `p` in `I_i`, and `q` in `O_j`.
Let `E` be this collection, omitting comparisons whose two frequencies sum
to zero. Define the violation and its scale by

$$
d_e(\boldsymbol\alpha)=\alpha_j f_j(q)-\alpha_i f_i(p),
\qquad h_e=f_i(p)+f_j(q),\qquad [x]_+=\max(0,x).
$$

An included merge from `i` should outrank an excluded merge from `j`, giving
the ideal inequality `d_e(alpha) <= 0`. These are cross-language comparisons
only. At `tail = 32`, there are at most `K(K-1) * 32^2` comparisons (12,288 for
four languages). We run both of the following estimators on the same evidence:

$$
\widehat{\boldsymbol\alpha}_{\mathrm{linear}}
\in\underset{\boldsymbol\alpha\in\Delta_K}{\operatorname{argmin}}
L_{\mathrm{linear}}(\boldsymbol\alpha),
\qquad
L_{\mathrm{linear}}(\boldsymbol\alpha)
=\sum_{e\in E}[d_e(\boldsymbol\alpha)]_+,
$$

$$
\widehat{\boldsymbol\alpha}_{\mathrm{squared}}
\in\underset{\boldsymbol\alpha\in\Delta_K}{\operatorname{argmin}}
L_{\mathrm{squared}}(\boldsymbol\alpha),
\qquad
L_{\mathrm{squared}}(\boldsymbol\alpha)
=\frac{1}{|E|}\sum_{e\in E}
\left[\frac{d_e(\boldsymbol\alpha)}{h_e}\right]_+^2.
$$

`linear_slack` is equivalently an LP minimizing `sum_e s_e` subject to
`d_e(alpha) <= s_e`, `s_e >= 0`, and `alpha` in the simplex: **one slack per
comparison**. Its loss has units of pair occurrences per UTF-8 byte.
`squared_hinge` gives each comparison equal weight after normalization by
`h_e`. The comparison between these estimators changes both the penalty shape
and the frequency normalization. This is our vocabulary-only adaptation of
the slack idea; it is not the paper's merge-list LP or its slack-sharing scheme.

For a fully specified point estimate, let `L*` be the minimum linear loss and
`F = {alpha in Delta_K : L_linear(alpha) <= L* + delta}`. For every coordinate
`i`, solve for a whole mixture vector `u_i^-` minimizing `alpha_i` over `F`
and a whole vector `u_i^+` maximizing it. The reported linear estimate is

$$
\widehat{\boldsymbol\alpha}_{\mathrm{linear}}
=\frac{1}{2K}\sum_{i=1}^K(\boldsymbol u_i^-+\boldsymbol u_i^+).
$$

The implementation clips tiny negative numerical values and renormalizes the
sum to one. It also reports the coordinate ranges; averaging their endpoints
independently would not necessarily give a feasible mixture. For numerical
conditioning, the LP divides all frequencies by their common maximum `S`.
It uses `delta = 0` when the strict inequalities are feasible; otherwise
`delta = S * max(1e-8, abs(L*/S) * 1e-9)`, saved as
`optimal_face_slack_tolerance` in original frequency units. HiGHS solves the
LPs with one thread and primal/dual feasibility tolerances of `1e-9`.

For conflicting constraints, the squared estimate is the SLSQP solution,
initialized at the uniform mixture, with analytic gradient, `ftol = 1e-14`,
and at most 2,000 iterations. If the strict inequalities are feasible, both
losses have zero minimum and the implementation reports the linear estimate
for both. The two-language CLI instead uses the interval-midpoint and scalar
search rules described above. Identical coefficient rows are compressed with
multiplicity weights, preserving every original comparison's loss.

Missing included or excluded candidates for any language, or no informative
comparisons, produces `insufficient_evidence` and no estimate. Solver failures
raise errors. Strict feasibility, violations, both losses, and linear optimum
ranges are saved as diagnostics. The inequalities depend on approximate
agreement of the monolingual and joint merge trajectories; sampling can
invalidate them. Neither strict feasible ranges nor linear optimum ranges
are statistical confidence intervals. Binary solver equivalence and exact
three/four-language controls are covered by tests.

```bash
.venv-paper/bin/python infer_mixture.py estimate-multilingual \
    --vocab experiments/opus100_four_languages/disjoint_v8000/runs/uniform/seed_0/vocab_only.json \
    --reference experiments/opus100_four_languages/disjoint_v8000/references/seed_0 \
    --languages en,ru,el,he --scripts LATIN,CYRILLIC,GREEK,HEBREW \
    --epsilon 1024 --tail 32 \
    --cache experiments/four_language_cli_cache \
    --output experiments/four_language_prediction.json
```

Training also accepts `--weights 0.25,0.25,0.25,0.25` with
`--languages en,ru,el,he`; weights replace `--alpha` for a specified mixture
of more than two languages. `--vocab_size 8000` remains the total joint limit.

The four-language control reuses the English/Russian OPUS validation shards
and adds only the Greek and Hebrew columns from `el-en` and `en-he` validation
Parquet files, respectively. The two new files total 330,014 bytes, at the
same dataset revision `805090dc28bf78897da9641cdf08b61287580df9` as before.
`experiments/opus100_four_languages/source_manifest.json` records provenance.
Each language has twenty raw shards of 100 records. Source text preparation
joins records with blank lines, as in the earlier experiment.

The runner retains whole ASCII English words and whole words of two-byte
Cyrillic, Greek, or Hebrew letters, one word per line. Continuation bytes can
overlap, but language-specific lead-byte sets and initial byte-pair sets are
verified disjoint. An exact-sample control checks all projected merge pairs
against independent prefixes before testing independent reference samples.
This is a script-pure mechanism control, separate from raw paper-style text.

```bash
# Run inside a Slurm allocation with the thread limits shown earlier.
.venv-paper/bin/python -m script_examples.check_exact_marginals \
    --multilingual-corpus experiments/opus100_four_languages/source \
    --output experiments/four_language_repeat \
    --seeds 3 --epsilon 1024 --tail 32
```

Five joint 8k models use one million bytes each: one equal mixture and four
mixtures assigning 55% to one language and 15% to each other language.
Three independent reference draws use 500,000 bytes per language from the
same cleaned pools. The existing byte file sampler is used for every draw;
no new held-out split is introduced. Results are recorded under
`experiments/opus100_four_languages/disjoint_v8000/` and interpreted in the
[report](REPORT.md#four-language-experiments).
An incomplete run can be resumed with the same command plus `--resume`.
The runner verifies the saved configuration, source text, model metadata, and
reference samples before reusing models and completed predictions. Original
and resumed code hashes are retained in separate manifests.

# Larger corpora with separate training and reference records

The full OPUS training files for `en-ru`, `el-en`, and `en-he` are now staged
in `experiments/opus100_four_languages/raw/` as `<pair>_train.parquet`, at the
same pinned revision as the pilot. The three files total 268,460,043 bytes.
English and Russian use the two columns of `en-ru`; Greek and Hebrew use
only their own column of the other two pairs. Each language starts with one
million records. The preparer checks the published SHA-256 hashes and streams
Parquet batches with one Arrow thread. `.venv-paper` already provides
`pyarrow==17.0.0`; the estimation pipeline itself does not require Arrow.

```bash
.venv-paper/bin/python -m script_examples.check_exact_marginals \
    --prepare-opus-training experiments/opus100_four_languages/raw \
    --output experiments/opus100_four_languages/training_pools_repeat
```

Preparation applies the same script-pure word filtering as the four-language
control, then deduplicates complete cleaned records per language. Word order
and word multiplicities within each retained record are preserved. A
deterministic BLAKE2b hash assigns each unique record to one of four pools:
`joint`, `references/seed_0`, `references/seed_1`, `references/seed_2`.
All four pools are disjoint in cleaned record identity. The manifest stores
source hashes, shard hashes, record counts, and byte counts; `record_ids/`
retains the identities for direct overlap checks. Shards end at record
boundaries and contain approximately 512 kB of one-word-per-line text.

The prepared run uses 10 MB per joint tokenizer and 5 MB per language per
reference draw. Its five mixtures and 8k vocabulary match the pilot.
Reference draws use different record pools. `--no_repeat` makes the existing
trainer reject a byte budget exceeding its source pool and reject repeated
files in saved metadata. This option is also available for standalone training.

```bash
# Inside an allocation with at least four CPUs; keep native thread limits at 1.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv-paper/bin/python -m script_examples.check_exact_marginals \
    --multilingual-corpus experiments/opus100_four_languages/training_pools_repeat \
    --prepared-pools --joint-bytes 10000000 --reference-bytes 5000000 \
    --output experiments/large_four_language_repeat \
    --seeds 3 --epsilon 1024 --tail 32 --workers 4
```

Workers are explicit and default to one. Independent model-training subprocesses
can use up to four workers in this example, with per-model logs. Inference uses
separate processes for the reference draws so tokenizer training directories
remain isolated. Larger monolingual reference models are reused by truncating
their BPE trajectories to the requested vocabulary size; tests verify that
these prefixes match fresh training at the smaller sizes. Predictions are
still saved before scoring reads mixture metadata. Add `--resume` to the same
command to reuse completed work after input verification.

Prepared data live in `experiments/opus100_four_languages/training_pools/`;
the recorded evaluation is `experiments/opus100_four_languages/large_disjoint_v8000/`.
See the [report](REPORT.md#larger-corpora-with-disjoint-record-pools) for data
amounts, overlap checks, and results.

# Repeated vocabulary and alpha sweep

The same runner supports a paired sweep over joint vocabulary sizes and
English byte fractions. The recorded configuration uses 2k/4k/8k/16k,
alpha 0.10/0.25/0.50/0.75/0.90, and two sampling seeds: 40 trials.
Russian, Greek, and Hebrew each receive `(1-alpha)/3` during training. The
estimator continues to fit an unconstrained four-language simplex; it is
not supplied the equal-remainder restriction.

```bash
# Within an allocation providing the requested worker CPUs; native threads stay at 1.
.venv-paper/bin/python -m script_examples.check_exact_marginals \
    --multilingual-corpus experiments/opus100_four_languages/training_pools \
    --prepared-pools --vocab-sweep 2000,4000,8000,16000 \
    --alpha-grid 0.1,0.25,0.5,0.75,0.9 --sweep-repeats 2 \
    --reuse-references-from experiments/opus100_four_languages/large_disjoint_v8000 \
    --joint-bytes 10000000 --reference-bytes 5000000 \
    --output experiments/repeated_vocab_alpha_sweep --workers 4
```

Each repetition uses a different joint-file sampling seed, paired with its own
record-disjoint reference pool. References are the same validated 5 MB draws
as the larger-data experiment. They are trained to an auxiliary budget above
the maximum joint size so their prefixes cover all requested script budgets;
the new native models are checked against the existing native 8k prefixes.

Each seed/alpha sample is trained at the largest joint vocabulary size.
The smaller joint tokenizers are exact greedy BPE prefixes, with copied sample
metadata and vocabulary-only exports. This preserves identical training bytes
across sizes and reuses the tested prefix implementation. Every size/repetition
also checks the exact-sample merge projection control. Joint samples can overlap
across repetitions because they are drawn from the same training pool.

The output contains a root `summary.json`, `results.csv` (both objectives),
per-case predictions and candidate frequencies, and `alpha_error.png`/`.svg`.
The plot shows mean English-alpha absolute error and the min/max range across
seeds. These ranges are descriptive, not confidence intervals. Both English
alpha error and full-mixture MAE are retained; missing-evidence trials remain
explicit abstentions. Add `--resume` to reuse completed cohorts after checking
the saved configuration. Epsilon 1024 and tail 32 stay fixed across sizes.

The recorded run is `experiments/opus100_four_languages/vocab_alpha_sweep/`.
See the [report](REPORT.md#repeated-vocabulary-and-alpha-sweep) for results.

# Existing local paper artifacts on Klone

The original checkout is `/gscratch/sewoong/jhayase/oh/tokenizer-attack`.
Its `test-for-jon/` directory contains per-language vocabularies, merge lists,
and single pair-count dictionaries for `af,bg,en,es,ko,ky,ro,yo`, plus a mixed
merge list. These are early artifacts: they lack the ground-truth mixture
metadata and per-merge `all_pair_counts.json` required by the current solver.
The checkout's `experiments` and `results` are symlinks into inaccessible
`/gscratch/xlab/alisaliu/hack-tokenizers/` directories, not local copies.

For the original attack, `.venv-paper` reuses the original `tatk` environment's
Python 3.12 dependencies and installs its cached custom tokenizer wheel locally:

```bash
uv venv --python /gscratch/sewoong/jhayase/bin/miniforge3/envs/tatk/bin/python \
    --system-site-packages .venv-paper
uv pip install --python .venv-paper/bin/python --no-deps \
    /gscratch/sewoong/jhayase/.cache/pdm/wheels/51/05/52/81b392b7eedd2899f73917e438b592d84a3ef2a069cf8dd855/tokenizers-0.16.0.dev0-cp312-cp312-linux_x86_64.whl
```

This wheel was verified to train byte-level BPE and emit `all_pair_counts.json`
when replaying a merge list. The original active `tatk` tokenizer (0.20.0) did
not emit these counts; use `.venv-paper/bin/python` for the paper's workflow.
LLM-specific configurations are imported only when requested, so the older
wheel can run controlled training without newer pretokenizer API requirements.
`dump_frequencies.py` now resolves its input paths before changing directory;
it no longer depends on the authors' hard-coded working directory.

At the time of setup, the configured Gurobi token server was unreachable,
including outside the command sandbox. The old OSCAR corpus path was missing
and the alternate xlab path was inaccessible. Thus training and frequency
extraction are verified on a tiny bilingual sanity check; a full multilingual
paper reproduction still needs accessible corpus/artifacts and a working
Gurobi license. The local shared environment and cached wheel are reused
without modifying the original checkout.
The check's log and summary are in `experiments/paper_environment_smoke/`:
training learned 195 merges, and replay produced 196 count snapshots for
each of English and Greek using the existing scripts.

# Download data
We use the [Oscar](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301) dataset for mixtures of natural languages, [RedPajama-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T) [Github split](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T/blob/main/urls/github.txt) for mixtures of programming languages, and [RedPajama-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T) for mixtures of domains. To recreate the dataset, please follow the instructions in `preprocessing/`.

We also provide a subset of our experiment files in a [GitHub release](https://github.com/alisawuffles/tokenizer-attack/releases) for testing and to demonstrate the directory structure.

# Setting up the environment

**Important note**: our project depends on a custom [fork](https://github.com/alisawuffles/tokenizers-bpe-attack) of [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers) which conflicts with the original.
Because of this, we recommend *always installing this project in its own virtual environment*.

Our project depends on [Gurobi](https://www.gurobi.com/) and requires rust and C++ compilers to build. You can obtain a free Gurobi academic license [here](https://www.gurobi.com/academia/academic-program-and-licenses/).

## Using Conda

```
conda create -n tokenizer-attack python=3.12 rust cxx-compiler gurobi::gurobi
conda activate tokenizer-attack
# in the project root
pip install -r requirements.txt
```

## Using [PDM](https://pdm-project.org)

Install rust, g++, and Gurobi using your preferred method, then run `pdm install`.

# Reproducing controlled experiments
There are three steps to reproducing our main experiments, where we train tokenizers on known mixtures of data categories and evaluate our attack's effectiveness at reconstructing the true data mixture.

1. **Train tokenizers on mixtures of data categories.**

   See `script_examples/train_tokenizer.sh` for an example script. This will create `merges.txt` and `meta.json` file in the specified `output_dir` (e.g., `experiments/mixed_languages/n_112/0`), as well an empty directory for every data category in the mixture.
   
3. **Apply the learned merge lists to the corpus.**

   This applies the learned merge list step by step to the corpus, recording the frequency of all possible merges at each step. This will create `all_pair_counts.json` and `meta.json` inside the category subdir (e.g., `<output_dir>/en`). This needs to be run once for every possible data category; see `script_examples/get_merge_frequencies.sh` for an example script.
   
3. **Run the solver.**

   Run `python run_solver.py <output_dir>`. The final predictions can be found in `solution_[options].json` where `[options]` contains the solver parameters.

In `notebooks/experimental_results.ipynb`, you can find scripts for calculating the mean MSE over test trials and visualizing results.

# Apply our attack to a new, off-the-shelf tokenizer
Try applying our attack to new tokenizers! Skip step 1 if you are reproducing results on a tokenizer we included. You can also find detailed predictions for the tokenizers we considered in the `solution_pairs_X.json` files (where `X` is ~30K) in `experiments/llm_tokenizers`.

1. **Specify tokenizer configuration.**

   Add the normalization and pretokenization configuration for your tokenizer of interest to `llm_tokenizer_configs.py`. If the tokenizer has a `tokenizer.json` available ([example for `GPT-4o`](https://huggingface.co/Xenova/gpt-4o/blob/main/tokenizer.json)), this information can usually be found in the `normalizer` and `pre_tokenizer` fields. Otherwise, you may need to reconstruct the pretokenization rules via manual inspection.

   Some common axes of variation include: (1) Is this a byte-level or character-level tokenizer? (2) Are digits merged with each other? (3) Are punctuation merged with neighboring punctuation, or with neighboring non-punctuation characters? Please see the [`tokenizers.pre_tokenizers`](https://huggingface.co/docs/tokenizers/en/api/pre-tokenizers) documentation to understand the available options. Reconstructing pretokenization rules perfectly is not necessary, but it is helpful so that the set of possible merges considered at every time step by our attack as close as possible to the true set considered during tokenizer training.
   
2. **Specify the tokenizer's merges.**

   Create an `output_dir` for your tokenizer (e.g., `experiments/llm_tokenizers/gpt4o`) and add the corresponding `merges.txt`. For many tokenizers, this is directly available ([example for `GPT-4o`](https://huggingface.co/Xenova/gpt-4o/blob/main/merges.txt)). Some tokenizers trained with `sentencepiece` may have blocks of redundant merges, which is an artifact of the conversion from the `sentencepiece` to HuggingFace `tokenizers` format (see §C.3); these can be removed with the code in `notebooks/clean_merge_list.ipynb`. Additionally, if you have reason to believe that some merges are manually added by tokenizer creators and not learned organically by the BPE algorithm (e.g., the merges of spaces in `Gemma`'s merge list, see §C.4 for details), then you can remove them manually.
   
3. **Apply the merge list to the corpus.**

   This applies the learned merge list step by step to the corpus, recording the frequency of all possible merges at each step. This will create a category subdir (e.g., `<output_dir>/en`) and `all_pair_counts.json` and `meta.json` inside the category subdir. This needs to be run once for every possible data category; see `script_examples/get_merge_frequencies_llm.sh` for an example script.
   
4. **Run the solver.**

   Run `python run_solver.py <output_dir>`. The final predictions can be found in `solution_[options].json` where `[options]` contains the solver parameters.

# Citation
```
@inproceedings{hayase-etal-2024-data,
      title={Data Mixture Inference: What do {BPE} Tokenizers Reveal about their Training Data?},
      author={Jonathan Hayase and Alisa Liu and Yejin Choi and Sewoong Oh and Noah A. Smith},
      booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
      year={2024},
      url={https://openreview.net/forum?id=EHXyeImux0}
}
```
