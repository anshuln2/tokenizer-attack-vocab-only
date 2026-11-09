# Multilingual tokenizer experiment progress

26 October–9 November 2026

The project studies whether a tokenizer's vocabulary alone can reveal the
language mixture used to train it. The training pipeline and vocabulary-tail
estimator are implemented. The initial experiments trained 15 English–Russian tokenizers with a
30,000-token limit and five additional tokenizers with an 8,000-token limit.
The experiments follow the paper's byte-based mixing procedure on a smaller,
publicly accessible corpus.

## Environment and code reuse

We retained the existing training workflow in [train_mixed_tokenizer.py](train_mixed_tokenizer.py)
and [utils.py](utils.py), adding explicit language selection, mixture fraction,
random seed, and vocabulary limit. Metadata records requested and realized
mixtures, selected files and their multiplicities, and actual vocabulary sizes.
Final file prefixes are saved inside the trial directory without modifying
the source corpus. We also removed a hard-coded working directory from
[dump_frequencies.py](dump_frequencies.py).

Two Python 3.12 environments are available. `.venv` contains standard
Hugging Face tokenizers and analysis libraries, pinned in
[requirements-bilingual.lock](requirements-bilingual.lock). `.venv-paper`
reuses dependencies from Jon's original environment and a cached custom
tokenizer wheel, version `0.16.0.dev0`. The final sweep used this cached build.
Digit grouping is explicitly configured so the two environments use the same
pretokenization rules. Runs used one CPU thread inside the existing Slurm
allocation; no GPU computation was needed.

The custom fork's frequency-extraction path also passed a tiny bilingual
sanity check: 195 learned merges produced 196 count snapshots per language.
Gurobi is needed only for the paper's linear-programming solver, not for
training tokenizers or running our own recovery algorithm.

## Data and training protocol

An accessible OSCAR corpus was not found in the original project locations.
Jon's directory contains older multilingual vocabularies and pair-count
artifacts, but not the complete corpus and metadata needed for new controlled
experiments. We therefore downloaded approximately 620 KB of ungated
[OPUS-100 English–Russian data](https://huggingface.co/datasets/Helsinki-NLP/opus-100),
with the source revision and hashes saved in a [manifest](experiments/opus100_en_ru/paper_setup/manifest.json).

The original validation split supplies 2,000 paired records for training;
the original test split supplies 2,000 paired reference records. Each language
has 20 text shards containing 100 records apiece, separated by blank lines.
Text is preserved, including punctuation, digits, whitespace, case, and
foreign-script words.

Following the [paper's setup](https://arxiv.org/html/2407.16607v2#S4.SS1),
alpha is the English fraction of UTF-8 training bytes. The loader shuffles
each language's file list, takes whole files, repeats files when necessary,
and uses a prefix of the final file to reach its budget. It preserves text
order within each file. Byte-level BPE uses `Digits(individual_digits=False)`
followed by `ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)`.
The vocabulary limit includes `[UNK]` and is configurable through `--vocab_size`.

The differences from the paper's main experiments are the corpus
(OPUS-100 rather than OSCAR-2301), two languages rather than 5–112, and
1 MB per trial rather than 10 GB. Repeating source files increases training
volume, not the amount of independent text. Byte-level tokens can overlap
across scripts; this setup does not enforce disjoint alphabets.

## Completed experiments

We trained five mixture fractions with seeds 0, 1, and 2, requesting
1,000,000 bytes and a maximum vocabulary of 30,000 per trial.

| Requested English byte fraction | Trials | Actual vocabulary size range |
| --- | --- | --- |
| 0.1 | 3 | 28,116–28,298 |
| 0.3 | 3 | 30,000 |
| 0.5 | 3 | 30,000 |
| 0.7 | 3 | 30,000 |
| 0.9 | 3 | 21,946–22,116 |

All 15 trials completed. Smaller vocabularies occur when the available text
exhausts possible merges before reaching the requested limit. Realized byte
fractions differ from requested fractions by less than `1e-6`; metadata
accounts for integer budgets and UTF-8 boundary adjustments.

Earlier synthetic and script-filtered OPUS pilots used character budgets
and individual-word resampling. They are superseded and are kept separate
from these results.

## Validation and artifacts

Checks covered UTF-8 cuts through two-, three-, and four-byte characters;
file repetition and measured byte counts; source-file integrity; the original
pretokenizer settings; seed repeatability; endpoint mixtures; invalid inputs;
overwrite protection; and tokenizer reload. Every sweep input decoded as
valid UTF-8, and all training and reference source hashes remained unchanged.
The [checks](experiments/opus100_en_ru/paper_setup/checks.json) and
[sweep summary](experiments/opus100_en_ru/paper_setup/summary.json) record the results.

Each trial under `experiments/opus100_en_ru/paper_setup/runs/` contains the
full tokenizer, vocabulary, merges, and metadata. A vocabulary-only estimator
should receive only `vocab_only.json`: sorted token strings without token IDs,
merge ranks, or `[UNK]`. Separate reference text is under `paper_setup/reference/`
if the algorithm permits reference data. Generated data and run artifacts are
local and excluded from Git.

For another trial using the same protocol:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv-paper/bin/python train_mixed_tokenizer.py \
    --corpus_dir experiments/opus100_en_ru/paper_setup/train \
    --languages en,ru --alpha 0.3 --total_bytes 1000000 \
    --vocab_size 8000 --seed 10 \
    --output_dir experiments/opus100_en_ru/paper_setup/runs/example_vocab_8000
```

## Vocabulary tail estimator and recovery evaluations

[infer_mixture.py](infer_mixture.py) assigns vocabulary strings to scripts after
decoding their byte representation, trains slightly larger monolingual
models, and selects included/excluded tail candidates by vocabulary membership.
Only then does it replay monolingual merges to obtain pair frequencies per
UTF-8 byte and construct lower/upper constraints on alpha. Shared tokens and
incomplete UTF-8 fragments are excluded from candidate comparisons, with
counts reported. The joint merge list and mixture metadata are not estimator
inputs; the evaluation wrapper saves predictions before reading ground truth.

The implementation accounts for shared-token overhead when requesting
`n_language + epsilon` script-specific tokens. It reports saturation and
insufficient evidence when the corpus cannot reach a usable boundary.
A feasible interval yields its midpoint. Conflicting constraints retain their
raw endpoints and produce a point estimate minimizing squared hinge violations;
this noise-handling rule is an implementation choice. The full algorithm,
assumptions, and commands are documented in the
[README](README.md#vocabulary-tail-estimator).

Evaluations used seed 0, epsilon = 1,024, and up to 32 included/excluded
candidates per language. The five additional 8k joint tokenizers use exactly
the same training bytes and file selections as the corresponding 30k trials.

| Joint vocabulary limit and reference data | Scored trials | MAE | RMSE | Strict constraint status |
| --- | --- | --- | --- | --- |
| 30k, held-out reference | 0/5 | — | — | 5 insufficient evidence |
| 8k, held-out reference | 5/5 | 0.0447 | 0.0520 | 5 conflicting |
| 8k, same source pool | 5/5 | 0.0467 | 0.0522 | 5 conflicting |

For the 8k held-out evaluations, the point predictions were:

| Actual English byte fraction | Estimated fraction |
| --- | --- |
| 0.1 | 0.1783 |
| 0.3 | 0.3680 |
| 0.5 | 0.4967 |
| 0.7 | 0.6661 |
| 0.9 | 0.8600 |

The held-out MAE is approximately 4.5 percentage points. All strict
intersections were empty in both 8k evaluation settings; the reported point
estimates therefore use the minimum-violation rule. These results do not
validate exact recovery bounds. At the 30k limit, the tiny reference corpora
cannot supply the required boundary evidence, so all five trials abstain;
they are excluded from error and coverage denominators. The same-source-pool
diagnostic uses the complete original training pool, not the exact shuffled,
repeated, and truncated input of each trial.

Detailed predictions include raw counts, candidates, prefix mismatches,
saturation diagnostics, strict endpoints, and constraint violations. Results
are in [inference_results.json](experiments/opus100_en_ru/paper_setup/inference_results.json),
with per-case artifacts under `inference_heldout_30k/`, `inference_heldout_8k/`,
and `inference_samepool_8k/` in the experiment directory.

The [estimator tests](tests/test_infer_mixture.py) cover script decoding,
overlapping pair counts, replay against independent Hugging Face prefix
models and the cached fork's native count export, constraint directions, noisy conflicts, missing evidence, vocabulary
order invariance, and separation of prediction from truth. An ideal disjoint
source fixture yields a feasible interval containing its known mixture.

## Head stability across sampling

On 27 October we checked sampling stability at an 8k vocabulary limit, with
joint alpha fixed at 0.5. We used five sampling seeds in each of the two OPUS
splits and trained joint, English-only, and Russian-only models: 30 study
models in total, with one existing joint model reused, plus a repeat control.
Monolingual inputs are the exact marginals of each joint sample, approximately
500 KB per language; joint inputs are 1 MB. All six pool/model groups have five
distinct weighted input multisets. Sampling follows the same file-selection,
repetition, and final-prefix procedure as the other experiments.

The table reports mean head survival: the fraction of the first k distinct
learned tokens found anywhere in another model's complete learned vocabulary,
averaged over both directions. The shared initial byte alphabet and `[UNK]`
are excluded. Exact merge-prefix agreement requires the same merge pairs in
the same order from the beginning.

| Model | Comparison | First 100 survival | First 1,000 survival | Median exact merge prefix |
| --- | --- | --- | --- | --- |
| English | Within training pool | 100.00% | 99.72% | 12 |
| English | Across OPUS splits | 100.00% | 95.24% | 12 |
| Russian | Within training pool | 99.70% | 98.45% | 20 |
| Russian | Across OPUS splits | 99.50% | 95.84% | 20 |
| Joint | Within training pool | 100.00% | 99.50% | 31 |
| Joint | Across OPUS splits | 100.00% | 97.64% | 20 |

Within the training pool, the joint models had identical first-100 learned
_token sets_ in all ten pairwise comparisons, although their median exact
merge-prefix agreement was only 31 steps. Across splits, 95.8% of the first-100
joint token sets overlapped, and all of those head tokens appeared somewhere
in the other full vocabulary. At head size 6,000, cross-split survival fell
to 61.8% for English, 61.1% for Russian, and 72.7% for the joint models.
Whole learned-vocabulary Dice overlap across splits was about 52.4%, 52.4%,
and 63.1%, respectively.

The identical-input control reproduced all 7,827 merges. Source-shard hashes
and tokenizer settings were unchanged, and marginal input multisets matched
the corresponding joint inputs. Four focused measurement tests passed.

These observations support a stable early vocabulary membership more strongly
than a stable exact ordering. They do not justify an exact prefix assumption
for thousands of tokens: the median uninterrupted membership prefix for
cross-split joint comparisons was 167.5 learned tokens, despite 97.6% survival
among the first 1,000. The remaining head disagreements are sparse but can
occur well before the tail. The small fixed OPUS pools and repeated files
limit generalization; these pairwise statistics are not confidence intervals.

The reproducible runner is
[check_head_stability.py](script_examples/check_head_stability.py). Detailed
[measurements](experiments/opus100_en_ru/paper_setup/head_stability/summary.json),
[pairwise results](experiments/opus100_en_ru/paper_setup/head_stability/pairwise.json),
and a [plot](experiments/opus100_en_ru/paper_setup/head_stability/head_stability.png)
are saved locally. The exact-sample joint/monolingual interleaving question
is tested below.

## Exact sample independent tokenizer test

We compared independently trained English/Russian models with the joint model
on all five alpha = 0.5 training samples from the stability study. Input
fingerprints match those recorded at training time, including file repetitions
and truncated prefixes. All models use the same tokenizer build and
preprocessing. The independent 8k models extend well beyond the joint
language-specific cutoffs, so no additional independent training was needed.
These are oracle tests with the actual input sizes revealed; they are not
alpha-recovery benchmarks.

### Unfiltered OPUS results

No seed had an exact projected monolingual prefix for either language.
Across seeds, the joint vocabulary matched 94.47–95.67% of the expected English
monolingual prefix and 97.60–98.72% of the Russian prefix as unordered sets.
The first absent English token occurred at script rank 324–740; the first
absent Russian token occurred at rank 102–987. Disagreements therefore extend
beyond a handful of final tokens, even with identical samples.

The single rank-implied boundary comparison gave the known alpha in 5/5 cases,
with all four boundary counts equal to six. However, the presumed English
last-in token was actually absent from the joint vocabulary in every case.
The count equality does not establish a correct included/excluded boundary.
Using actual vocabulary membership to choose up to 32 tail candidates instead
gave conflicting intervals in 5/5 cases: approximately [0.54545, 0.40000].
No fallback fit was used.

The raw corpora violate the disjoint-script assumption. In seed 0, the
English sample contains 1,184 basic Cyrillic letters and the Russian sample
contains 11,537 ASCII Latin letters. At the first English divergence, the
following counts were measured in the same joint-prefix state:

| Candidate merge result | English contribution | Russian contribution | Joint total |
| --- | --- | --- | --- |
| `or` | 3,194 | 94 | 3,288 |
| ` w` | 3,218 | 42 | 3,260 |

English alone prefers ` w`, while summing both corpora makes `or` more frequent.
This directly demonstrates cross-corpus coupling without sampling error. The
joint replay counts also equal the sums of the two marginal replay counts at
every traced event.

### Genuinely disjoint control

A separate control removes foreign-script words, punctuation, and digits,
retains whole ASCII English and Cyrillic Russian words, and places each word
on its own line. This creates disjoint letter-byte alphabets; the isolated
shared newline cannot participate in a merge. The control deliberately changes
preprocessing and does not replace the unfiltered paper-style results.

We retrained a joint 8k model and two independent 8k models on these exact
cleaned inputs. Filtering produced 458,017 English bytes and 463,040 Russian
bytes, giving a known English fraction of 0.4972732415. Both full projected
merge sequences matched their independent prefixes exactly: all 4,657 English
merges and all 3,223 Russian merges. This comparison includes incomplete UTF-8
merge products by assigning them through the disjoint byte alphabets.

All 2,048 membership-selected boundary inequalities held. The strict lower
and upper bounds both equaled 0.4972732415, containing the known fraction
without a fallback fit. This is a positive oracle result for the disjoint
mechanism; it does not measure recovery accuracy with independently sampled
reference corpora. Script filtering and removal of mergeable shared content
were changed together, so this control does not isolate their separate effects.

The runner is [check_exact_marginals.py](script_examples/check_exact_marginals.py).
The [unfiltered oracle results](experiments/opus100_en_ru/paper_setup/exact_marginal_oracle/summary.json)
and [disjoint control](experiments/opus100_en_ru/paper_setup/exact_marginal_disjoint_control/summary.json)
include raw frequencies, prefix mismatches, boundary membership flags, and
cross-corpus contributions. Six focused diagnostic measurement tests passed.

## Independent sampling with disjoint scripts

We removed access to the exact training samples while retaining the pure-word
preprocessing and 8k joint vocabulary limit. Each of the original twenty
English and twenty Russian training shards was filtered with the same whole-word
rule as the disjoint oracle, preserving retained word multiplicities and putting
one word per line. The resulting pool contains 157,543 English and 287,404
Russian UTF-8 bytes; letter-byte alphabets remain disjoint and newline remains
an isolated, unmergeable pretoken.

Five joint tokenizers use target alpha values 0.1, 0.3, 0.5, 0.7, 0.9, a one-million-byte
budget, and sampling seed 0. All reached exactly 8,000 vocabulary entries.
Three independent reference draws use 500,000 bytes per language and seeds
10000/10001, 10002/10003, 10004/10005 for English/Russian. Both joint and reference
data use the existing paper-style file shuffle/repeat/final-prefix sampler on
the same cleaned pool. No held-out split or additional distribution shift was
introduced. All fifteen reference/joint marginal fingerprints differ.

### Linear slack objective

The estimator now supports `--objective linear_slack`. For every selected
A-included/B-excluded comparison it requires
`alpha*a_in + s_ab >= (1-alpha)*b_out`, and for the reverse comparison
`(1-alpha)*b_in + t_ab >= alpha*a_out`. Frequencies are per UTF-8 byte;
slacks are nonnegative and the objective is `sum(s_ab) + sum(t_ab)`.
There is one slack per comparison. The paper's original LP instead shares
slacks by merge step and competing pair; this is an adaptation to our
vocabulary-only boundary method, not a reproduction of that LP.

For two languages, eliminating each slack gives a convex piecewise-linear
function of alpha. A sweep of its weighted breakpoints gives the whole
minimizing-alpha interval without Gurobi or a new dependency. We report that
range and use its midpoint for a point estimate. Unlike the previous squared
hinge rule, the new objective uses frequency residuals without dividing each
comparison by `a+b`. Thus the comparison changes both the penalty and its
normalization; it does not isolate L1 versus L2 loss alone. Strict endpoints
and missing-evidence handling are retained. Neither the strict bounds nor the
minimizing range is a calibrated confidence interval.

### Results

The prior exact-sample control was rechecked through the vocabulary-only
estimator: both objectives recover alpha 0.4972732415 exactly, all 2,048
inequalities hold, and total linear slack is zero. For independent samples,
epsilon remains 1,024 and tail size 32. All four candidate groups contain
32 merges, giving 2,048 comparisons per trial. Both objective predictions
use identical candidates and measured frequencies and are saved before
ground-truth metadata is read for scoring.

| Target alpha | Linear slack mean estimate (range over three references) | Squared normalized hinge mean estimate (range) |
| --- | --- | --- |
| 0.1 | 0.074074 (0.074074–0.074074) | 0.093375 (0.092187–0.094757) |
| 0.3 | 0.269231 (0.250000–0.307692) | 0.300105 (0.298346–0.303221) |
| 0.5 | 0.500000 (0.500000–0.500000) | 0.461695 (0.456534–0.464630) |
| 0.7 | 0.750000 (0.750000–0.750000) | 0.692122 (0.689035–0.696022) |
| 0.9 | 0.906250 (0.906250–0.906250) | 0.872670 (0.871620–0.873639) |

Across all fifteen trials, linear slack has MAE **0.023614** and RMSE
**0.031297**, versus **0.016436** and **0.021674** for squared normalized
hinge. Mean absolute error is computed across individual trials, not from
the averaged estimates above. Actual byte fractions, including UTF-8 prefix
rounding, are recorded in each score file.

All **15/15 strict intersections conflict**. At the true alpha, between
1,088 and 2,048 of the 2,048 comparisons are violated. Linear slack has a
unique minimizer in each of these trials; the implementation also tests and
reports flat minima when present. Sampling differences alone therefore suffice
to break the exact inequalities in this setting. Slack gives a usable fit,
but the linear formulation does not improve aggregate error over the existing
squared rule here. It is more accurate near alpha 0.5 and 0.9 and less accurate
at 0.1, 0.3, and 0.7.

These are fifteen correlated evaluations of five joint models with three
reference pairs from one small, repeatedly sampled corpus. Repetition meets
the byte budget without creating additional independent text. This is a
sampling mechanism experiment, not evidence of accuracy on a large corpus.

The [summary](experiments/opus100_en_ru/paper_setup/sampling_disjoint_8k/summary.json),
[manifest](experiments/opus100_en_ru/paper_setup/sampling_disjoint_8k/manifest.json),
and [validation](experiments/opus100_en_ru/paper_setup/sampling_disjoint_8k/validation.json)
retain predictions, raw candidate frequencies, sampling provenance, errors,
and checks of original-source hashes and reference word multisets. The existing
[diagnostic runner](script_examples/check_exact_marginals.py) supports
`--sampling-control-from`; see README for the command. All 21 tests passed
with the counting fork; the stock environment passed 20 and skipped the one
native-count-export test. Tests cover linear minima, frequency weighting,
flat optima, missing evidence, and vocabulary-only input access.

## Four-language experiments

We extended the vocabulary-only boundary method to **English, Russian, Greek,
and Hebrew**, keeping the total joint vocabulary limit at **8,000**. The
English/Russian validation shards are reused. The only new downloads are the
Greek and Hebrew OPUS validation Parquet files, totaling 330,014 bytes, from
the same pinned revision `805090dc28bf78897da9641cdf08b61287580df9`.
Their translation columns each supply 2,000 records, grouped into twenty raw
shards exactly as before. English translations from these additional pairs
are not added to the English pool.

The script-pure control retains whole ASCII English words and words containing
only two-byte Unicode letters of each other language's script. Combining marks,
foreign words, digits, punctuation, and longer UTF-8 letters are excluded.
Each retained word occupies one line. This keeps the mechanism control
separate from raw multilingual text and the paper's unfiltered experiments.

| Language | Clean pool bytes | Retained words |
| --- | ---: | ---: |
| English | 157,543 | 27,518 |
| Russian | 287,404 | 21,918 |
| Greek | 168,977 | 15,467 |
| Hebrew | 107,602 | 12,172 |

Distinct scripts do not imply distinct UTF-8 byte alphabets: the three
non-Latin scripts share continuation bytes. Instead, the control verifies
distinct language-specific lead-byte sets and disjoint initial merge-pair
sets. Every learned merge product contains a unique language marker. The
shared newline remains an isolated pretoken, so it cannot create shared
merge candidates. We also verify actual joint/independent merge interleaving,
rather than relying on script labels alone.

### Estimator extension

For every ordered language pair `i != j`, we form
`alpha_i*f_i(in) + s_ij >= alpha_j*f_j(out)` from vocabulary-selected tails,
with `alpha_i >= 0` and `sum(alpha_i) = 1`. There is one nonnegative slack
per comparison. The monolingual training, content cache, vocabulary-only
candidate selection, and pair-frequency replay are reused from the binary
implementation. All languages finish candidate selection before counting.

The linear objective minimizes total frequency-unit slack with a sparse
SciPy/HiGHS LP, explicitly restricted to one thread. Coordinate minima and
maxima over the optimal face expose ambiguity; the point estimate averages
the feasible extremizing mixtures. Averaging coordinate range midpoints
would not in general yield a feasible vector. Numerical tolerances are saved
with each prediction. The squared objective normalizes each comparison by
`f_i(in)+f_j(out)` and minimizes the mean squared positive residual over the
simplex, using SLSQP with an analytic gradient. No Gurobi or additional
dependency installation was needed. Binary objective agreement is tested.

The existing training script now accepts `--weights` for an explicit
multilingual byte mixture. The new `estimate-multilingual` subcommand receives
only a vocabulary list, script assignments, and reference text. Predictions
are saved before scoring reads private metadata. Missing candidate evidence
causes abstention. Optimal coordinate ranges are optimization diagnostics,
not confidence intervals.

### Exact-sample and independent-sample controls

Five 8k joint models use one million bytes and sampling seed 0. One mixture
is uniform; each of the other four assigns 55% to one language and 15% to
each other language. Three independent reference draws each use 500,000 bytes
per language, with seeds `20000 + 4*draw + language_index`. All draws use the
same cleaned pools and the existing shuffle/repeat/final-prefix sampler.
The fifteen evaluations reuse five joint models and three reference quartets,
so they are correlated and do not represent fifteen independent data sets.

For the uniform joint model, independent tokenizers trained on the exact
marginal inputs reproduce **all 7,876 joint merge pairs**: English 2,684,
Russian 1,830, Greek 1,741, Hebrew 1,621. This includes incomplete UTF-8 merge
products, assigned through the unique byte markers. The vocabulary-only
estimator on exact samples satisfies all **12,288** boundary comparisons
with zero slack and recovers the known near-25% weights to floating-point
precision. This is a mechanism control; the exact input sizes reveal the
mixture and are deliberately unavailable in the independent-sample attack.

### Independent-sample results

All **15/15 strict systems conflict**, and all trials produce estimates.
Fourteen trials have 12,288 comparisons. The Hebrew-heavy model with reference
draw 0 has only 16 included Hebrew candidates in the selected neighborhood,
rather than 32, and therefore has 10,752 comparisons. It still has both
constraint directions for every language. At the true mixture, between
9,216 and 12,288 comparisons are violated across the trials.

The following errors average over the four language weights and three reference
draws for each fixed joint model. A skewed mixture has weights 0.55 for the
named language and 0.15 for each of the others.

| Joint mixture | Linear slack MAE | Squared normalized hinge MAE |
| --- | ---: | ---: |
| Uniform | 0.031618 | 0.010528 |
| English-heavy | 0.007744 | 0.026862 |
| Russian-heavy | 0.027847 | 0.012022 |
| Greek-heavy | 0.013424 | 0.024040 |
| Hebrew-heavy | 0.008010 | 0.029617 |
| **All fifteen trials** | **0.017729** | **0.020614** |

Linear slack has RMSE **0.024800** and mean total-variation error **0.035457**;
squared normalized hinge has RMSE **0.026093** and mean total-variation error
**0.041228**. Total variation is half the sum of absolute errors across the
four weights. Always guessing a uniform mixture has MAE **0.120000** over
these same cases. All headline MAEs are per language weight, not the sum of
four errors, and actual byte fractions are used for scoring.

Linear slack performs better in aggregate in this four-language pilot, but
the better objective depends on the mixture. For example, on uniform data the
mean linear fit assigns Hebrew 0.313236 rather than 0.25, whereas the squared
fit assigns 0.270998. Conversely, for the English-heavy data the linear fit
assigns English 0.535596 rather than 0.55, while the squared fit assigns
0.496275. These small repeated pools do not establish which loss is preferable
at larger scale, or how accuracy changes with language count alone.

### Runtime and validation

Tail frequencies have many ties. The first trial's 12,288 comparisons contain
only 36 distinct frequency inequalities. We now group identical coefficient
rows and preserve their multiplicity as objective weights, for both losses.
This is mathematically equivalent to the uncompressed per-comparison objective;
it does not introduce the paper's shared-slack model. On that case, the solver
took about 91 seconds before compression and 0.2 seconds afterward. Original
models and completed predictions were reused when resuming, with original
source snapshots and separate manifests recording both code versions.

All fifteen fits were rechecked with the compressed solver from the saved
candidate frequencies. The largest weight change was **1.24e-10**; distinct
inequality counts ranged from 30 to 145. Source hashes, exact merge prefixes,
reference word multisets, actual joint vocabulary sizes, objective values,
simplex constraints, and candidate/comparison counts were verified. All 27
tests passed with the counting fork; stock tokenizers passed 26 with the native
count-export test skipped. The multilingual CLI also reproduced the exact
control to floating-point precision.

The [summary](experiments/opus100_four_languages/disjoint_v8000/summary.json),
[input manifest](experiments/opus100_four_languages/disjoint_v8000/manifest.json),
[resume manifest](experiments/opus100_four_languages/disjoint_v8000/resume_manifest.json),
[solver recheck](experiments/opus100_four_languages/disjoint_v8000/solver_recheck.json),
and [validation](experiments/opus100_four_languages/disjoint_v8000/validation.json)
retain the measurements and provenance. The existing runner's
`--multilingual-corpus` mode and README commands reproduce the setup from the
prepared raw shards.

## Larger corpora with disjoint record pools

The earlier experiments used only 2,000 OPUS validation records per language.
We now use the full one-million-record training files for `en-ru`, `el-en`,
and `en-he`, at the same pinned dataset revision. Their compressed Parquet
files total 268,460,043 bytes; all published SHA-256 hashes were checked.
English and Russian come from `en-ru`, Greek from `el-en`, and Hebrew from
`en-he`. Only the training Parquet files are read for the new preparation.

The existing preparation runner streams batches using PyArrow 17.0.0 from
the reused environment. It applies the same script-pure filtering, deduplicates
whole cleaned records per language, preserves word order and multiplicities
within records, and assigns each record by a deterministic BLAKE2b hash to
one joint-training pool or one of three reference pools. Reference draws
therefore use different records from training and from one another.

| Language | Unique clean records | Total clean bytes across all four pools | Joint pool bytes |
| --- | ---: | ---: | ---: |
| English | 811,520 | 60,246,522 | 15,044,513 |
| Russian | 782,896 | 109,331,631 | 27,275,550 |
| Greek | 796,058 | 69,683,389 | 17,350,106 |
| Hebrew | 797,721 | 43,370,480 | 10,836,368 |

Every reference pool contains approximately as much text as its corresponding
joint pool. The direct record-ID audit found **zero within-pool duplicate
clean records and zero overlap between the four pools**, for every language.
Common words can occur in many records; word multiplicities are retained.
Both identity lists and source/shard hashes are saved for inspection.

The larger evaluation retains the five mixtures, 8k total vocabulary, epsilon
1,024, and tail 32. Each joint tokenizer now receives **10 MB total**: roughly
2.5 MB per language for the uniform case, or 5.5 MB for the dominant language
and 1.5 MB for each other language. Each reference draw receives **5 MB per
language**, with three record-disjoint draws. UTF-8 prefix rounding is recorded
in actual byte counts. The sampler's new `--no_repeat` guard rejects insufficient
source pools and repeated saved input files; no artificial repetition is used.

Training uses up to four single-thread subprocesses within the checked
eight-CPU Slurm allocation. Inference runs the reference draws in separate
processes. The already-trained reference tokenizers supply exact BPE prefixes
for smaller requested monolingual vocabularies, avoiding repeated training;
this optimization is tested against fresh training at multiple vocabulary
sizes under both tokenizer builds. The exact-marginal control and predictions
before scoring are retained. Preparation, training, estimation, and validation
reuse the existing scripts.

### Larger-data results

All fifteen evaluations completed with 8k joint vocabularies and 12,288
selected comparisons per trial. The exact-sample control again reproduced all
7,876 joint merge pairs from independent prefixes. It had zero violations at
the true near-uniform mixture and recovered the weights to floating-point
precision. With separate reference samples, all fifteen strict systems
conflicted; **all selected comparisons were violated at the true weights**.
This concerns the selected tail comparisons, rather than all tokenizer merges.

| Joint mixture | Linear slack MAE | Squared normalized hinge MAE |
| --- | ---: | ---: |
| Uniform | 0.025077 | 0.003645 |
| English-heavy | 0.030786 | 0.006761 |
| Russian-heavy | 0.032248 | 0.008654 |
| Greek-heavy | 0.032378 | 0.008493 |
| Hebrew-heavy | 0.036428 | 0.006063 |
| **All fifteen trials** | **0.031384** | **0.006723** |

MAE averages over four language weights and three reference draws per mixture.
Linear slack has RMSE **0.036028** and mean total-variation error **0.062767**.
Squared normalized hinge has RMSE **0.008253** and mean total-variation error
**0.013446**. The squared loss is more accurate for every mixture in this run.

| Objective | Small repeated-pool pilot MAE | Larger disjoint-pool MAE |
| --- | ---: | ---: |
| Linear frequency slack | 0.017729 | 0.031384 |
| Squared normalized hinge | 0.020614 | 0.006723 |

Thus the larger setup improves the squared estimator by about threefold,
while the current linear frequency-slack formulation becomes less accurate.
For example, on the Hebrew-heavy mixture the linear fit's mean Hebrew weight
is 0.622856 versus the true 0.55; the squared fit's mean is 0.537874. The two
objectives differ in both penalty and inequality normalization. Larger data
alone does not resolve the selected-tail inconsistencies or establish which
part of that objective choice causes the difference.

All 12 reference byte streams matched their recorded native-training inputs;
all source files were used once per sample, and all truncated prefixes matched
their expected record pools. Actual reference sizes range from 5,000,000 to
5,000,001 bytes. Joint byte counts match their mixture metadata and differ
from requested budgets only by UTF-8 boundary rounding. Every used cached
monolingual merge list was checked against the full reference model prefix.
Both objective values were independently recomputed from the saved candidate
frequencies, all fitted vectors satisfy the simplex, and the standalone serial
CLI reproduced a parallel-process prediction. All 30 tests passed with the
counting fork; stock tokenizers passed 29 and skipped the native-count test.

The [prepared-data manifest](experiments/opus100_four_languages/training_pools/manifest.json),
[record-overlap audit](experiments/opus100_four_languages/training_pools/partition_validation.json),
[evaluation summary](experiments/opus100_four_languages/large_disjoint_v8000/summary.json),
and [validation](experiments/opus100_four_languages/large_disjoint_v8000/validation.json)
retain the data amounts, identities, byte accounting, predictions, and errors.
The README records preparation and evaluation commands.

This comparison changes the source split, record deduplication, cross-pool
overlap, and byte budgets together. It tests the larger-data setup; it does
not isolate sample size as the sole cause of a performance change.

## Repeated vocabulary and alpha sweep

This sweep uses joint vocabulary limits **2,000, 4,000, 8,000, and
16,000**, with English byte fractions **0.10, 0.25, 0.50, 0.75, and 0.90**.
Each of Russian, Greek, and Hebrew receives `(1-alpha)/3`. This restriction
generates the training mixtures; inference still fits four free nonnegative
weights summing to one. The two repetitions pair joint sampling seed 0 with
reference pool 0, and joint sampling seed 1 with reference pool 1. Thus there
are **40 joint-vocabulary evaluations**, each scored with both loss functions.

Training budgets remain 10 MB total per joint model and 5 MB per reference
language. The prepared text, script filtering, record deduplication, and
no-repetition rule are unchanged. Reference records differ across repeats;
joint samples may overlap because both draws use the same training pool.
Samples at different alpha values within a repetition also share the seeded
file order. The experiment is paired across configurations, rather than forty
independent data sets. Two seeds give descriptive variability, not confidence
intervals.

For each seed/alpha sample we train native BPE at 16k and export its exact
2k/4k/8k prefixes. This fixes training bytes across vocabulary sizes and avoids
repeating equivalent BPE training. The same tested prefix helper is used for
reference models. Larger reference models are trained once per repeat and
language and checked against their existing native 8k prefixes. Exact-sample
projection and frequency-bound controls are retained for each vocabulary size
and repetition. Epsilon 1,024 and tail 32 remain fixed, so their relative size
changes with the vocabulary budget.

Headline alpha errors in this sweep refer specifically to **English's weight**.
Full four-language MAE and total-variation errors are also retained, keeping
the distinction from earlier tables, whose headline MAE averaged all four
weights. Per-case predictions, a CSV, aggregate tables, and a plot of mean
alpha error with the range over seeds are saved under
`experiments/opus100_four_languages/vocab_alpha_sweep/`.

### Sweep results

All **40/40 trials** completed and produced estimates. The following MAE is
for **English alpha**, averaging five alpha settings and two seeds per row.

| Joint vocabulary | Linear frequency slack alpha MAE | Squared normalized hinge alpha MAE |
| --- | ---: | ---: |
| 2k | 0.012505 | 0.015451 |
| 4k | 0.016564 | **0.008817** |
| 8k | 0.036702 | 0.009362 |
| 16k | 0.045013 | 0.018855 |

The full four-language mixture MAEs, retaining the metric used in earlier
sections, are respectively 0.006812/0.008474 at 2k, 0.008876/0.005654 at 4k,
0.019586/0.005060 at 8k, and 0.025283/0.010178 at 16k (linear/squared).
Thus 4k gives the lowest English-alpha MAE for squared loss, while 8k gives
the lowest full-mixture MAE for that loss. Their English-alpha difference is
small relative to the observed seed variation; two repeats do not establish
a reliable preference between them. Linear slack does best at 2k on both
metrics in this grid. Increasing vocabulary size does not consistently improve
inference under the fixed epsilon/tail settings.

For squared loss, English-alpha errors by training mixture are:

| Vocabulary | alpha=0.10 | alpha=0.25 | alpha=0.50 | alpha=0.75 | alpha=0.90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2k | 0.011303 | 0.017078 | 0.021977 | 0.019181 | 0.007717 |
| 4k | 0.013446 | 0.012493 | 0.001365 | 0.009345 | 0.007434 |
| 8k | 0.008174 | 0.001594 | 0.013225 | 0.013574 | 0.010241 |
| 16k | 0.010129 | 0.003833 | 0.025922 | 0.035626 | 0.018766 |

Each cell averages the two seed errors. The average absolute change in squared
English-alpha estimates between seeds is 0.007821 at 2k, 0.004996 at 4k,
0.004151 at 8k, and 0.000967 at 16k. The relatively small variation at 16k
therefore coexists with larger errors: repeatability does not imply accuracy.
The linear 16k fit at alpha=0.90 assigns almost all mass to English in both
repeats, giving an alpha error near 0.10. Per-case vectors and both objectives
remain available rather than reporting only the better loss.

All forty strict systems conflicted. There were 12,192–12,288 comparisons per
trial, depending on the available tail candidates. In contrast, all **eight
uniform exact-sample controls** had valid projected prefixes and zero violations
at the true mixture, whose weights lay inside the strict feasible ranges.

### Sweep validation and artifacts

All forty tokenizer caps, merge prefixes, vocabulary-only exports, and sample
metadata were verified. The training file multiset is identical across sizes
for every seed/alpha pair. The two joint seeds produce different empirical
samples at every alpha. Native fresh 2k and 4k fits on one complete 10 MB sample
matched the exported prefixes exactly; the existing native 8k model on that
same sample also matched. All eight auxiliary reference models preserved their
previous native 8k prefixes. The 8k uniform seed-0 inference reproduced the
previous candidates, frequencies, and both fitted vectors exactly.

All objective values and English/full-mixture errors were independently
recomputed from saved candidate frequencies, and every estimated vector lies
on the simplex. All 32 tests passed with the counting fork; stock tokenizers
passed 31 with the native-count-export test skipped. A small end-to-end smoke
test also exercised a nonzero joint seed, shared references, and two vocabulary
sizes before starting the sweep.

The [summary](experiments/opus100_four_languages/vocab_alpha_sweep/summary.json),
[CSV](experiments/opus100_four_languages/vocab_alpha_sweep/results.csv),
[plot](experiments/opus100_four_languages/vocab_alpha_sweep/alpha_error.png),
[SVG](experiments/opus100_four_languages/vocab_alpha_sweep/alpha_error.svg),
and [validation](experiments/opus100_four_languages/vocab_alpha_sweep/validation.json)
contain the results and checks. Plot error bars show the min/max absolute
error over two seeds, not confidence intervals.

## Remaining work

The disjoint oracle supports the interleaving and boundary-frequency intuition.
The unfiltered OPUS corpus breaks its independence assumption, and finite
reference samples introduce disagreements even in the cleaned control. Next,
vary independent text amounts and reference sample sizes, and separate the
effects of loss normalization, slack sharing, cross-script text, shared
mergeable symbols, and ties. Keep mechanism controls, held-out estimates, and
abstentions separate when reporting performance.
