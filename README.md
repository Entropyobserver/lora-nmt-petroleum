# LoRA and PEFT for English-Norwegian Petroleum Translation

This repository contains experiments for adapting
`facebook/nllb-200-distilled-600M` to English-to-Norwegian petroleum-domain
translation using LoRA, plus a controlled comparison against full
fine-tuning.

The project uses Norwegian Petroleum Directorate (NPD) parallel data and
focuses on low-resource domain adaptation, data scaling, LoRA hyperparameter
sensitivity, and LoRA-vs-full-fine-tuning trade-offs.

The six original LoRA experiments and the separate [PEFT comparison](#peft-comparison)
share the data loader, trainers, evaluation metrics and cost reporting.
Result folder layout, historical records, and current-script summaries are
documented in [`outputs/README.md`](outputs/README.md).

## Repository Layout

```text
mt_oil_no/
|-- config.yaml                         # shared model, data, and training config
|-- Environment.yml                     # conda environment specification
|-- data/
|   |-- final_splits_npd/               # JSON/TSV train/val/test splits
|   |-- final_splits_npd_bokmal/        # JSONL Bokmal-filtered splits
|   |-- equinor/                        # local PEFT external evaluation
|   |-- term/                           # local terminology resources
|   |-- processed/                      # processing notebooks and reports
|   `-- source/                         # source NPD TMX and converted data
|-- experiments/lora/
|   |-- a_data_scaling.py               # Exp A: data scaling and summary
|   |-- b_gridsearch.py                 # Exp B: LoRA grid search and summary
|   |-- c_optuna_stage1.py              # Exp C1: Optuna coarse search
|   |-- c_optuna_stage2.py              # Exp C2: validate top configs
|   |-- d_final_eval.py                 # Exp D: final LoRA evaluation
|   |-- e_lora_vs_ft.py                 # Exp E: LoRA vs full fine-tuning
|   `-- *.sh                            # UPPMAX/Pelle Slurm launch scripts
|-- experiments/peft/                   # PEFT training, evaluation and summaries
|-- scripts/
|   |-- experiment.py                   # Run directories, logs and job options
|   |-- runtime_cost.py                 # Time, memory and parameter counts
|   |-- data/                           # dataset and DataManager utilities
|   |-- evaluation/                     # BLEU, chrF, chrF++, optional COMET
|   `-- model/                          # Shared training loop and method setup
|-- analysis/                           # lora/ and peft/ reports
|-- tests/                              # CPU regression checks
`-- outputs/                            # generated locally; selected summaries tracked
```

## Data

The processed NPD splits are included in this repository.

Main configured splits:

```text
data/final_splits_npd/train.json
data/final_splits_npd/val.json
data/final_splits_npd/test.json
```

Additional Bokmal-filtered JSONL splits are available at:

```text
data/final_splits_npd_bokmal/train.jsonl
data/final_splits_npd_bokmal/val.jsonl
data/final_splits_npd_bokmal/test.jsonl
```

For PEFT only, place both private files inside the project on each machine:

```text
data/equinor/equinor_full/test.jsonl
data/term/npd_glossary_cleaned.json
```

PEFT reads only from the project's `data/` directory, including on Pelle.
These two directories are Git-ignored and not included in the release archive.
The six LoRA experiments need only the configured NPD splits.

`TranslationDataset` supports both `.json` and `.jsonl` via
`TranslationDataset.from_file()`.

The source corpus is derived from the NPD/ELRC petroleum translation data.
Please check the original data provider terms before redistributing or using
the data outside research/course contexts.

## Setup

LoRA and PEFT share `mt26`. For a new local installation only:

```bash
conda env create -f Environment.yml
conda activate mt26
```

On Pelle, the launchers activate the existing `conda_envs/mt26` by path.
See the [offline checks](ci/README.md#check-on-pelle) before training.

## Configuration

Shared settings live in `config.yaml`.

Important defaults:

```yaml
model:
  pretrained: facebook/nllb-200-distilled-600M
  src_lang: eng_Latn
  tgt_lang: nob_Latn
  max_length: 128

training:
  epochs: 3
  batch_size: 4
  grad_accumulation: 4
  lr: 5.0e-4
  warmup_ratio: 0.1

generation:
  max_length: 128
  num_beams: 5
```

## Translation scores

LoRA and PEFT score each translation once per metric, using the same references.
`chrf` uses character n-grams only (word order 0); `chrf_pp` adds word unigrams
and bigrams (word order 2). Both use a 0 to 100 scale. Older results without
`chrf_pp` remain readable; a missing score is not zero.

Only BLEU controls early stopping, pruning and winner selection. The Optuna
shortlist still uses BLEU and the original chrF, not chrF++.

## LoRA Experiments

Run from the repository root. Set `paths.output_dir` to a fresh directory
under `outputs/lora/runs/` for each study. Reuse it across stages of the same
study only. Each training run requires a new output directory.
The run stores a config snapshot. Experiments A and B train all jobs in
sequence by default, then summarize `raw_runs/` into `summaries/`.
Use `--job_id N` for one job (starting at 0) or `--summarize` for summaries only.
Use `--summarize --input-dir <archived-job-folder>` for read-only access to
older jobs. Derived tables go to `archive_review/` in the new run.
Experiment plots default to `<run>/figures/<experiment>/`, separate from training.

Training errors stop the current script. Earlier outputs stay in place.
To start over, choose a fresh `paths.output_dir`. Optuna pruning is a normal
trial outcome and does not stop the search.

On Pelle, work from `private/yaxj1/mt_oil_no/`. Slurm opens logs in
`../mt_oil_no_runs/slurm_logs/` before the scripts start. See the
[deployment guide](ci/README.md) for the one-time Git migration and checks.
After migration, use `git pull` only between batches, with green CI and no
pending or running jobs using this checkout.

### A. Data Scaling

Single-process run:

```bash
python experiments/lora/a_data_scaling.py
```

UPPMAX Slurm array:

```bash
sbatch experiments/lora/a_data_scaling.sh
```

After the Slurm array has completed, collect the per-job metrics into summary
files:

```bash
python experiments/lora/a_data_scaling.py --summarize
```

Validation and test scoring both use the original target strings. The default
training budget is three epochs without early stopping, except for the
one-epoch Stage 1 search with ASHA pruning.
Scaling uses validation metrics only. The first size reaching 95% of peak
mean validation BLEU is descriptive. The later 8,000-pair budget is fixed
in the configuration. Current settings:

```text
train_sizes = [100, 500, 1000, 2000, 4000, 6000, 8000, 10000, full]
seeds = [42, 123, 456]
```

### B. LoRA Grid Search

Single-process run:

```bash
python experiments/lora/b_gridsearch.py
```

UPPMAX Slurm array:

```bash
sbatch experiments/lora/b_gridsearch.sh
```

After the Slurm array has completed, collect the per-configuration metrics:

```bash
python experiments/lora/b_gridsearch.py --summarize
```

The grid searches LoRA rank, alpha, and dropout using the training size
specified in `config.yaml`.

### C. Optuna Hyperparameter Search

```bash
python experiments/lora/c_optuna_stage1.py
python experiments/lora/c_optuna_stage2.py
```

Or on UPPMAX:

```bash
sbatch experiments/lora/c_optuna.sh all
```

Omitting the argument also runs both stages. Use `stage1` for search only.
Once Stage 1 has finished, `sbatch experiments/lora/c_optuna.sh stage2`
starts validation or resumes it after an interruption. The Python equivalent
is `python experiments/lora/c_optuna_stage2.py --resume`.
Wait for the previous job to stop and keep the same data and configuration.
Verified seeds are reused. An interrupted seed with no metrics starts from
scratch in a separate retry directory, not from a checkpoint. Conflicting
records or existing Stage 2 report files stop the run to avoid overwriting them.

Stage 1 uses seeded TPE and ASHA on validation BLEU. It averages duplicate
completed trials and ranks unique settings by Pareto layer (BLEU and chrF).
Up to five advance, including later layers if the front is smaller.
Stage 2 uses every configured seed and selects by unrounded mean validation
BLEU only after all candidates finish. Its output relative to the run is:

```text
exp4_optuna_stage2/best_config.json
```

### D. Final LoRA Evaluation

```bash
python experiments/lora/d_final_eval.py
```

Or:

```bash
sbatch experiments/lora/d_final_eval.sh
```

Requires the Stage 2 winner or explicit `--r --alpha --dropout` together.
Reports BLEU (0 to 1), chrF, chrF++ (both 0 to 100) and optional COMET.
Missing COMET is recorded as null. The log shows the number of available
seeds for each metric; a single score has no sample standard deviation.

### E. LoRA vs Full Fine-Tuning

Run LoRA and full fine-tuning as separate jobs:

```bash
python experiments/lora/e_lora_vs_ft.py --method lora
python experiments/lora/e_lora_vs_ft.py --method ft
```

Or on UPPMAX:

```bash
sbatch experiments/lora/e_lora.sh
sbatch experiments/lora/e_ft.sh
```

After both jobs finish, run `python experiments/lora/e_lora_vs_ft.py --summarize`
to combine their reports. Each method writes independently. Summarization
reads the saved metrics only. Both methods must have a successful full-size
run and every expected size and seed. Missing or duplicate pairs stop the report.

The comparison controls the backbone, data subsets, seeds, epochs, batch
settings, validation/test generation, and test set. It uses method-appropriate
learning rates:

```text
LoRA:    5e-4, fp16
Full FT: 5e-5, fp32
```

Full FT checkpoints keep the weights needed to restore the best validation
model, without optimizer or scheduler state. This reduces disk writes, so
checkpoint time can differ from earlier runs.

For D and E, wait until the interrupted job stops, then add `--resume` to
the same Python or Slurm command (for example, `sbatch experiments/lora/e_ft.sh --resume`).
Keep the same code, data and settings. Verified jobs are reused. An interrupted
seed restarts from scratch in a new `_retry_1` directory. Conflicting records
or existing report files stop the run. Retry costs remain in the measured
totals, but only the completed attempt counts in the comparison.

## Computational Cost

New runs write `training/cost.json` per job. Timing starts immediately before
training and includes validation, checkpoints and optional final export.
`train_validation_seconds` stops before the separate export. Use this field
to compare LoRA and FT. Model loading and data preparation are excluded.
In Experiment 6, compare `train_validation_seconds_mean` in `summary.csv`.
The original `time_mean` still includes setup and any final export. Older
records without pre-export timing are never substituted for this measurement.
Pruned trials write `training/pruned_cost.json` instead. Experiments 5 and 6
also write `evaluation/cost.json` for generation and scoring (including
prediction saving in experiment 5). Compare evaluation times with the same
COMET setting. Peak allocated CUDA memory is measured in MiB on the current
GPU, or null on CPU. Parameter counts are taken before training.

Run after the jobs finish. The default reads the configured run without
writing files. Specify a new output directory to export CSV tables:

```bash
python analysis/lora/06_quality_cost.py
python analysis/lora/06_quality_cost.py --run-dir outputs/lora/runs/run_01 --output-dir outputs/lora/runs/run_01/cost_tables
```

`quality_cost.csv` joins individual scores and measurements. `cost_summary.csv`
sums recorded phase durations (including pruning once) and takes maximum
memory per experiment, method and device. `lora_vs_ft.csv` groups completed
comparisons by training size. Check the listed seeds match before comparing.
These are observed costs, not total elapsed job time or billed GPU hours.
No missing jobs or historical measurements are reconstructed. Older
`training_time_seconds` fields use a broader timing boundary.

### Quality and cost figures

Use a new figure directory. Choose one source per invocation:

```bash
python analysis/lora/07_cost_plots.py --archive-root outputs/lora --output-dir outputs/lora/cost_review
python analysis/lora/07_cost_plots.py --quality-cost outputs/lora/runs/run_01/cost_tables/quality_cost.csv --output-dir outputs/lora/runs/run_01/cost_figures
```

Experiment 1 plots validation BLEU against mean time, with sample SD for
BLEU. Archived times cover job start through Done, including testing.
Experiment 6 compares matched LoRA and FT seeds. Historical plots use
recorded training time and omit unavailable cost metrics. New measurements
use training plus validation before export and show maximum GPU memory
and mean trainable parameters when available. Do not mix timing scopes.

## PEFT Comparison

| Step | File in `experiments/peft/` | Purpose |
|---|---|---|
| A | `a_train_peft.py` | Train and evaluate one PEFT configuration and seed. |
| B | `b_train_baselines.py` | Evaluate each frozen backbone once, or fully fine-tune NLLB. |
| C | `c_robustness.py` | Repeat the LoRA grid on M2M100 (default) or OPUS-MT. |
| D | `d_eval_comet.py` | Score saved translations for one or all backbones. |
| E | `e_summary.py` | Report validation winners, zero-shot gains and grid effects by backbone. |
| F | `f_bootstrap.py` | Estimate paired intervals for methods, LoRA effects and differences between backbones. |

`peft_config.py` reads the settings and builds the job list. Steps A-D have
matching `.sh` launchers. Steps D-F do not train translation models.

Both studies read the same NPD splits, backbone and decoding settings from
`config.yaml`. The top-level `training` and `lora` settings apply to Experiments
1-6. Edit `peft.training` for the comparison schedule and `peft.methods` for
the five grids. The baselines use `peft.baselines`. Step C overrides only the
backbone and language codes with `peft.m2m` or `peft.opus`.

Each method uses a 2 x 2 grid and seeds 42, 123 and 456. Each seed
selects the same 8,000 NPD pairs across methods. The PEFT protocol retains
100 warmup steps, validation every 200 steps and patience 3. New jobs use
full references like LoRA. Set `peft.validation_reference: decoded` to score
validation against decoded training labels as in the original PEFT study.
The LoRA paper experiments keep their separate epoch-based schedule.

| Method | Capacity | Second factor |
|---|---|---|
| LoRA | Rank 8 or 32 | Alpha 16 or 64 |
| Prefix-Tuning | 10 or 50 tokens | Learning rate 1e-4 or 5e-4 |
| IA3 | Attention only or attention + FFN | Learning rate 1e-4 or 5e-4 |
| BitFit | Attention projection biases or all biases | Learning rate 1e-4 or 5e-4 |
| Adapter | Reduction 32 or 8 | Learning rate 5e-5 or 1e-4 |

M2M100 and OPUS-MT each repeat only the LoRA grid (4 settings x 3 seeds).
Compare trends across backbones, not architecture alone: the pretrained
weights, tokenizers and model sizes also differ.
Equinor is an external PEFT test only. It never supplies training examples,
validation data or the ranking metric. The external test and glossary are
local inputs and are not in the CI package.
BitFit uses FP32 weights with AMP. The attention variant trains self- and
cross-attention projection biases only. The all-bias variant also updates
FFN and layer normalization biases. Neither updates weight matrices.

The `nllb_post_ffn_v1` adapter uses PyTorch, not AdapterHub.
It adds a residual down-projection, ReLU and zero-initialized up-projection
after each encoder and decoder block. Keep it separate from AdapterHub seq_bn.
Both BitFit and this adapter export full checkpoints. For the latter, use
`NllbAdapterModel.from_pretrained(path)` from `scripts.model.adapter_trainer`
so the bottlenecks are restored before loading their weights.

For Prefix-Tuning, use the pair in `Environment.yml` (PEFT 0.19.1 and Transformers 4.57.6).
Older PEFT builds can read a missing `DynamicCache.key_cache` during training.
The local GPU smoke check used Python 3.12, PyTorch 2.7.0+cu126, Accelerate
1.14.0 and this Transformers/PEFT pair. It does not validate the full Pelle
environment. Use a single complete NLLB snapshot for weights and tokenizer.
Check the three paths offline with tiny random models before a full job:

```bash
python -B -m unittest discover -s tests -p test_experiments.py -k prefix -k bitfit -k nllb_adapter
```

### Review existing results without training

```bash
python experiments/peft/e_summary.py --archive
python experiments/peft/e_summary.py --archive --m2m
python analysis/peft/01_peft_results_analysis.py --archive
```

The archive is read-only. Archived reports default to `legacy` in
`<peft.output_dir>/archive_review/`. New jobs use `peft.scoring` (default
`v2`) under `<peft.output_dir>/summaries/`. The v2 tables always go in a
separate `v2/` subdirectory. COMET-only reports are independent of this choice.
Use `--statistics legacy` for the original signed gap, sentence-level chrF and
resampling sequence. Its additional `sentence_chrf_pp` is the mean of SacreBLEU
sentence scores on those same draws, not corpus chrF++. This is the archive
default. New runs default to
`--statistics paired`, which writes under a separate `paired/` subdirectory.
Use the same statistics and scoring options in Step E, Step F and the paper table.

To rescore translations without retraining, use the same version throughout:

```bash
python experiments/peft/e_summary.py --archive --scoring v2
python analysis/peft/01_peft_results_analysis.py --archive --scoring v2
python experiments/peft/f_bootstrap.py --archive --scoring v2 --test npd
```

- `legacy`: glossary substrings and exact number strings. A single predicted
  number can cover multiple occurrences in the source.
- `v2`: Unicode word boundaries and explicit English/Norwegian variants in
  `scripts/evaluation/terminology_metrics.py`. Unlisted compounds can be missed.
  Numbers are matched once per occurrence within a sentence. Decimal commas,
  English thousands commas and grouped spaces are normalized. Ambiguous forms
  follow the source and target conventions. This is recall, not a check of
  units, extra numbers, or the facts each number describes.

Rescoring changes only terminology and numeric scores. It cannot change
historical validation references, checkpoints, BLEU, chrF or COMET.
When requested, missing COMET scores are null with a recorded failure status.

Step E selects each method by mean **validation BLEU** across seeds before
rounding. Exact ties go to the first configuration ID in alphabetical order.
Bootstrap checks and reuses those selections from `best_configs.csv`.
Legacy M2M100 reports without that file recover the same validation winner
from unrounded scores in memory. No extra archive table is written.
Regenerate Step E before bootstrapping older reports ranked by NPD test BLEU.
Both test sets are still scored. The paper table pools all configurations and seeds.

### Run a new PEFT study

Choose a fresh `peft.output_dir` under `outputs/peft/runs/`.
New jobs set the seed before model initialization, unlike archived PEFT jobs.
Keep the two protocols separate. The existing `result.json` or `failed.json`
includes run settings, Git state when available, package versions and input hashes.
Steps A-C skip an existing job only after checking its identity, scores and
both prediction files against their evaluation counts. Failed, interrupted
or inconsistent jobs stop for inspection. No checkpoint is replaced.

```bash
python experiments/peft/a_train_peft.py --write-jobs
python experiments/peft/a_train_peft.py --method lora --config-id r8_alpha64 --seed 42
python experiments/peft/a_train_peft.py --method bitfit --config-id bias_attention_lr1e-4 --seed 42
python experiments/peft/b_train_baselines.py --baseline zero_shot
python experiments/peft/b_train_baselines.py --baseline full_ft
python experiments/peft/c_robustness.py --job-id 0
python experiments/peft/c_robustness.py --backbone opus --job-id 0
python experiments/peft/b_train_baselines.py --backbone m2m100 --baseline zero_shot
python experiments/peft/b_train_baselines.py --backbone opus --baseline zero_shot
```

Step C keeps job IDs 0-11. The shell launcher `c_robustness.sh` takes
`m2m100` (default) or `opus` as its first argument. For OPUS-MT, cache
[`Helsinki-NLP/opus-mt-en-gmq`](https://huggingface.co/Helsinki-NLP/opus-mt-en-gmq)
including both SentencePiece files. Marian uses `>>nob<<` on English model
inputs only, not a forced target BOS. References and saved sources stay unchanged.
M2M100 and OPUS-MT retain `exp02_m2m_lora_robustness/` and
`exp03_opus_lora_robustness/`, each with a separate `zero_shot/` baseline.
Step B accepts named arguments in Python and Bash. Only NLLB has full FT.
The complete study has 87 training jobs and 3 frozen evaluations.

The shared array launcher `experiments/peft/a_train_peft.sh` takes
`lora`, `prefix`, `ia3`, `bitfit` or `adapter` as its first argument. Its indices
0-11 are local to that method. Without `--method`, the original global IDs
0-35 stay unchanged, BitFit uses 36-47 and Adapter uses 48-59.
Steps A and D include all five NLLB methods by default. The former
`--include-adapter` flag is still accepted. Step C remains LoRA-only.
Use a fresh run directory, not an old optional Adapter job list.
Each worker writes its own result and predictions;
the summary builds a single CSV after all seeds of a method are present.
The original end-to-end training timer and the new phase-level cost records
have different scopes. Historical GPU memory is not inferred.

### Analyze all three backbones

After training, Steps D-F and the analysis script accept `--backbone nllb`
(default), `m2m100`, `opus` or `all`. Step E still accepts `--m2m`.
Use a fresh run directory. The combined analysis requires matching input
fingerprints and validation protocols. Historical archives lack fingerprints;
review them separately, not as matched runs.

```bash
python experiments/peft/d_eval_comet.py --backbone all --all-seeds --strict
python experiments/peft/e_summary.py --backbone all --strict
python experiments/peft/f_bootstrap.py --backbone all --test both --strict --comet
python experiments/peft/f_bootstrap.py --backbone all --unit document --strict --comet
python analysis/peft/01_peft_results_analysis.py --backbone all --strict
```

COMET is optional. Skip Step D and omit `--comet` in Step F to analyze
corpus chrF, chrF++, terminology precision/recall/F1 and number preservation.
BLEU remains the validation selection metric and is reported in Step E.
Step D defaults to the first seed; it saves per-sentence COMET scores and
prediction fingerprints in JSON. Run Step E after Step D. An incomplete
COMET group reports the available count, not a three-seed estimate.
Step F with `--comet` requires all sentence scores, not just system means.

Step D requires all configurations and applicable baselines for each selected
backbone and seed by default. Use `--seed` and `--backbone` to add missing
combinations. To inspect unfinished studies, use `d_eval_comet.py --preview`.
Previews go under `preview/jobs_<count>/` and are never read by Steps E or F.
Once the jobs finish, run Step D without `--preview` for the full scores.

Step E, Step F and the paper tables never overwrite existing reports.
If you add methods or COMET scores after Step E, choose a fresh positive
`--report-version` for all three commands. This creates a separate
`report_<number>/` under the selected scoring and statistics directory.
The training jobs and formal Step D scores are shared, not copied.

```bash
python experiments/peft/e_summary.py --backbone all --strict --report-version 2
python experiments/peft/f_bootstrap.py --backbone all --strict --comet --report-version 2
python analysis/peft/01_peft_results_analysis.py --backbone all --strict --report-version 2
```

Step F and the paper script read the same per-model Step E summaries.
Their `--backbone all` outputs go under `joint/` so single-model analyses
can run first or later. Non-default Bootstrap settings (other than 1,000
draws and seed 2026) add `bootstrap_<draws>_seed_<seed>/`.

Under the selected report directory:

- `best_configs.csv` shows validation winners with test gains against the
  corresponding frozen model. `paper_table_summary.csv` pools four settings
  and three seeds per method; its standard deviation is not seed stability.
- `cross_backbone_winners.csv` compares the selected LoRA configurations.
  `cross_backbone_quality_cost.csv` keeps device, timing, memory and quality
  per matched configuration and seed. Do not pool costs across hardware.
- `cross_backbone_<test>_<unit>*.csv` compares the same LoRA grid on all
  three pairs of backbones. Each interval uses A minus B on the same draws.
  A model with only LoRA has grid contrasts but no within-model method pairs.

### Paired analysis

- Full FT runs all configured seeds by default. Use `--seed` for one job.
  Zero-shot runs once. Step E `--strict` requires all five methods, all
  baseline pairs, both test sets and measured costs. Each strict Step C report
  requires its LoRA grid and frozen baseline. Omit `--strict` for exploratory reports
  on complete individual methods. Step D checks the requested seed only.
- Compare `train_validation_seconds`, not `training_time_seconds`: the latter
  includes setup and any final export. Peak GPU allocation spans the whole
  measured phase, including export. Missing historical costs are not imputed.
  Report steps, parameter counts and device alongside time. Methods use
  different precision and checkpoint formats; these are not isolated GPU timings.
- Each 2 x 2 grid compares capacity with a second factor (LoRA alpha or
  learning rate). These are within-method contrasts, not equivalent treatments.
  LoRA scaling is `alpha_over_r`: changing rank also changes the scale.
  Interpret these as rank and alpha sensitivity, not isolated capacity.
  Effects are high minus low;
  `signed_gap` is second minus capacity, `dominance_gap` compares absolute
  effects, and `interaction` is (HH - HL) - (LH - LL), capacity first.
- Step F fixes validation winners. Each draw resamples seeds and a common
  set of sentence indices across all seeds and systems. It recomputes corpus
  chrF, chrF++ and pooled term/number metrics, then averages across sampled seeds.
  If an older Step E table lacks chrF++, Step F computes it from the saved
  translations without writing to that table.
  Intervals are descriptive 95% percentile intervals, not simultaneous bounds.
  The optional Equinor document analysis resamples whole `en_doc_id` groups,
  retaining repeated sentences and weighting the pooled metrics by their
  original counts. NPD has no document IDs. The default is sentence sampling.
  Equinor is test-only, but its English text is not fully disjoint: two unique
  sources overlap NPD training and one overlaps validation in the current files.
- Winner comparisons use two-sided exact sign flips of paired seed differences
  conditional on the test corpus, assuming exchangeable signs under the null.
  Holm correction covers all requested method pairs, metrics and test sets
  together (120 tests for five methods and both corpora, 140 with COMET).
  Including chrF++ can change adjusted p-values for the other metrics. With three seeds
  the minimum two-sided p-value is 0.25. Do not claim significance from the
  intervals alone. Single-test explorations go under `single_test/`.

## Reproducibility Notes

- Every LoRA and PEFT experiment launcher requests one NVIDIA L40S on Pelle.
  Run the [CPU and GPU smoke tests](ci/README.md#check-on-pelle) before training.
- The launchers source the shared Conda and cache settings in `ci/smoke.sh`.
  `MT_OIL_STORAGE` changes the environment and cache location, not the data paths.
  Sourcing the script never starts a test.
- Generated outputs, logs, checkpoints, model weights, and caches are excluded
  from Git.
- Validation and test generation force `nob_Latn` for NLLB or `no` for M2M100.

## Outputs

Each study has its own `run_01`. One batch includes all stages and seeds.
Use `run_02` for a new batch, not for the next seed.

```text
Study   Local default               Pelle storage under private/yaxj1/
LoRA    outputs/lora/runs/run_01/   mt_oil_no_runs/lora/run_01/
PEFT    outputs/peft/runs/run_01/   mt_oil_no_runs/peft/run_01/
```

On Pelle, the code in `mt_oil_no/` reads and writes batches directly under
the sibling `mt_oil_no_runs/`. No output links are needed. For the explicit
cost commands above, use `../mt_oil_no_runs/lora/run_01` in place of
`outputs/lora/runs/run_01`. Locally, set `MT_OIL_OUTPUT_ROOT` to an
absolute directory to use the same `<root>/<study>/<run_id>/` layout.
For explicit analysis paths such as `--run-dir` and `--output-dir`, use the
actual location. Historical archives stay in place. New batches are not
included in Git or the release package.

## Citation

If you use this repository or build on the experiments, please cite:

```bibtex
@inproceedings{yang-etal-2026-lora,
  title     = {LoRA Fine-Tuning of English--Norwegian NMT for the Oil \& Gas Industry},
  author    = {Yang, Xiaojing and Li, Zhihan and Sun, Gege and Li, Mengyue and Beloucif, Meriem},
  booktitle = {Proceedings of EAMT 2026},
  year      = {2026}
}
```

## License

Code in this repository is licensed under the Apache License 2.0. See
`LICENSE`.

The NLLB model is not redistributed here. See the model card for
`facebook/nllb-200-distilled-600M` for its license and use restrictions.

This project builds on Hugging Face Transformers, PEFT, Evaluate, Optuna, and
the NPD/ELRC petroleum translation data. AI-assisted tools were used for code
formatting and phrasing; experimental design, implementation decisions, and
analysis are the authors' own.
