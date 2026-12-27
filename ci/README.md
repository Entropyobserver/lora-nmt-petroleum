# Pelle delivery

Pelle CI checks pushes to `main` and `codex/pelle-ci`, and pull requests.
It does not log in to Pelle, submit Slurm jobs or publish experiment data.

1. The release check tests the committed archive, Python and Bash syntax,
   both studies' Slurm arrays, NPD splits, result collectors and protocol tests.
2. The CPU job runs the full test suite with tiny random models and synthetic
   inputs. It uses the training environment's package pins with CPU PyTorch.
   It does not download pretrained weights or test CUDA or real COMET scoring.

## Local checks

Run from the repository root with Git, Bash, Python 3.10.13+, PyYAML, NumPy
pandas and sacrebleu. The CI package versions match `Environment.yml`.
On Windows, put Git Bash's bin directory first on PATH for this check.

```powershell
$env:Path = "D:\Program Files\Git\bin;" + $env:Path
python ci/check.py          # Working tree, including uncommitted changes
python ci/pelle.py --check-worktree  # Package those changes in a temporary directory, offline
python -m unittest discover -s tests -v  # Full environment, mocked trainers
# Committed release only:
python ci/pelle.py --check
```

The package comes from the current commit. Uncommitted edits are excluded.
It includes experiment scripts, analysis code, the shared configuration,
the environment spec, CPU and GPU checks and the three configured NPD JSON splits.
The local Equinor corpus, glossary and archived jobs are excluded. The PEFT
protocol checks use the job registry and synthetic baseline data.

## Push the study branch

After committing the intended code only, check `git status` and run:

```powershell
python -B ci/pelle.py --check
git push entropy-petroleum HEAD:refs/heads/codex/pelle-ci
```

Check both jobs for this exact commit in GitHub Actions. A pull request
or a manual workflow run does not authorize a release.

## Switch an existing Pelle archive to Git

Run once in Xshell on the Pelle login node. Do not start jobs during the
switch. Start from the parent directory, not inside the old checkout.

```bash
cd /gorilla/proj/uppmax2026-1-123/uppmax2026-1-123/private/yaxj1
(
  set -e
  git clone --sparse --single-branch -b codex/pelle-ci https://github.com/Entropyobserver/lora-nmt-petroleum.git mt_oil_no.next
  git -C mt_oil_no.next sparse-checkout set analysis ci experiments scripts tests data/final_splits_npd
  conda_envs/mt26/bin/python -B mt_oil_no.next/ci/pelle.py --migrate
  git -C mt_oil_no status -sb
)
```

The migration checks the queue, GitHub push CI, result directories and old
archive contents. It keeps the old directory in `mt_oil_no_backup_*/mt_oil_no`.
If a check fails, inspect the message and the staging directory before retrying.
It does not submit jobs. The local `REVISION` marker contains `git`; the
experiment records the current commit from Git instead of a fixed archive ID.

For later updates, **between batches only**, check the queue and wait for
the branch's push checks to pass. Plain Git does not check Slurm or Actions.
Do not pull while jobs depend on this directory, including pending jobs.

```bash
cd /gorilla/proj/uppmax2026-1-123/uppmax2026-1-123/private/yaxj1/mt_oil_no
squeue --me
# Only when safe:
git pull
git rev-parse HEAD
```

The checkout tracks `origin/codex/pelle-ci` with fast-forward-only pulls.
The repository's historical `outputs/` stays outside the sparse checkout.

## Alternative: install an archive on an empty target

After the push check passes, run the following from the same commit using
Python 3.10+ and OpenSSH. The deployment uses the public GitHub API and the
existing Pelle account, project directory and Conda setup from the jobs.

```powershell
python ci/pelle.py --deploy  # Shared code and NPD splits only
```

Authenticate in the SSH terminal. The command verifies the exact commit
against the latest matching push run and installs it as `mt_oil_no/`.
It refuses to overwrite an existing checkout, including a symlink.
Before a later update, check `squeue -u "$USER"` and wait for all jobs
using this code (including pending jobs) to finish. Keep the existing
directory as a backup before installing another commit. Do not move
`mt_oil_no_runs/`.

### Code and results

Under the private storage root, the layout after training is:

```text
mt_oil_no/                         # code and REVISION (git or archive SHA)
mt_oil_no/data/final_splits_npd/    # shared NPD splits
mt_oil_no/data/equinor/             # private PEFT test set
mt_oil_no/data/term/                # private PEFT glossary
mt_oil_no_runs/lora/run_01/        # LoRA experiments 1-6
mt_oil_no_runs/peft/run_01/        # PEFT stages A-F
mt_oil_no_runs/slurm_logs/         # Slurm output by job ID
```

Deployment prepares the three result directories (lora, peft, slurm_logs)
without starting a batch or submitting a job. With `REVISION` present,
training and analysis resolve the configured batch under the sibling
`mt_oil_no_runs/` instead of local `outputs/`. A missing study directory
is an error. For manual SFTP delivery, copy the verified package and
`REVISION` to a new `mt_oil_no/` and create the same three directories.

Keep the same commit and batch name across seeds and stages. The first
training job or PEFT plan records the release commit in the batch's
`config.json`. To start a new batch, change only the relevant output path
in `config.yaml` (`paths.output_dir` for LoRA, `peft.output_dir` for PEFT)
to end in `run_02` before committing and checking the new release.

Both studies use the existing `conda_envs/mt26`. Deployment checks that
interpreter before extracting anything. It does not update any environment.

### Private PEFT inputs

After setting up a new checkout or archive, put these files directly in the
project before the PEFT smoke test:

```text
mt_oil_no/data/equinor/equinor_full/test.jsonl
mt_oil_no/data/term/npd_glossary_cleaned.json
```

Neither Git nor the archive delivers these files. PEFT does not search
other projects or follow links outside `mt_oil_no/data/`. The PEFT smoke
test checks the contents; a training job stops before creating its run
directory if either file is missing or empty. LoRA needs neither file.

## Check on Pelle

From the printed directory on Pelle, run these commands to submit a short
CPU job and check the queue. Review
`../mt_oil_no_runs/slurm_logs/check-<jobid>.log` before training.

```bash
sbatch ci/smoke.sh lora  # or: sbatch ci/smoke.sh peft
squeue -u "$USER"
```

The CPU job compares core dependencies with `Environment.yml`, reads NPD,
loads the tokenizer and config, and scores a sample with BLEU/chrF offline.
PEFT also checks the private files, Equinor document IDs, sacremoses, M2M100
and `Helsinki-NLP/opus-mt-en-gmq` (not `jkorsvik/opus-mt-eng-nor`).
Append `--comet` after the study name to load COMET and score one example
offline before LoRA final evaluation or PEFT Step D.

The launchers and checks use the same local checkpoints. Look under
`hf_cache/` and `hf_cache/hub/` for a complete main revision, or one
unambiguous complete alternative. Never mix revisions. The check verifies
nonempty weight files or all listed shards. It does not test CUDA.

### GPU training check

Run these separately from the CPU checks, from the project root. The Slurm
options override the CPU defaults of `ci/smoke.sh`. All experiment launchers
already request one L40S. GitHub Actions checks the launchers and test logic,
but only Pelle runs the real GPU checks.

```bash
sbatch -M pelle -p gpu --gres=gpu:l40s:1 -t 00:30:00 -J gpu-lora ci/smoke.sh --gpu lora
sbatch -M pelle -p gpu --gres=gpu:l40s:1 -t 00:30:00 -J gpu-peft ci/smoke.sh --gpu peft
```

Look for `Pelle GPU smoke test passed: lora` or `peft` in
`../mt_oil_no_runs/slurm_logs/check-<jobid>.log` and a Slurm state of
`COMPLETED`. If a job fails, inspect the first exception before starting a grid.

Both use cached NLLB-600M and real NPD training and validation pairs. LoRA
checks the Experiment 6 adapter and FP32 full fine-tuning. PEFT checks one
configuration per method: LoRA, Prefix, IA3, BitFit and Adapter. Each runs
four scheduled steps without warmup, requires an actual CUDA optimizer update
and scores a validation batch. The checks leave cuDNN settings unchanged.
Only temporary training directories are used; no checkpoints or `run_01`
are created. These are not quality measurements or tests of the optional
M2M100 and OPUS backbones.

Submit GPU jobs manually from that same directory using the main README.
Keep dependent stages in the same release so that they share outputs.
Check `git rev-parse HEAD` (or the archive SHA in `REVISION`) before continuing a batch.
