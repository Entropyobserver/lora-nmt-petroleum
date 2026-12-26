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
and pandas. The CI package versions match `Environment.yml`.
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
the environment spec, CPU checks and the three configured NPD JSON splits.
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

## Deploy from the local terminal

After the push check passes, run the following from the same commit using
Python 3.10+ and OpenSSH. The deployment uses the public GitHub API and the
existing Pelle account, project directory and Conda setup from the jobs.

```powershell
python ci/pelle.py --deploy         # LoRA only
python ci/pelle.py --deploy --peft  # Alternative: include private links for PEFT
```

Authenticate in the SSH terminal. The command checks the exact commit against
the latest matching push run, uploads a fresh private directory under
`nmt-releases` and prints its path. Keep this path with the run records.
Every upload gets a separate directory, even for the same commit.

### Code and results

Under the private storage root, the layout after training is:

```text
nmt-releases/<commit>.<suffix>/    # code, REVISION and links
mt_oil_no_runs/lora/run_01/        # LoRA experiments 1-6
mt_oil_no_runs/peft/run_01/        # PEFT stages A-F
mt_oil_no_runs/slurm_logs/<commit>.<suffix>/
```

Deployment links `outputs/lora/runs`, `outputs/peft/runs` and `logs` to the
corresponding external directories. The same paths work in Slurm and in
manual analysis commands. No historical folders are moved or renamed.
Deployment alone does not start a batch or submit a job.

Keep the same commit and batch name across seeds and stages. The first
training job or PEFT plan records the release commit in the batch's
`config.json`. To start a new batch, change only the relevant output path
in `config.yaml` (`paths.output_dir` for LoRA, `peft.output_dir` for PEFT)
to end in `run_02` before committing and checking the new release.

Both studies use the existing `conda_envs/mt26`. Deployment checks that
interpreter before extracting anything. It does not update any environment.
PEFT first checks `nmt-data/` under the private storage root, then the
existing `mt_oil_no_peft/data/`. One directory must contain **both** files:

```text
equinor/equinor_full/test.jsonl
term/npd_glossary_cleaned.json
```

The PEFT deployment checks both files before creating the release and links
only those files under `data/`. Keep them unchanged throughout the study.
The deployment uses the committed package, never local uncommitted edits.

## Check on Pelle

From the printed directory on Pelle, run these commands to submit a short
CPU job and check the queue. Review `logs/check-<jobid>.log` before training.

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
nonempty weight files or all listed shards, not the contents of the weights
or GPU compatibility. The selected path is printed in the job log.
Submit GPU jobs manually from that same directory using the main README.
Keep dependent stages in the same release so that they share outputs.
To return to a previous version, use its directory and check `REVISION`.
