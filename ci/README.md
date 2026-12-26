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

For PEFT only, place these two files under the private Pelle storage root
before deployment, outside Git and outside the release directories:

```text
nmt-data/equinor/equinor_full/test.jsonl
nmt-data/term/npd_glossary_cleaned.json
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

The CPU job checks NPD, cached weights, tokenizers and BLEU/chrF offline.
PEFT mode also checks the glossary, Equinor document IDs and the M2M100
and OPUS-MT caches. Check COMET separately before requesting Step D.
Submit GPU jobs manually from that same directory using the main README.
Keep dependent stages in the same release so that they share outputs.
To return to a previous version, use its directory and check `REVISION`.
