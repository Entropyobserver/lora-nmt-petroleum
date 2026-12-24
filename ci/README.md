# Pelle delivery

Pelle CI checks pushes to `main` and `codex/pelle-ci`, and pull requests.
It checks the release package, Python and shell syntax, exact source overlap,
array sizes and both result collectors. It uses synthetic metrics for the
collectors. It does not validate scientific claims or train models.

## Local checks

Run from the repository root with Git, Bash, Python 3.10.13+ and PyYAML.
On Windows, put Git Bash's bin directory first on PATH for this check.

```powershell
$env:Path = "D:\Program Files\Git\bin;" + $env:Path
python ci/pelle.py --check
```

The package comes from the current commit. Uncommitted edits are excluded.
It includes experiment scripts, analysis code, the shared configuration,
the environment spec, CPU checks and the three configured JSON splits.

## Deploy from the local terminal

After the push check passes, run the following from the same commit using
Python 3.10+ and OpenSSH. The deployment uses the public GitHub API and the
existing Pelle account, project directory and Conda setup from the jobs.

```powershell
python ci/pelle.py --deploy
```

Authenticate in the SSH terminal. The command checks the exact commit against
the latest matching push run, uploads a fresh private directory under
`nmt-releases` and prints its path. Keep this path with the run records.
Every upload gets a separate directory, even for the same commit.

## Check on Pelle

From the printed directory on Pelle, run these commands to submit a short
CPU job and check the queue. Review `logs/check-<jobid>.log` before training.

```bash
sbatch ci/smoke.sh
squeue -u "$USER"
```

The CPU job checks the installed imports and reads the real dataset offline.
Submit GPU jobs manually from that same directory using the main README.
Keep dependent stages in the same release so that they share outputs.
To return to a previous version, use its directory and check `REVISION`.
