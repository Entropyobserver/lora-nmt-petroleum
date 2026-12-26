"""Check local files or verify and deliver HEAD. SSH authentication stays local."""
import argparse
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO = "Entropyobserver/lora-nmt-petroleum"
BASE = "/gorilla/proj/uppmax2026-1-123/uppmax2026-1-123/private/yaxj1"
SOURCE_DIRS = ("analysis", "scripts", "experiments", "tests")
FILES = [
    "config.yaml", "Environment.yml", "ci/check.py", "ci/smoke.sh",
    "data/final_splits_npd/train.json", "data/final_splits_npd/val.json",
    "data/final_splits_npd/test.json",
]


def git(*args):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", *args], cwd=ROOT)


def package(sha=None):
    if sha is None:
        paths = [p.relative_to(ROOT).as_posix() for folder in SOURCE_DIRS
                 for p in (ROOT / folder).rglob("*") if p.is_file()]
        files = FILES + [p for p in paths if p.endswith((".py", ".sh"))]
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for name in files:
                tar.add(ROOT / name, arcname=name, recursive=False)
        archive = buffer.getvalue()
    else:
        paths = git("ls-tree", "-r", "--name-only", sha, "--", *SOURCE_DIRS).decode().splitlines()
        files = FILES + [p for p in paths if p.endswith((".py", ".sh"))]
        archive = git("archive", "--format=tar.gz", sha, "--", *files)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        members = [m for m in tar if not m.isdir()]
        if any(not m.isfile() for m in members) or {m.name for m in members} != set(files):
            raise RuntimeError("Unexpected release contents")
        for m in members:
            if m.name.endswith(".sh") and b"\r" in tar.extractfile(m).read():
                raise RuntimeError(f"Shell script needs LF line endings: {m.name}")
    return archive


def require_success(sha):
    """Only a successful push of this exact branch and commit can release it."""
    branch = git("branch", "--show-current").decode().strip()
    if branch not in ("main", "codex/pelle-ci"):
        raise SystemExit("Deploy from main or codex/pelle-ci only")
    url = f"https://api.github.com/repos/{REPO}/actions/workflows/pelle.yml/runs?event=push&head_sha={sha}"
    with urllib.request.urlopen(url, timeout=20) as response:
        runs = json.load(response)["workflow_runs"]
    eligible = [r for r in runs if r["path"] == ".github/workflows/pelle.yml"
                and r["head_sha"] == sha and r["head_branch"] == branch
                and r["head_repository"] and r["head_repository"]["full_name"] == REPO]
    latest = max(eligible, key=lambda r: r["id"], default=None)
    if not latest or latest["conclusion"] != "success":
        raise SystemExit(f"No successful Pelle CI push check for {sha}. Deployment stopped.")
    print("Verified", latest["html_url"], flush=True)


def deploy(sha, archive, *, peft=False):
    # One interactive login. The remote shell reads the tar stream from stdin.
    study = "peft" if peft else "lora"
    command = f"""
set -eu
umask 077
cd {BASE}
command -v sbatch >/dev/null
test -x conda_envs/mt26/bin/python || {{ echo "Missing conda_envs/mt26" >&2; exit 1; }}
test -r ~/miniconda3/etc/profile.d/conda.sh
if [ "{study}" = peft ]; then
    # Step 1: Use a complete pair from one location. Never mix corpus versions.
    external=equinor/equinor_full/test.jsonl
    glossary=term/npd_glossary_cleaned.json
    private_data=
    for root in "$PWD/nmt-data" "$PWD/mt_oil_no_peft/data"; do
        for file in "$root/$external" "$root/$glossary"; do
            test -f "$file" && test -r "$file" && test -s "$file" || continue 2
        done
        private_data="$root"
        break
    done
    if [ -z "$private_data" ]; then
        echo "Need $external and $glossary together under nmt-data or mt_oil_no_peft/data" >&2
        exit 1
    fi
fi
# Step 2: Create links only inside the new release, leaving both inputs untouched.
mkdir -p nmt-releases
results="$PWD/mt_oil_no_runs"
release=$(mktemp -d "$PWD/nmt-releases/{sha[:12]}.XXXXXXXX")
cd "$release"
tar -xzf -
if [ "{study}" = peft ]; then
    mkdir -p data/equinor/equinor_full data/term
    ln -s "$private_data/$external" "data/$external"
    ln -s "$private_data/$glossary" "data/$glossary"
    echo "PEFT private inputs: $private_data"
fi
# Step 3: Keep results outside the release, even for commands run without Slurm.
for family in lora peft; do
    mkdir -p "$results/$family" "outputs/$family"
    ln -s "$results/$family" "outputs/$family/runs"
done
# Slurm opens its log before the launcher can set environment variables.
log_dir="$results/slurm_logs/$(basename "$release")"
mkdir -p "$log_dir"
ln -s "$log_dir" logs
printf '%s\\n' {sha} > REVISION
echo "Deployed to $release"
echo "Results: $results"
echo "Slurm logs: $log_dir"
echo "For a CPU check, run: cd $release && sbatch ci/smoke.sh {study}"
"""
    subprocess.run(["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
                    "yaxj1@pelle.uppmax.uu.se", command], input=archive, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-worktree", action="store_true", help="Test uncommitted local files in isolation")
    mode.add_argument("--check", action="store_true", help="Test the HEAD archive locally")
    mode.add_argument("--deploy", action="store_true", help="Require green CI and upload HEAD")
    parser.add_argument("--peft", action="store_true", help="Link private PEFT inputs on Pelle during deployment")
    args = parser.parse_args()
    if args.peft and not args.deploy:
        parser.error("--peft requires --deploy")
    sha = git("rev-parse", "HEAD").decode().strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise SystemExit("Invalid commit ID")
    archive = package(None if args.check_worktree else sha)
    label = "Local working tree" if args.check_worktree else f"Committed release {sha}"
    print(f"{label} ({len(archive)} bytes)", flush=True)
    if args.deploy:
        require_success(sha)
        deploy(sha, archive, peft=args.peft)
    else:
        with tempfile.TemporaryDirectory() as work:
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(work, filter="data")
            subprocess.run([sys.executable, "-B", "ci/check.py"], cwd=work, check=True)


if __name__ == "__main__":
    main()
