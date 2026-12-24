"""Verify or deliver a committed release. SSH authentication stays local."""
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
FILES = [
    "config.yaml", "Environment.yml", "ci/check.py", "ci/smoke.sh",
    "data/final_splits_npd/train.json", "data/final_splits_npd/val.json",
    "data/final_splits_npd/test.json",
]


def git(*args):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", *args], cwd=ROOT)


def package(sha):
    paths = git("ls-tree", "-r", "--name-only", sha, "--", "analysis", "scripts",
                "experiments/en_no_expert").decode().splitlines()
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
    url = f"https://api.github.com/repos/{REPO}/actions/runs?event=push&head_sha={sha}"
    with urllib.request.urlopen(url, timeout=20) as response:
        runs = json.load(response)["workflow_runs"]
    eligible = [r for r in runs if r["path"] == ".github/workflows/pelle.yml"
                and r["head_sha"] == sha and r["head_branch"] in ("main", "codex/pelle-ci")
                and r["head_repository"] and r["head_repository"]["full_name"] == REPO]
    latest = max(eligible, key=lambda r: r["id"], default=None)
    if not latest or latest["conclusion"] != "success":
        raise SystemExit(f"No successful Pelle CI push check for {sha}. Deployment stopped.")
    print("Verified", latest["html_url"], flush=True)


def deploy(sha, archive):
    # One interactive login. The remote shell reads the tar stream from stdin.
    command = f"""
set -eu
umask 077
cd {BASE}
command -v sbatch >/dev/null
test -x conda_envs/mt_old_clone/bin/python
test -r ~/miniconda3/etc/profile.d/conda.sh
mkdir -p nmt-releases
release=$(mktemp -d "$PWD/nmt-releases/{sha[:12]}.XXXXXXXX")
cd "$release"
tar -xzf -
mkdir logs
printf '%s\\n' {sha} > REVISION
echo "Deployed to $release"
echo "For a CPU check, run: cd $release && sbatch ci/smoke.sh"
"""
    subprocess.run(["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
                    "yaxj1@pelle.uppmax.uu.se", command], input=archive, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Test the HEAD archive locally")
    mode.add_argument("--deploy", action="store_true", help="Require green CI and upload HEAD")
    args = parser.parse_args()
    sha = git("rev-parse", "HEAD").decode().strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise SystemExit("Invalid commit ID")
    archive = package(sha)
    print(f"Committed release {sha} ({len(archive)} bytes)", flush=True)
    if args.deploy:
        require_success(sha)
        deploy(sha, archive)
    else:
        with tempfile.TemporaryDirectory() as work:
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(work, filter="data")
            subprocess.run([sys.executable, "-B", "ci/check.py"], cwd=work, check=True)


if __name__ == "__main__":
    main()
