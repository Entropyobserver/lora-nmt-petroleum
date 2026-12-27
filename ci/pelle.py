"""Check local files or verify and deliver HEAD. SSH authentication stays local."""
import argparse
import io
import json
import os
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
BRANCH = "codex/pelle-ci"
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
    if branch not in ("main", BRANCH):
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


def check_idle(project):
    """Keep the live path stable for running, pending and suspended Pelle jobs."""
    jobs = subprocess.check_output(["squeue", "--me", "-h", "-o", "%i|%Z|%o"], text=True)
    pattern = re.compile(rf"(?<![\w.-]){re.escape(project.name)}(?![\w.-])")
    for line in jobs.splitlines():
        job, workdir, command = line.split("|", 2)
        if workdir in ("", "N/A", "(null)") or pattern.search(f"{workdir} {command}"):
            raise SystemExit(f"Check Pelle job {job} before updating {project}. No jobs were changed.")


def migrate(sha):
    """Replace only an intact archive installation, keeping the entire old tree."""
    # Step 1: Refuse an unexpected checkout, missing storage or a busy installation.
    base = Path(BASE).resolve()
    project = base / "mt_oil_no"
    results = base / "mt_oil_no_runs"
    if ROOT != base / "mt_oil_no.next" or not project.is_dir() or project.is_symlink():
        raise SystemExit("Expected a fresh mt_oil_no.next beside the existing mt_oil_no")
    if (git("branch", "--show-current").decode().strip() != BRANCH
            or git("rev-parse", "--abbrev-ref", "@{upstream}").decode().strip() != f"origin/{BRANCH}"
            or git("rev-parse", "@{upstream}").decode().strip() != sha):
        raise SystemExit("Unexpected upstream branch")
    if git("remote", "get-url", "origin").decode().strip() != f"https://github.com/{REPO}.git":
        raise SystemExit("Unexpected origin")
    if git("status", "--porcelain") or (project / ".git").exists():
        raise SystemExit("Expected a clean new clone and a non-Git installation")
    if (ROOT / "outputs").exists() or not all((ROOT / path).exists() for path in [*FILES, *SOURCE_DIRS]):
        raise SystemExit("Check the sparse checkout paths before migrating")
    for folder in (results, results / "lora", results / "peft", results / "slurm_logs"):
        if folder.is_symlink() or not folder.is_dir() or not os.access(folder, os.W_OK):
            raise SystemExit(f"Check storage: {folder}")
    check_idle(project)
    require_success(sha)

    # Step 2: Compare the old package with its exact Git revision before moving it.
    previous = (project / "REVISION").read_text().strip()
    if not re.fullmatch("[0-9a-f]{40}", previous):
        raise SystemExit("Unrecognized REVISION")
    git("merge-base", "--is-ancestor", previous, sha)
    with tarfile.open(fileobj=io.BytesIO(package(previous))) as archive:
        expected = {m.name for m in archive if m.isfile()}
        for path in project.rglob("*"):
            if path.is_symlink():
                raise SystemExit(f"Inspect existing link: {path}")
            if path.is_dir() or path == project / "REVISION" or "__pycache__" in path.parts:
                continue
            name = path.relative_to(project).as_posix()
            if name not in expected or path.read_bytes() != archive.extractfile(name).read():
                raise SystemExit(f"Inspect local changes: {path}")
            expected.remove(name)
        if expected:
            raise SystemExit(f"Missing files: {sorted(expected)}")

    # Step 3: Keep the Git marker local. Future runs read their commit from HEAD.
    git("config", "--local", "pull.ff", "only")
    with (ROOT / ".git/info/exclude").open("a") as exclude:
        exclude.write("\n/REVISION\n")
    check_idle(project)
    with (ROOT / "REVISION").open("x") as marker:
        marker.write("git\n")
    backup = Path(tempfile.mkdtemp(prefix="mt_oil_no_backup_", dir=base)) / project.name
    project.rename(backup)
    try:
        ROOT.rename(project)
    except OSError:
        backup.rename(project)
        raise
    print("Backup:", backup)
    print("Git checkout:", project, sha)
    print("Results unchanged:", results)


def deploy(sha, archive, *, peft=False):
    # One interactive login. The remote shell reads the tar stream from stdin.
    study = "peft" if peft else "lora"
    command = f"""
set -eu
umask 077
cd {BASE}
release="$PWD/mt_oil_no"
results="$PWD/mt_oil_no_runs"
if [ -e "$release" ] || [ -L "$release" ]; then
    echo "Refusing to overwrite $release. Check queued and running jobs first." >&2
    exit 1
fi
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
    echo "PEFT private inputs: $private_data"
fi
# Step 2: Slurm opens logs before the job script runs. Never replace existing results.
for dir in "$results" "$results/lora" "$results/peft" "$results/slurm_logs"; do
    test ! -L "$dir" || exit 1
    mkdir -p "$dir"
    test -w "$dir"
done
# Step 3: Publish only a complete upload. Never swap code under active jobs.
stage=$(mktemp -d "$PWD/.mt_oil_no.XXXXXXXX")
tar -xzf - -C "$stage"
printf '%s\\n' {sha} > "$stage/REVISION"
mv -nT "$stage" "$release"
test ! -d "$stage" || {{ echo "Destination appeared during upload; kept $stage" >&2; exit 1; }}
echo "Deployed to $release"
echo "Results: $results"
echo "Slurm logs: $results/slurm_logs"
"""
    subprocess.run(["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
                    "yaxj1@pelle.uppmax.uu.se", command], input=archive, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-worktree", action="store_true", help="Test uncommitted local files in isolation")
    mode.add_argument("--check", action="store_true", help="Test the HEAD archive locally")
    mode.add_argument("--migrate", action="store_true", help="Switch an idle Pelle archive to a verified Git clone")
    mode.add_argument("--deploy", action="store_true", help="Require green CI and upload HEAD")
    parser.add_argument("--peft", action="store_true", help="Require private PEFT inputs on Pelle before deployment")
    args = parser.parse_args()
    if args.peft and not args.deploy:
        parser.error("--peft requires --deploy")
    sha = git("rev-parse", "HEAD").decode().strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise SystemExit("Invalid commit ID")
    if args.migrate:
        migrate(sha)
        return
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
