"""CPU checks for an unpacked Pelle release. No model downloads."""
import json
import os
import re
import subprocess
import sys
import tempfile
from math import prod
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "experiments" / "en_no_expert"


def check_inputs(cfg):
    seen = set()
    sizes = {}
    for split in ("train", "val", "test"):
        path = ROOT / cfg["paths"]["data_dir"] / cfg["data"][split]
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert rows and all(r["source"].strip() and r["target"].strip() for r in rows), split
        sources = {r["source"] for r in rows}
        assert not seen.intersection(sources), f"Exact source overlap in {split}"
        seen.update(sources)
        sizes[split] = len(rows)
    print("Split sizes", sizes)
    exp = cfg["experiment"]
    for size in exp["train_sizes"] + [exp[k]["train_size"] for k in ("gridsearch", "stage1", "stage2")]:
        assert size == "full" or 0 < size <= sizes["train"], size
    assert len(set(exp["seeds"])) == len(exp["seeds"])


def check_jobs(exp):
    counts = {
        "a_exp1": len(exp["train_sizes"]) * len(exp["seeds"]),
        "b_exp2": prod(len(exp["gridsearch"][k]) for k in ("r", "alpha", "dropout")),
    }
    for script in [*SCRIPTS.glob("*.sh"), ROOT / "ci" / "smoke.sh"]:
        subprocess.run(["bash", "-n", script.relative_to(ROOT).as_posix()], cwd=ROOT, check=True)
        body = script.read_text(encoding="utf-8")
        for path in re.findall(r'python "\$PROJECT_ROOT/([^"]+\.py)"', body):
            assert (ROOT / path).is_file(), path
    for name, count in counts.items():
        body = (SCRIPTS / f"{name}.sh").read_text(encoding="utf-8")
        assert f"#SBATCH --array=0-{count - 1}" in body.splitlines(), name
    print("Slurm array sizes", counts)


def check_summaries(tmp):
    # Exercise both real command-line entry points with tiny, disposable runs.
    (tmp / "config.yaml").write_bytes((ROOT / "config.yaml").read_bytes())
    env = dict(os.environ, PROJECT_ROOT=str(tmp))
    for name, folder, runs in (
        ("a_exp1", "exp1_data_scaling", [
            (f"size_100/seed_{seed}", dict(data_size=100, seed=seed, test_bleu=score, test_chrf=70))
            for seed, score in [(42, 0.4), (123, 0.6)]
        ]),
        ("b_exp2", "exp2_gridsearch", [
            (f"r{r}_a64_d0.0", dict(config=dict(r=r, alpha=64, dropout=0.0),
                                  val_metrics=dict(bleu=score, chrf=72, loss=0.8)))
            for r, score in [(8, 0.6), (16, 0.5)]
        ]),
    ):
        output = tmp / "outputs" / folder
        for run, metrics in runs:
            (output / run).mkdir(parents=True)
            (output / run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py"), "--summarize"],
                       env=env, cwd=tmp, check=True)
        assert len(json.loads((output / "results.json").read_text())) == len(runs)
    assert json.loads((output / "best_config.json").read_text())["r"] == 8


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run checks without Python optimization")
    for path in ROOT.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    check_inputs(config)
    check_jobs(config["experiment"])
    with tempfile.TemporaryDirectory() as work:
        check_summaries(Path(work))
    print("Release checks passed")
