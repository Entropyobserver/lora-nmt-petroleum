"""CPU checks for an unpacked Pelle release. No model downloads."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from math import prod
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.peft.peft_config import ALL_METHODS, diagnostic_jobs, read_config

EXPERIMENTS = ROOT / "experiments"
SCRIPTS = EXPERIMENTS / "lora"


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
    assert exp["seeds"] and 0 <= cfg["training"]["warmup_ratio"] < 1
    assert exp["stage1"]["max_candidates"] > 0
    assert exp["stage1"]["eval_steps"] > 0
    peft = cfg["peft"]
    assert peft["train_size"] == "full" or 0 < peft["train_size"] <= sizes["train"]
    assert peft["output_dir"] != cfg["paths"]["output_dir"]


def check_jobs(exp):
    # Step 1: Compare each launcher with the jobs available to one Slurm array.
    cfg = read_config()
    seeds = cfg["experiment"]["seeds"]
    assert set(cfg["methods"]) == set(ALL_METHODS)
    jobs = diagnostic_jobs(seeds, grids=cfg["methods"])
    assert len({(job["method"], job["config_id"], job["seed"]) for job in jobs}) == len(jobs)
    counts = {
        "lora/a_data_scaling": len(exp["train_sizes"]) * len(exp["seeds"]),
        "lora/b_gridsearch": prod(len(exp["gridsearch"][k]) for k in ("r", "alpha", "dropout")),
        "peft/a_train_peft": len(jobs) // len(ALL_METHODS),
        "peft/c_robustness": len(diagnostic_jobs(seeds, ["lora"], grids=cfg["methods"])),
    }
    # Step 2: Check shell syntax and every referenced Python entry point.
    bash = shutil.which("bash") or "bash"
    for script in [*EXPERIMENTS.rglob("*.sh"), ROOT / "ci" / "smoke.sh"]:
        subprocess.run([bash, "-n", script.relative_to(ROOT).as_posix()], cwd=ROOT, check=True)
        body = script.read_text(encoding="utf-8")
        for path in re.findall(r'python "\$PROJECT_ROOT/([^"]+\.py)"', body):
            assert (ROOT / path).is_file(), path
    for name, count in counts.items():
        body = (EXPERIMENTS / f"{name}.sh").read_text(encoding="utf-8")
        assert f"#SBATCH --array=0-{count - 1}" in body.splitlines(), name
    print("Slurm array sizes", counts)


def check_summaries(tmp):
    # Exercise both real command-line entry points with tiny, disposable runs.
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["paths"].update(data_dir=".", output_dir="outputs/lora/runs/ci")
    cfg["data"]["train"] = "train.json"
    cfg["experiment"].update(train_sizes=[100], seeds=[42, 123],
                             gridsearch=dict(train_size=100, r=[8, 16, 32], alpha=[64], dropout=[0.0]))
    (tmp / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    train = tmp / cfg["data"]["train"]
    train.parent.mkdir(parents=True, exist_ok=True)
    train.write_text(json.dumps([{}] * 100), encoding="utf-8")
    env = dict(os.environ, PROJECT_ROOT=str(tmp))
    for name, folder, runs in (
        ("a_data_scaling", "exp1_data_scaling", [
            (f"size_100/seed_{seed}", dict(data_size=100, seed=seed, val_bleu=score, val_chrf=70, test_bleu=1-score))
            for seed, score in [(42, 0.4), (123, 0.6)]
        ]),
        ("b_gridsearch", "exp2_gridsearch", [
            (f"r{r}_a64_d0.0", dict(config=dict(r=r, alpha=64, dropout=0.0),
                                  val_metrics=dict(bleu=score, chrf=72, loss=0.8)))
            for r, score in [(8, 0.5), (16, 0.6), (32, 0.6)]
        ]),
    ):
        output = tmp / cfg["paths"]["output_dir"] / folder
        for run, metrics in runs:
            run = Path("raw_runs") / run
            (output / run).mkdir(parents=True)
            (output / run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py"), "--summarize"],
                       env=env, cwd=tmp, check=True)
        output = output / "summaries"
        assert len(json.loads((output / "results.json").read_text())) == len(runs)
        table = pd.read_csv(output / "results.csv")
        assert len(table) == len(runs) and table["failed"].isna().all()
        if name == "a_data_scaling":
            assert list(table) == ["data_size", "seed", "val_bleu", "val_chrf", "val_loss", "model_path", "failed"]
            summary = pd.read_csv(output / "summary.csv")
            assert list(summary) == ["data_size", "val_bleu_mean", "val_bleu_std", "val_chrf_mean", "val_chrf_std"]
            assert summary.iloc[0].tolist() == [100, 0.5, 0.1414, 70, 0]
            assert json.loads((output / "best_model.json").read_text())["seed"] == 123
        else:
            assert list(table) == ["r", "alpha", "dropout", "val_bleu", "val_chrf", "val_loss",
                                   "model_path", "training_time_seconds", "failed"]
            # r=16 and r=32 tie; the first in the original run order wins.
            assert json.loads((output / "best_config.json").read_text())["r"] == 16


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
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
                    "-p", "test_protocol.py"], cwd=ROOT, check=True)
    print("Release checks passed")
