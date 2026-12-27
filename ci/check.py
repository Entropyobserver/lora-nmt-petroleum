"""Release checks and optional offline training on one Pelle L40S."""
import argparse
import importlib.metadata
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

from experiments.peft.peft_config import ALL_METHODS, BACKBONES, diagnostic_jobs, read_config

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
        if script.is_relative_to(EXPERIMENTS):
            assert "#SBATCH -p gpu" in body.splitlines(), script
            assert re.findall(r"^#SBATCH --gres=.*$", body, re.M) == ["#SBATCH --gres=gpu:l40s:1"], script
        for line in body.splitlines():
            if line.startswith(("#SBATCH -o ", "#SBATCH -e ")):
                assert line.split()[2].startswith("../mt_oil_no_runs/slurm_logs/"), script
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
    env.pop("MT_OIL_OUTPUT_ROOT", None)
    for name, folder, runs in (
        ("a_data_scaling", "exp1_data_scaling", [
            (f"size_100/seed_{seed}", dict(data_size=100, seed=seed, val_bleu=score, val_chrf=70, test_bleu=1-score))
            for seed, score in [(42, 0.4), (123, 0.6)]
        ]),
        ("b_gridsearch", "exp2_gridsearch", [
            (f"r{r}_a64_d0.0", dict(config=dict(r=r, alpha=64, dropout=0.0),
                                  val_metrics=dict(bleu=score, chrf=72, chrf_pp=60 + r, loss=0.8)))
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
            assert list(table) == ["r", "alpha", "dropout", "val_bleu", "val_chrf", "val_chrf_pp", "val_loss",
                                   "model_path", "training_time_seconds", "failed"]
            assert (table.val_chrf_pp == 60 + table.r).all()
            # A BLEU tie uses the first sorted path, not the higher chrF++.
            assert json.loads((output / "best_config.json").read_text())["r"] == 16


def check_dependencies(study, comet):
    """Compare installed training packages with the shared mt26 pins, including CPU/CUDA builds."""
    spec = yaml.safe_load((ROOT / "Environment.yml").read_text(encoding="utf-8"))
    assert spec["name"] == "mt26", "The launchers require the mt26 environment"
    packages = next(item["pip"] for item in spec["dependencies"] if isinstance(item, dict))
    pins = dict(item.split("==") for item in packages if "==" in item)
    required = ["torch", "transformers", "peft", "accelerate", "datasets", "evaluate",
                "huggingface-hub", "tokenizers", "sentencepiece", "safetensors", "sacrebleu",
                "optuna", "numpy", "pandas"]
    if study == "peft":
        required.append("sacremoses")
    if comet:
        required.append("unbabel-comet")
    problems = []
    if sys.version_info[:2] != (3, 10):
        problems.append(f"Expected Python 3.10, found {sys.version.split()[0]}")
    for package in required:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "missing"
        if version.split("+")[0] != pins[package]:
            problems.append(f"{package}: expected {pins[package]}, found {version}")
    if problems:
        raise RuntimeError("; ".join(problems))


def check_data(cfg, study):
    from scripts.data.data_loader import DataManager
    from scripts.data.dataset import TranslationDataset
    from scripts.evaluation.terminology_metrics import load_term_pairs

    train, val, test = DataManager(cfg).load_splits(include_test=True)
    sample = train.subset(100, seed=42)
    assert len(sample) == 100 and sample.samples == train.subset(100, seed=42).samples
    print("NPD:", len(train), len(val), len(test))
    if study == "peft":
        data = ROOT / cfg["paths"]["data_dir"]
        external = TranslationDataset.from_file(data / cfg["evaluation"]["equinor"],
                                                cfg["model"]["src_lang"], cfg["model"]["tgt_lang"])
        terms = load_term_pairs(data / cfg["evaluation"]["glossary"])
        assert external and terms, "Missing Equinor sentences or glossary entries"
        assert all(row.source.strip() and row.target.strip()
                   and str((row.metadata or {}).get("en_doc_id", "")).strip() not in ("", "None")
                   for row in external.samples), "Invalid Equinor document mapping"
        print("Equinor:", len(external), "Glossary:", len(terms))


def check_model(name, model):
    """Validate the exact snapshot the training launcher will select, without loading weights."""
    from transformers import AutoConfig, AutoTokenizer
    from scripts.model.base_trainer import cached_snapshot

    folder = cached_snapshot(model["pretrained"], Path(os.environ["MT_OIL_MODEL_CACHE"]))
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    assert config.is_encoder_decoder, f"Not a translation checkpoint: {folder}"
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if name == "opus":
        import sacremoses
        assert f">>{model['tgt_lang']}<<" in tokenizer.supported_language_codes
    else:
        for language in (model["src_lang"], model["tgt_lang"]):
            token = (tokenizer.get_lang_id(language) if name == "m2m100"
                     else tokenizer.convert_tokens_to_ids(language))
            assert token not in (None, tokenizer.unk_token_id), f"Missing language: {language}"
    print("Cached:", folder)


def check_metrics(comet):
    from scripts.evaluation.base_evaluator import BaseEvaluator

    evaluator = BaseEvaluator(use_comet=comet)
    reference = ["Dette er en enkel test."]
    scores = evaluator.evaluate_all(["This is a simple test."], reference, reference)
    assert scores["bleu"] > .99 and scores["chrf"] > 99 and scores["chrf_pp"] > 99
    if comet and scores.get("comet_status") != "ok":
        raise RuntimeError("Check Unbabel/wmt22-comet-da and xlm-roberta-large caches")


def check_offline(study, comet):
    """Report all missing components in one pass so a missing OPUS cache cannot hide other issues."""
    # Step 1: Refuse online lookups before importing any Hugging Face libraries.
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_EVALUATE_OFFLINE="1")
    # Some evaluation libraries also use direct HTTP fallbacks outside the Hub.
    def offline_only(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise OSError("Network access disabled during offline checks")

    sys.addaudithook(offline_only)
    cfg = read_config()
    checks = [("mt26", check_dependencies, study, comet), ("data", check_data, cfg, study)]
    for name in (BACKBONES if study == "peft" else ["nllb"]):
        checks.append((name, check_model, name, cfg[BACKBONES[name].config_key]))
    checks.append(("metrics", check_metrics, comet))

    # Step 2: Each component is independent. A single failure blocks the final pass.
    failed = []
    for label, check, *args in checks:
        try:
            check(*args)
            print("OK:", label)
        except Exception as exc:
            print(f"FAILED: {label}: {type(exc).__name__}: {exc}")
            failed.append(label)
    if failed:
        raise SystemExit("Offline checks failed: " + ", ".join(failed))


def smoke_settings(study, cfg, work):
    """Keep the real batch size, precision and trainable layers for each short run."""
    from experiments.peft.a_train_peft import make_train_config

    seed = cfg["experiment"]["seeds"][0]
    if study == "lora":
        from scripts.model.base_trainer import comparison_settings

        yield "lora", comparison_settings(cfg, "lora", seed, work / "lora")
        yield "full_ft", comparison_settings(cfg, "ft", seed, work / "full_ft")
    else:
        for method in ALL_METHODS:
            job = diagnostic_jobs([seed], [method], grids=cfg["methods"])[0]
            yield method, make_train_config(cfg, work / method, job)


def train_smoke(cfg, method, settings):
    """Run a few optimizer steps, then generate and score a small validation batch."""
    from experiments.peft.a_train_peft import get_trainer
    from scripts.data.data_loader import DataManager

    # Step 1: Allow FP16 loss scaling to settle. Skip warmup and all model saves.
    settings.update(epochs=1, warmup_steps=0, warmup_ratio=0., early_stopping_patience=0,
                    eval_strategy="no", save_strategy="no", save_final_model=False)
    batch = settings["batch_size"]
    size = 4 * batch * settings["gradient_accumulation_steps"]
    train, val = DataManager(cfg).load_train_val(size, seed=settings["seed"])
    print(f"Training {method}: {size} pairs, batch={batch}, fp16={settings['fp16']}")
    runner = get_trainer(method, cfg)
    result = runner.train(train.to_list(), val.to_list()[:batch], settings)

    # Step 2: Trainer global_step can advance even when AMP skips the optimizer.
    # Count actual AdamW steps on trainable GPU weights, not just batches seen.
    optimizer = result["trainer"].optimizer
    updates = max((int(state["step"]) for p, state in optimizer.state.items()
                   if p.is_cuda and p.requires_grad and "step" in state), default=0)
    if updates == 0:
        raise RuntimeError(f"{method}: no CUDA optimizer update")
    print(f"OK: {method}, CUDA updates={updates}, validation loss={result['loss']:.4f}, "
          f"chrF={result['chrf']:.2f}, chrF++={result['chrf_pp']:.2f}")


def check_gpu(study, config):
    import torch

    # Step 1: Refuse CPU fallback or a different GPU before opening the checkpoint.
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU smoke test requires exactly one visible L40S")
    gpu = torch.cuda.get_device_name()
    print(f"GPU: {gpu}, torch={torch.__version__}, CUDA={torch.version.cuda}, "
          f"cuDNN={torch.backends.cudnn.version()}, cuDNN SDPA={torch.backends.cuda.cudnn_sdp_enabled()}")
    if "L40S" not in gpu.upper():
        raise RuntimeError(f"Expected L40S, found {gpu}")
    if not os.getenv("MT_OIL_MODEL_CACHE"):
        raise RuntimeError("Use ci/smoke.sh with the Pelle model cache")

    # Step 2: Use the same NLLB checkpoint as the experiments, outside run_01.
    cfg = config if study == "lora" else read_config()
    with tempfile.TemporaryDirectory(prefix="nmt-gpu-") as work:
        for method, settings in smoke_settings(study, cfg, Path(work)):
            train_smoke(cfg, method, settings)
    print(f"Pelle GPU smoke test passed: {study}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", choices=("lora", "peft"))
    mode.add_argument("--gpu", choices=("lora", "peft"))
    parser.add_argument("--comet", action="store_true")
    args = parser.parse_args()
    if args.comet and not args.offline:
        parser.error("--comet requires --offline")
    if not __debug__:
        raise RuntimeError("Run checks without Python optimization")
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if args.gpu:
        check_gpu(args.gpu, config)
        sys.exit(0)
    for path in ROOT.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    check_inputs(config)
    check_jobs(config["experiment"])
    with tempfile.TemporaryDirectory() as work:
        check_summaries(Path(work))
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
                    "-p", "test_protocol.py"], cwd=ROOT, check=True)
    print("Release checks passed")
    if args.offline:
        check_offline(args.offline, args.comet)
