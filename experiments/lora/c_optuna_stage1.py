"""Experiment 3: Optuna Stage 1 (candidate search)

Input:
    config.yaml: experiment.stage1 and experiment.num_trials.
    A fixed training subset and the full validation split. ASHA uses BLEU
    during training. Candidate selection then considers both BLEU and chrF.

Output under exp3_optuna_stage1/:
    trial_{id}/       Per-trial scores and training or pruning cost
    results.csv       Trial history, including pruned trials
    top_configs.json  Distinct candidates for Experiment 4, not a final winner
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs
from scripts.evaluation.base_evaluator import check_bleu, check_scores
from scripts.experiment import experiment_dir, get_logger, read_config, write_json
from scripts.runtime_cost import log_cost


# Training budget

def build_train_config(cfg: dict, r: int, alpha: int, dropout: float, trial_dir: Path) -> dict:
    """Let ASHA prune short trials. Do not export the trial adapters."""
    from scripts.model.lora_trainer import lora_settings

    stage = cfg["experiment"]["stage1"]
    settings = lora_settings(cfg, trial_dir, cfg["project"]["seed"], r, alpha, dropout)
    settings.update(
        epochs=stage.get("epochs", settings["epochs"]),
        eval_strategy=stage["eval_strategy"],
        eval_steps=stage["eval_steps"],
        save_strategy=stage["save_strategy"],
        early_stopping_patience=0,
        save_final_model=False,
    )
    return settings


# Search space and pruning

def sample_params(trial, cfg: dict) -> dict:
    stage = cfg["experiment"]["stage1"]
    return {
        "r": trial.suggest_categorical("r", stage.get("r", [8, 16, 32])),
        "alpha": trial.suggest_categorical("alpha", stage.get("alpha", [16, 32, 64])),
        "dropout": trial.suggest_float(
            "dropout", stage.get("dropout_min", 0.0), stage.get("dropout_max", 0.2),
            step=stage.get("dropout_step", 0.05),
        ),
    }


# Train one trial

def make_objective(cfg, train_data, val_data, output_dir, logger):
    """Optimize BLEU and record chrF separately for Pareto selection."""
    # Stage 2, plots and CI can import the selection rules without training libraries.
    import optuna
    from transformers import TrainerCallback

    from scripts.model.lora_trainer import LoRATrainer

    class PruningCallback(TrainerCallback):
        def __init__(self, trial):
            self.trial = trial

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            # The final evaluation is the completed trial, not a pruning opportunity.
            if 0 < state.global_step < state.max_steps:
                check_bleu(metrics["eval_bleu"])
                self.trial.report(metrics["eval_bleu"], step=state.global_step)
                if self.trial.should_prune():
                    raise optuna.TrialPruned(f"Stopped at step {state.global_step}")

    def objective(trial):
        # Step 1: Ask Optuna for one combination of LoRA parameters.
        params = sample_params(trial, cfg)
        logger.info("Trial %d: %s", trial.number, params)

        # Step 2: Keep this trial separate from previous attempts.
        trial_dir = output_dir / f"trial_{trial.number}"
        trial_dir.mkdir(parents=True, exist_ok=False)

        # Step 3: Initialize a fresh LoRA trainer.
        trainer = LoRATrainer.from_config(cfg)

        # Step 4: Let ASHA check intermediate BLEU scores during training.
        train_config = build_train_config(cfg, **params, trial_dir=trial_dir)
        train_config["pruning_callback"] = PruningCallback(trial)

        # Step 5: Train on the same small subset as every other trial.
        # Pruned trials log their cost in the trainer before Optuna stops the trial.
        result = trainer.train(train_data, val_data, train_config, logger=logger)
        log_cost(logger, result["cost"])
        logger.info(f"BLEU={result['bleu']:.4f}  chrF={result['chrf']:.2f}")

        # Step 6: Optuna optimizes BLEU. Keep chrF for the Stage 2 shortlist.
        scores = {key: result[key] for key in ("bleu", "chrf", "loss")}
        metrics = {"trial": trial.number, "params": params, **scores}
        write_json(trial_dir / "result.json", metrics)

        trial.set_user_attr("chrf", float(result["chrf"]))
        trial.set_user_attr("loss", float(result["loss"]))
        return result["bleu"]

    return objective


# Search and candidate selection

def run_study(cfg, train_data, val_data, output_dir, logger):
    """Search one fixed subset. Pruned trials count toward the trial budget."""
    import optuna
    from optuna.pruners import SuccessiveHalvingPruner

    num_trials = cfg["experiment"]["num_trials"]
    logger.info("Trials=%s, Pruner=SuccessiveHalving", num_trials)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg["project"]["seed"]),
        pruner=SuccessiveHalvingPruner(
            min_resource=cfg["experiment"]["stage1"]["eval_steps"], reduction_factor=2
        ),
        study_name="nllb_lora_stage1",
    )
    study.optimize(
        make_objective(cfg, train_data, val_data, output_dir, logger),
        n_trials=num_trials,
        show_progress_bar=True,
    )
    return study


def config_key(row: dict) -> tuple:
    return row["r"], row["alpha"], round(row["dropout"], 10)


def dominates(left, right) -> bool:
    return (left[0] >= right[0] and left[1] >= right[1]
            and (left[0] > right[0] or left[1] > right[1]))


def select_candidates(rows: list[dict], limit: int) -> list[dict]:
    """Average repeated trials, then take distinct candidates by Pareto layer."""
    # Step 1: Group trials with the same rank, alpha and dropout.
    groups = defaultdict(list)
    for row in rows:
        check_scores(row)
        groups[config_key(row)].append(row)
    if not groups or limit < 1:
        raise ValueError("No candidates available")

    # Step 2: Average validation scores for repeated trials.
    scores = {key: (mean(r["bleu"] for r in group), mean(r["chrf"] for r in group))
              for key, group in groups.items()}

    # Step 3: Take one Pareto layer at a time until the shortlist is full.
    chosen = []
    layer = 1
    while scores and len(chosen) < limit:
        front = [key for key, pair in scores.items()
                 if not any(dominates(other, pair) for other in scores.values())]
        # Prefer BLEU, then chrF, only when a layer exceeds the remaining budget.
        for key in sorted(front, key=lambda k: (-scores[k][0], -scores[k][1], k)):
            bleu, chrf = scores.pop(key)
            chosen.append(dict(r=key[0], alpha=key[1], dropout=key[2],
                               bleu=bleu, chrf=chrf, pareto_layer=layer,
                               trials=[row["trial"] for row in groups[key]]))
            if len(chosen) == limit:
                break
        layer += 1
    return chosen


def save_report(study, output_dir: Path, logger, limit: int) -> None:
    """Keep the full trial history but select only completed trials."""
    # Step 1: Save Optuna's DataFrame, including pruned trials.
    df = study.trials_dataframe().rename(columns={"user_attrs_chrf": "chrf", "user_attrs_loss": "loss"})
    df.to_csv(output_dir / "results.csv", index=False)

    # Step 2: Map completed trials to the validation metrics used for selection.
    completed = df.loc[df["state"] == "COMPLETE"].rename(columns={
        "number": "trial", "value": "bleu",
        "params_r": "r", "params_alpha": "alpha", "params_dropout": "dropout",
    })
    logger.info("Completed trials: %d", len(completed))
    columns = ["trial", "r", "alpha", "dropout", "bleu", "chrf"]
    top_configs = select_candidates(completed.reindex(columns=columns).to_dict("records"), limit)

    # Step 3: Export the Pareto shortlist for Stage 2.
    logger.info("Selected %d distinct candidates by Pareto layer", len(top_configs))
    with (output_dir / "top_configs.json").open("x", encoding="utf-8") as file:
        json.dump(top_configs, file, indent=2, allow_nan=False)


# Main workflow

def main() -> None:
    # Step 1: Load the search settings and prepare the experiment.
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    cfg = read_config(ROOT)
    stage = cfg["experiment"]["stage1"]
    check_inputs(cfg, subset_size=stage["train_size"])
    if min(cfg["experiment"]["num_trials"], stage["max_candidates"], stage["eval_steps"]) < 1:
        raise ValueError("Trials, candidate count and evaluation interval must be positive")
    output_dir = experiment_dir(cfg, "exp3_optuna_stage1")
    logger = get_logger(output_dir)
    logger.info("EXPERIMENT 3 - OPTUNA STAGE 1")

    # Step 2: Prepare one fixed training subset and the full validation split.
    train_data, val_data = DataManager(cfg).search_data(stage["train_size"], logger)

    # Step 3: Search the LoRA parameter space with Optuna.
    study = run_study(cfg, train_data, val_data, output_dir, logger)

    # Step 4: Export distinct candidates for Experiment 4.
    save_report(study, output_dir, logger, stage["max_candidates"])


if __name__ == "__main__":
    main()
