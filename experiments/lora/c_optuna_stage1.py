"""Experiment 3: Optuna Stage 1 (candidate search)

Research question:
    Which LoRA settings are worth testing with more data and multiple seeds?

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
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs
from scripts.evaluation.base_evaluator import check_bleu, check_scores, log_scores
from scripts.experiment import dominates, experiment_dir, get_logger, lora_key, read_config, write_json
from scripts.runtime_cost import log_cost


# 1. Experiment design

def build_jobs(cfg: dict):
    """Set up an adaptive search. Optuna chooses each trial after the previous one."""
    import optuna

    # Step 1: Check the search budget and validation interval.
    experiment = cfg["experiment"]
    stage = experiment["stage1"]
    if min(experiment["num_trials"], stage["max_candidates"], stage["eval_steps"]) < 1:
        raise ValueError("Trials, candidate count and evaluation interval must be positive")

    # Step 2: Maximize BLEU with seeded TPE. ASHA starts at the first validation step.
    return optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg["project"]["seed"]),
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=stage["eval_steps"], reduction_factor=2),
        study_name="nllb_lora_stage1",
    )


# 2. Model training and validation

def train_and_evaluate(cfg: dict, study, output_dir: Path, logger) -> None:
    """Search one fixed subset. Pruned trials count toward the trial budget."""
    import optuna
    from transformers import TrainerCallback
    from scripts.model.lora_trainer import LoRATrainer, lora_settings

    # Step 1: Use the same training pairs, seed and full validation split for every trial.
    stage = cfg["experiment"]["stage1"]
    seed = cfg["project"]["seed"]
    train_data, val_data = DataManager(cfg).search_data(stage["train_size"], logger)

    # Step 2: Report only intermediate validation scores to ASHA.
    class PruningCallback(TrainerCallback):
        def __init__(self, trial):
            self.trial = trial

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if 0 < state.global_step < state.max_steps:
                bleu = metrics["eval_bleu"]
                check_bleu(bleu)
                self.trial.report(bleu, step=state.global_step)
                if self.trial.should_prune():
                    raise optuna.TrialPruned(f"Stopped at step {state.global_step}")

    def objective(trial):
        # Step 3: Ask Optuna for one configuration and reserve its trial folder.
        params = {
            "r": trial.suggest_categorical("r", stage.get("r", [8, 16, 32])),
            "alpha": trial.suggest_categorical("alpha", stage.get("alpha", [16, 32, 64])),
            "dropout": trial.suggest_float(
                "dropout", stage.get("dropout_min", 0.0), stage.get("dropout_max", 0.2),
                step=stage.get("dropout_step", 0.05),
            ),
        }
        logger.info("Trial %d: %s", trial.number, params)
        trial_dir = output_dir / f"trial_{trial.number}"
        trial_dir.mkdir(parents=True, exist_ok=False)

        # Step 4: Start from the backbone. ASHA replaces ordinary early stopping.
        trainer = LoRATrainer.from_config(cfg)
        settings = lora_settings(cfg, trial_dir, seed, **params)
        settings.update(
            epochs=stage.get("epochs", settings["epochs"]),
            eval_strategy=stage["eval_strategy"], eval_steps=stage["eval_steps"],
            save_strategy=stage["save_strategy"], save_final_model=False,
            early_stopping_patience=0, pruning_callback=PruningCallback(trial),
        )
        result = trainer.train(train_data, val_data, settings, logger=logger)
        log_cost(logger, result["cost"])

        # Step 5: Keep chrF for candidate selection, but return only BLEU to Optuna.
        scores = {key: result[key] for key in ("bleu", "chrf", "chrf_pp", "loss")}
        log_scores(logger, "val", scores)
        write_json(trial_dir / "result.json", {"trial": trial.number, "params": params, **scores})
        for key in ("chrf", "chrf_pp", "loss"):
            trial.set_user_attr(key, float(scores[key]))
        return scores["bleu"]

    num_trials = cfg["experiment"]["num_trials"]
    logger.info("Trials=%s, Pruner=SuccessiveHalving", num_trials)
    study.optimize(objective, n_trials=num_trials, show_progress_bar=True)


# 3. Statistical analysis

def summarize_results(study, output_dir: Path, logger, limit: int) -> None:
    """Average repeated trials and select distinct candidates by Pareto layer."""
    # Step 1: Keep pruned trials in the history, but exclude them from selection.
    df = study.trials_dataframe().rename(columns={
        "user_attrs_chrf": "chrf", "user_attrs_chrf_pp": "chrf_pp", "user_attrs_loss": "loss",
    })
    df.to_csv(output_dir / "results.csv", index=False)
    completed = df.loc[df["state"] == "COMPLETE"].rename(columns={
        "number": "trial", "value": "bleu",
        "params_r": "r", "params_alpha": "alpha", "params_dropout": "dropout",
    })
    logger.info("Completed trials: %d", len(completed))

    # Step 2: Pool repeated configurations before comparing their average scores.
    groups = defaultdict(list)
    columns = ["trial", "r", "alpha", "dropout", "bleu", "chrf"]
    if "chrf_pp" in completed:
        columns.append("chrf_pp")
    for row in completed.reindex(columns=columns).to_dict("records"):
        check_scores(row)
        groups[lora_key(row)].append(row)
    if not groups or limit < 1:
        raise ValueError("No candidates available")

    # chrF++ is descriptive only. The Pareto pair and tie-breaks stay unchanged.
    scores = {}
    for key, group in groups.items():
        scores[key] = mean(r["bleu"] for r in group), mean(r["chrf"] for r in group)

    # Step 3: Take one Pareto layer at a time until the shortlist is full.
    chosen = []
    layer = 1
    while scores and len(chosen) < limit:
        front = [key for key, pair in scores.items()
                 if not any(dominates(other, pair) for other in scores.values())]
        # Within a layer prefer BLEU, then chrF, then the configuration key.
        front.sort(key=lambda k: (-scores[k][0], -scores[k][1], k))
        for key in front[:limit - len(chosen)]:
            bleu, chrf = scores.pop(key)
            candidate = dict(r=key[0], alpha=key[1], dropout=key[2], bleu=bleu, chrf=chrf,
                             pareto_layer=layer, trials=[row["trial"] for row in groups[key]])
            if "chrf_pp" in completed:
                candidate["chrf_pp"] = mean(row["chrf_pp"] for row in groups[key])
            chosen.append(candidate)
        layer += 1

    # Step 4: Pass the shortlist to Experiment 4 without declaring a winner.
    logger.info("Selected %d distinct candidates by Pareto layer", len(chosen))
    write_json(output_dir / "top_configs.json", chosen, mode="x", allow_nan=False)


# 4. Main workflow

def main() -> None:
    # Step 1: Check inputs without opening the test split.
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    cfg = read_config(ROOT)
    stage = cfg["experiment"]["stage1"]
    check_inputs(cfg, subset_size=stage["train_size"])

    # Step 2: Prepare the search and a new output directory.
    study = build_jobs(cfg)
    output_dir = experiment_dir(cfg, "exp3_optuna_stage1")
    logger = get_logger(output_dir)
    logger.info("EXPERIMENT 3 - OPTUNA STAGE 1")

    # Step 3: Run the adaptive search.
    train_and_evaluate(cfg, study, output_dir, logger)

    # Step 4: Export the candidates for Stage 2.
    summarize_results(study, output_dir, logger, stage["max_candidates"])


if __name__ == "__main__":
    main()
