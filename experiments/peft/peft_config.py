"""PEFT settings and two-by-two parameter grids.

Input:
    Shared data and model settings plus the PEFT section of config.yaml.
Output:
    Job dictionaries in array order and separate paths for runs and reports.
"""

from decimal import Decimal
from itertools import product
from math import isfinite
from pathlib import Path
from typing import NamedTuple

from scripts.experiment import read_config as read_shared_config, run_root
from scripts.evaluation.terminology_metrics import SCORING_VERSIONS


ROOT = Path(__file__).resolve().parents[2]
BASELINES = "exp00_anchor_baselines"
GRID = "exp01_diagnostic_grid"
M2M = "exp02_m2m_lora_robustness"
OPUS = "exp03_opus_lora_robustness"


class Backbone(NamedTuple):
    folder: str
    config_key: str
    label: str
    plan: str


BACKBONES = {
    "nllb": Backbone(GRID, "model", "nllb_600m", "diagnostic_jobs.json"),
    "m2m100": Backbone(M2M, "m2m", "m2m100_418m", "m2m_lora_jobs.json"),
    "opus": Backbone(OPUS, "opus", "opus_mt_en_gmq", "opus_lora_jobs.json"),
}
BY_FOLDER = {model.folder: model for model in BACKBONES.values()}
# Append new methods to preserve the original array indices.
ALL_METHODS = ("lora", "prefix", "ia3", "bitfit", "adapter")
DOMAIN_METRICS = ("term_recall", "term_precision", "term_f1", "number_preservation")
PRIMARY_METRICS = ("bleu", "chrf", *DOMAIN_METRICS)


def robustness_config(cfg, folder):
    """Keep the original data, generation settings and training schedule."""
    key = BY_FOLDER[folder].config_key
    return dict(cfg, model={**cfg["model"], **cfg[key]})


def read_config():
    """Use the shared splits and decoding settings, but not the LoRA schedule."""
    # Step 1: Keep the same NPD files for both studies.
    shared = read_shared_config(ROOT)
    study = shared["peft"]
    scoring = study.get("scoring", "legacy")
    reference = study.get("validation_reference", "decoded")
    if scoring not in SCORING_VERSIONS or reference not in ("raw", "decoded"):
        raise ValueError("Expected scoring legacy/v2 and validation_reference raw/decoded")
    # Step 2: Check the configured path before Pelle can redirect it to a copy of NPD.
    data = shared["data"]
    root = ROOT / shared["paths"]["data_dir"]
    evaluation = {"equinor": study["equinor_test"], "glossary": study["glossary"]}
    npd = {(root / data[key]).resolve() for key in ("train", "val", "test")}
    if (root / evaluation["equinor"]).resolve() in npd:
        raise ValueError("Equinor is an external test set, not an NPD split")

    # Step 3: Keep private inputs together and check the actual file, including symlinks.
    if (ROOT / "REVISION").is_file():
        for folder in ("nmt-data", "mt_oil_no_peft/data"):
            paths = {k: ROOT.parent / folder / Path(v).relative_to("data") for k, v in evaluation.items()}
            if all(p.is_file() and p.stat().st_size for p in paths.values()):
                if paths["equinor"].resolve() in npd:
                    raise ValueError("Equinor is an external test set, not an NPD split")
                evaluation = {k: str(p) for k, p in paths.items()}
                break
    if study["baselines"]["full_ft"]["fp16"] is not False:
        raise ValueError("The full fine-tuning baseline requires FP32")

    cfg = {
        "study": "peft",
        "project": shared["project"],
        "scoring": scoring,
        "validation_reference": reference,
        "model": shared["model"],
        "m2m": study["m2m"],
        "opus": study["opus"],
        "generation": shared["generation"],
        "data": data,
        "evaluation": evaluation,
        "paths": dict(shared["paths"], output_dir=study["output_dir"]),
        "training": study["training"],
        "methods": study["methods"],
        "baselines": study["baselines"],
        "experiment": {"train_size": study["train_size"], "seeds": study["seeds"]},
    }
    return cfg


def backbone_option(parser):
    """Keep the original M2M100 summary command as an alias."""
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--backbone", choices=[*BACKBONES, "all"], default="nllb")
    models.add_argument("--m2m", action="store_const", const="m2m100", dest="backbone",
                        help="Alias for --backbone m2m100")


def selected_backbones(name):
    return list(BACKBONES) if name == "all" else [name]


def study_paths(cfg, archive):
    """Return the input and report roots. Archived jobs are never report destinations."""
    run = run_root(cfg)
    if archive:
        return ROOT / "outputs" / "peft", run / "archive_review"
    return run, run / "summaries"


def report_paths(cfg, archive, scoring=None, statistics=None, version=None):
    """Keep each summary and its downstream analyses together, without copying jobs."""
    source, reports = study_paths(cfg, archive)
    scoring = scoring or ("legacy" if archive else cfg["scoring"])
    if scoring != "legacy":
        reports /= scoring
    if statistics == "paired":
        reports /= "paired"
    if version is not None:
        reports /= f"report_{version}"
    return source, reports, scoring


def report_options(parser):
    """Keep statistical inference independent of the terminology protocol."""
    backbone_option(parser)
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--scoring", choices=SCORING_VERSIONS)
    parser.add_argument("--statistics", choices=("legacy", "paired"))
    parser.add_argument("--report-version", type=int, help="Use a numbered Step E report and its analyses")
    parser.add_argument("--strict", action="store_true", help="Require a complete study")
    args = parser.parse_args()
    if args.report_version is not None and args.report_version < 1:
        parser.error("--report-version must be positive")
    if not args.statistics:
        args.statistics = "legacy" if args.archive else "paired"
    if args.backbone == "all" and (args.archive or args.statistics != "paired"):
        parser.error("Joint analysis requires verified, non-archive paired reports")
    return args


def method_axes(method, settings):
    """Build (ID, displayed value, training arguments) from one method's settings."""
    # A larger reduction factor means a smaller adapter.
    for key in ("r", "alpha", "num_virtual_tokens", "reduction_factor", "lr"):
        if key not in settings:
            continue
        fixed = method == "lora" and key == "lr"
        values = [settings[key]] if fixed else settings[key]
        if not isinstance(values, list) or not fixed and (len(values) != 2 or values[0] == values[1]):
            raise ValueError(f"{method} requires two distinct settings for {key}")
        types = (int, float) if key == "lr" else (int,)
        if any(type(x) not in types or not isfinite(x) or x <= 0 for x in values):
            raise ValueError(f"Invalid {method} {key}: {values}")
        if not fixed and (values[0] > values[1]) != (key == "reduction_factor"):
            raise ValueError(f"Expected low then high settings for {method} {key}")

    # Step 1: LoRA varies rank and alpha at a fixed learning rate.
    if method == "lora":
        capacity = [
            (f"r{r}", f"r={r}", dict(r=r, dropout=settings["dropout"], learning_rate=settings["lr"],
                                     target_modules=settings["target_modules"]))
            for r in settings["r"]
        ]
        magnitude = [(f"alpha{a}", f"alpha={a}", {"alpha": a}) for a in settings["alpha"]]
        return "rank r", capacity, magnitude

    # Step 2: Other methods vary capacity and learning rate.
    if method == "prefix":
        axis = "prefix length"
        capacity = [(f"tokens{n}", f"{n} virtual tokens", {"num_virtual_tokens": n})
                    for n in settings["num_virtual_tokens"]]
    elif method == "ia3":
        axis = "adapted modules"
        capacity = [
            ("attn", "attention only", settings["attn"]),
            ("attn_ffn", "attention + FFN", settings["attn_ffn"]),
        ]
    elif method == "bitfit":
        axis = "trainable biases"
        if settings["bias_scope"] != ["attention", "all"]:
            raise ValueError("BitFit requires attention then all biases")
        capacity = [(f"bias_{scope}", f"{scope} biases", {"bias_scope": scope})
                    for scope in settings["bias_scope"]]
    elif method == "adapter":
        axis = "bottleneck size"
        capacity = [(f"rf{n}", f"reduction_factor={n}",
                     {"reduction_factor": n, "adapter_type": settings["adapter_type"]})
                    for n in settings["reduction_factor"]]
    else:
        raise ValueError(f"Unknown method: {method}")
    # Step 3: Preserve archived IDs such as tokens10_lr1e-4.
    magnitude = []
    for lr in settings["lr"]:
        label = format(Decimal(str(lr)).normalize(), "e")
        magnitude.append((f"lr{label}", label, {"learning_rate": lr}))
    return axis, capacity, magnitude


def diagnostic_jobs(seeds, methods=ALL_METHODS, *, grids=None):
    """Preserve the original array order: method, capacity, magnitude, seed."""
    if grids is None:
        grids = read_config()["methods"]
    if not len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct, non-empty training seeds")
    levels = ("low", "high")
    jobs = []
    for method in methods:
        # Step 1: Verify the two axes before assigning array indices.
        axis, capacity, magnitude = method_axes(method, grids[method])
        for choices in (capacity, magnitude):
            if len(choices) != 2 or choices[0][2] == choices[1][2]:
                raise ValueError(f"{method} requires two distinct settings per axis")

        # Step 2: Keep all seeds for one configuration next to each other.
        for i, j, seed in product(range(2), range(2), seeds):
            cap_id, cap_value, cap_params = capacity[i]
            mag_id, mag_value, mag_params = magnitude[j]
            jobs.append({
                "method": method,
                "config_id": f"{cap_id}_{mag_id}",
                "capacity_axis": axis,
                "capacity_level": levels[i],
                "capacity_value": cap_value,
                "magnitude_axis": "alpha" if method == "lora" else "learning rate",
                "magnitude_proxy_type": "architectural" if method == "lora" else "optimization",
                "magnitude_level": levels[j],
                "magnitude_value": mag_value,
                "parameters": {**cap_params, **mag_params},
                "seed": seed,
            })
    return jobs
