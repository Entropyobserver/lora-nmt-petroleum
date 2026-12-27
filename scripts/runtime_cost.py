"""Measure training and evaluation costs on one device.

Input: an optional model, phase boundaries and run details.
Output: wall time, peak GPU memory allocated by PyTorch and optional parameter counts.
These measurements do not include GPU utilization, energy use or billing.
"""

import json
import os
import tempfile
import time
from pathlib import Path


def count_parameters(model):
    """Count trainable and total parameters before timing starts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def start_cost(model=None):
    """Start one phase. Only the training phase needs model parameter counts."""
    import torch

    # Step 1: Read stored weights before timing. AMP does not tell us their dtype.
    state = {"device": "cpu", "gpu_name": None}
    if model is not None:
        state["trainable_parameters"], state["total_parameters"] = count_parameters(model)
        # A prefix or adapter can have a different dtype from the backbone embeddings.
        embedding = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else model
        state["backbone_dtype"] = str(embedding.weight.dtype)
        state["trainable_dtypes"] = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})

    # Step 2: Finish earlier GPU work before resetting the peak for this phase.
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        state.update(device="cuda", gpu_name=torch.cuda.get_device_name())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    state["started"] = time.perf_counter()
    return state


def elapsed(state):
    """Wait for queued GPU operations before reading the wall clock."""
    import torch

    if state["device"] == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - state["started"]


def finish_cost(state, path, *, scope, time_key, status="completed", **details):
    """Save one completed or pruned phase without replacing an earlier result."""
    import torch

    # Step 1: Stop the timer before writing the cost report.
    seconds = elapsed(state)
    peak = torch.cuda.max_memory_allocated() / 1024**2 if state["device"] == "cuda" else None

    # Step 2: Store the duration, not the internal clock reading.
    record = {key: value for key, value in state.items() if key != "started"}
    record.update(scope=scope, status=status, peak_allocated_memory_mib=peak, **details)
    record[time_key] = seconds

    # Step 3: Publish complete JSON without overwriting another job's result.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        report = Path(tmp) / path.name
        report.write_text(body, encoding="utf-8")
        if os.name == "nt":
            report.rename(path)
        else:
            # Unix rename can overwrite an existing file; a hard link cannot.
            os.link(report, path)
    return record


def log_cost(logger, cost):
    """Print the phase just saved, without starting a second timer."""
    # Step 1: Show the device and peak memory for this phase.
    device = cost["gpu_name"] or "CPU"
    peak = cost["peak_allocated_memory_mib"]
    memory = f"{peak:,.1f} MiB" if peak is not None else "N/A"

    # Step 2: Report test time and translation throughput.
    if "evaluation_wall_seconds" in cost:
        seconds = cost["evaluation_wall_seconds"]
        count = cost["sample_count"]
        rate = f"{count / seconds:.2f} samples/s" if seconds > 0 else "N/A"
        phase = "Test evaluation"
        if cost["scope"].endswith("_prediction_save"):
            phase += " + prediction save"
        logger.info(
            "%s | seed=%s | %s | %.2f s | %s | peak GPU memory: %s",
            phase, cost["seed"], device, seconds, rate, memory,
        )
        return

    # Step 3: Separate pruned trials from completed training and model export.
    seconds = cost["training_wall_seconds"]
    if cost["status"] == "pruned":
        timing = f"Pruned at step {cost['steps']} after {seconds:.2f} s"
    else:
        timing = f"Training + validation: {cost['train_validation_seconds']:.2f} s"
        if cost["final_export"]:
            timing += f" | including final save: {seconds:.2f} s"

    # Step 4: Report the share of parameters updated during training.
    trainable = cost["trainable_parameters"]
    total = cost["total_parameters"]
    ratio = f"{trainable / total:.2%}" if total else "N/A"
    logger.info(
        "%s | seed=%s | %s | peak GPU memory: %s | trainable: %s",
        timing, cost["seed"], device, memory, f"{trainable:,}/{total:,} ({ratio})",
    )
