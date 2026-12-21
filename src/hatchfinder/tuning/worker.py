"""A single training process. Its CUDA visibility is set before Python starts."""
import inspect
import math
import os
import sys
import threading
import traceback
from pathlib import Path

import torch
from filelock import FileLock

from ..config import load_config
from ..train import Train
from .files import atomic_path, read_json, write_json


class _TrialTrain(Train):
    @staticmethod
    def _create_output_directory(directory, *, reuse):
        # The coordinator has exclusively reserved this exact directory, including for transfers.
        return directory

    def _save_checkpoint(self, scheduler, epoch, best_metric, patience_counter, path, epoch_progress=None):
        with atomic_path(path) as temporary:
            super()._save_checkpoint(scheduler, epoch, best_metric, patience_counter, temporary, epoch_progress)


def _checkpoint_info(path):
    # mmap was introduced in torch 2.1; older supported versions can read the same files.
    options = {"mmap": True} if "mmap" in inspect.signature(torch.load).parameters else {}
    data = torch.load(path, map_location="cpu", weights_only=True, **options)
    progress = data.get("epoch_progress")
    epoch = data["epoch"] + (progress["batches_completed"] / progress["batch_count"] if progress else 1)
    return epoch, data["best_metric"], data["patience_counter"], progress is None


def run_trial(directory: Path, device: str) -> dict:
    config = load_config(directory / "input.yaml")
    best = directory / "best.pt"
    last = directory / "last.pt"
    observations = directory / "validation.json"
    metrics = read_json(observations) if observations.is_file() else {}

    def observe(epoch, loss):
        if epoch == 0 and "initial_valid_loss" not in metrics:
            metrics["initial_valid_loss"] = loss
        elif epoch > 0 and loss is not None and not metrics.get("validated_after_start"):
            metrics["validated_after_start"] = True
        else:
            return
        write_json(observations, metrics)

    # An intermediate best may be newer than the last completed epoch.
    checkpoints = [(path, _checkpoint_info(path)) for path in (last, best) if path.is_file()]
    finished = False
    if checkpoints:
        path, (epoch, _, patience, end_of_epoch) = max(checkpoints, key=lambda pair: pair[1][0])
        finished = end_of_epoch and (epoch >= config.training.epochs or patience >= config.training.patience)
        config.training.checkpoint_path = path
        config.training.load_model_path = None
        config.training.load_new_model_config = False
    if not finished:
        _TrialTrain(config, output_path=directory, device=device).train(on_validation=observe)
    if not best.is_file() or not metrics.get("validated_after_start"):
        raise ValueError("trial ended without a finite validation result after training started")
    best_epoch, score, _, _ = _checkpoint_info(best)
    if score is None or not math.isfinite(score):
        raise ValueError("best checkpoint has no finite validation loss")
    return {"status": "completed", "initial_valid_loss": metrics.get("initial_valid_loss"),
            "best_valid_loss": score, "best_epoch": best_epoch}


def _watch_parent():
    # The coordinator owns the only write end. Also stops orphaned jobs after a hard parent exit.
    if not os.read(sys.stdin.fileno(), 1):
        os._exit(130)


def main():
    directory = Path(sys.argv[1])
    threading.Thread(target=_watch_parent, daemon=True).start()
    with FileLock(directory / ".worker.lock"):
        result = directory / "result.json"
        if result.exists():
            return
        try:
            outcome = run_trial(directory, sys.argv[2])
        except Exception as error:
            traceback.print_exc()
            outcome = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        write_json(result, outcome)


if __name__ == "__main__":
    main()
