import math
from pathlib import Path

import torch

from .config import (
    Config, ModelSettings, PT_FORMAT_VERSION, config_from_pt_data,
    model_config_from_pt_data,
)


CHECKPOINT_PATH = Path("runs/best.pt")
MODEL_PATH = Path("runs/model.pt")


def model_state_dict(data: object) -> dict[str, torch.Tensor]:
    if isinstance(data, dict) and "model_state_dict" in data:
        return data["model_state_dict"]
    if isinstance(data, dict):
        return data
    raise ValueError("The .pt file does not contain a model state_dict")


def save_checkpoint(model, optimizer, scheduler, epoch, best_metric, patience_counter, path, *,
                    consecutive_skipped_updates=0, epoch_progress=None):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "epoch_progress": epoch_progress,
            "best_metric": best_metric,
            "patience_counter": patience_counter,
            "consecutive_skipped_updates": consecutive_skipped_updates,
            "config": model.config.model_dump(mode="json"),
            "format_version": PT_FORMAT_VERSION,
        },
        path,
    )


def load_checkpoint(model, optimizer, scheduler, path) -> tuple[int, float | None, int]:
    return restore_training_checkpoint(model, optimizer, scheduler, path)[:3]


def restore_training_checkpoint(model, optimizer, scheduler, path, *, include_progress=False):
    checkpoint = torch.load(path, map_location=model.device, weights_only=True)
    checkpoint_config = checkpoint.get("config")
    if checkpoint_config is not None:
        saved_model = ModelSettings.model_validate(checkpoint_config.get("model"))
        if saved_model.architecture_dict() != model.config.model.architecture_dict():
            raise ValueError("Checkpoint model configuration does not match the current config")

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer:
        state = checkpoint["optimizer_state_dict"]
        if checkpoint_config and "levels" not in checkpoint_config.get("model", {}):
            # Old YAML could register attention modules in any order. Adam slots
            # are positional, while model weights have names. Align the original
            # training groups to the new shallow-to-deep registration order.
            named = dict(model.named_parameters())
            names_by_id = {id(p): name for name, p in named.items()}
            saved_order = {name: i for i, name in enumerate(checkpoint["model_state_dict"])}
            for old, current in zip(state["param_groups"], optimizer.param_groups):
                names = [names_by_id.get(id(p)) for p in current["params"]]
                members = set(names)
                if names == [name for name in named if name in members] and len(old["params"]) == len(names):
                    ids = dict(zip(sorted(names, key=saved_order.__getitem__), old["params"]))
                    old["params"] = [ids[name] for name in names]
        optimizer.load_state_dict(state)
    if scheduler:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    progress = checkpoint.get("epoch_progress")
    best_metric = checkpoint["best_metric"]
    patience_counter = checkpoint["patience_counter"]
    # A previous run could have saved NaN as its initial best score.
    if best_metric is None or not math.isfinite(best_metric):
        best_metric, patience_counter = None, 0
    state = (
        checkpoint["epoch"] if progress else checkpoint["epoch"] + 1,
        best_metric,
        patience_counter,
        checkpoint.get("consecutive_skipped_updates", 0),
    )
    return (*state, progress) if include_progress else state


def save_weights(model, path: Path):
    torch.save(
        {
            "format_version": PT_FORMAT_VERSION,
            "model_config": model.config.model.model_dump(mode="json"),
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def load_model(model, path: Path):
    data = torch.load(path, map_location=model.device, weights_only=True)
    saved_model = model_config_from_pt_data(data)
    if saved_model is not None:
        # These options can change for fine-tuning without changing the saved weights.
        runtime_options = {
            "pixel_correlation": {"compute_maps"},
            "levels": {"__all__": {
                "drawing": {"transformer": {"dropout"}}, "hatch": {"transformer": {"dropout"}},
                "matching": {"cross_attention": {"dropout"}},
            }},
        }
        if saved_model.architecture_dict(exclude=runtime_options) != model.config.model.architecture_dict(
            exclude=runtime_options
        ):
            raise ValueError("Weights model configuration does not match the current model")
    model.load_state_dict(model._get_model_state_dict(data))


def convert_checkpoint_to_model(
    checkpoint_path: Path,
    model_path: Path,
) -> None:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"File {checkpoint_path} is not a checkpoint in the expected format"
        )

    config = config_from_pt_data(checkpoint)
    if config is None:
        config = Config()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": PT_FORMAT_VERSION,
            "model_config": config.model.model_dump(mode="json"),
            "model_state_dict": checkpoint["model_state_dict"],
        },
        model_path,
    )
    print(f"Model saved: {model_path}")


if __name__ == "__main__":
    convert_checkpoint_to_model(CHECKPOINT_PATH, MODEL_PATH)
