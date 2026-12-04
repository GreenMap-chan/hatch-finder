from collections.abc import Callable
from fractions import Fraction

from torch import nn


class FreezeSchedule:
    """Temporarily freeze named submodules, with the most specific rule winning."""

    def __init__(self, model: nn.Module, durations: dict[str, float]):
        modules = dict(model.named_modules())
        self.rules: dict[str, tuple[nn.Module, Fraction]] = {}
        self.parameter_owners: dict[nn.Parameter, str] = {}
        self.frozen: set[str] | None = None

        # Visit parents first. A child rule takes ownership of its parameters,
        # including when its duration is zero.
        for name in sorted(durations, key=lambda path: path.count(".")):
            if not name or name not in modules:
                raise ValueError(f"training.freeze_epochs: unknown module {name!r} in this model")
            module = modules[name]
            parameters = [p for p in module.parameters() if p.requires_grad]
            if not parameters:
                raise ValueError(f"training.freeze_epochs: module {name!r} has no trainable parameters")
            self.rules[name] = module, Fraction(str(durations[name]))
            self.parameter_owners.update((p, name) for p in parameters)

        self.has_unscheduled_weights = any(
            p.requires_grad and p not in self.parameter_owners for p in model.parameters()
        )

    def update(self, epoch: int, batch_index: int, batch_count: int, log: Callable[[str], None]) -> None:
        progress = epoch + Fraction(batch_index, batch_count)
        frozen = {name for name, (_, until) in self.rules.items() if progress < until}
        if frozen == self.frozen:
            return
        if not self.has_unscheduled_weights and all(name in frozen for name in self.parameter_owners.values()):
            raise ValueError("training.freeze_epochs freezes all model parameters at this training position")

        changed = self.rules.keys() if self.frozen is None else self.frozen ^ frozen
        for parameter, name in self.parameter_owners.items():
            if name in changed:
                parameter.requires_grad_(name not in frozen)
                if name in frozen:
                    parameter.grad = None

        self.frozen = frozen
        self.restore_training_modes()
        for name in self.rules:
            if name in changed:
                status = "frozen" if name in frozen else "trainable"
                log(f"Epoch {epoch + 1}, batch {batch_index + 1}/{batch_count} | {name}: {status}")

    def restore_training_modes(self) -> None:
        if self.frozen is not None:
            # train() is recursive, so reapply child exceptions after their parent.
            for name, (module, _) in self.rules.items():
                module.train(name not in self.frozen)
