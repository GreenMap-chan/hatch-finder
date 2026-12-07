"""Run independent training trials on one or more local GPUs."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from filelock import FileLock, Timeout

from .config import save_config
from .tuning.files import atomic_path, read_json, write_json
from .tuning.search import Search, Trial
from .tuning.space import SearchSpace, load_settings, value_key


def _devices(requested):
    if requested == ["cpu"]:
        return {"cpu": ""}
    count = torch.cuda.device_count()
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = mask.split(",") if mask is not None else list(map(str, range(count)))
    if any(index >= min(count, len(visible)) for index in requested):
        raise ValueError(f"requested GPU indices {requested}; this process sees {count} CUDA device(s)")
    return {index: visible[index].strip() for index in requested}


def _signature(settings, space):
    immutable = settings.model_dump(mode="json", include={"algorithm", "parameters", "seed", settings.algorithm})
    # Protect against replacing the pretrained weights or manifests at the same path between runs.
    dataset = Path(space.base["data"]["dataset"])
    inputs = [dataset / split / "manifest.jsonl" for split in ("train", "valid")]
    for name in ("load_model_path", "checkpoint_path"):
        if source := space.base["training"][name]:
            inputs.append(Path(source))
    digests = []
    for path in inputs:
        with path.open("rb") as stream:
            digests.append(hashlib.file_digest(stream, "sha256").hexdigest())
    return hashlib.sha256(value_key([immutable, space.base, digests]).encode()).hexdigest()


def _trial_dir(root: Path, trial: Trial) -> Path:
    return root / "trials" / f"{trial.number:04d}"


def _report(root, space, trials):
    completed = sorted((t for t in trials if t.status == "completed"), key=lambda t: (t.best_valid_loss, t.number))
    ranking = completed + [t for t in trials if t.status != "completed"]
    with atomic_path(root / "results.csv") as temporary, temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial", "status", "device", "initial_valid_loss", "best_valid_loss", "best_epoch",
                         "best_checkpoint", "error", "duplicate_of", *space.parts])
        for t in ranking:
            checkpoint = (_trial_dir(root, t) / "best.pt").relative_to(root) if t.status == "completed" else ""
            params = space.project(t.params)
            writer.writerow([t.number, t.status, t.device, t.initial_valid_loss, t.best_valid_loss,
                             t.best_epoch, checkpoint, t.error, t.duplicate_of,
                             *(json.dumps(params[k]) if k in params else "" for k in space.parts)])
    if completed:
        config = space.config(completed[0].params)
        config.output.directory = config.output.directory or root / "retrain"
        config.output.unique_run_directory = True
        with atomic_path(root / "best_config.yaml") as temporary:
            save_config(config, temporary)


def _open_study(settings, original, space, signature):
    root = settings.output_dir
    state = root / "study.json"
    if state.exists():
        if not settings.resume:
            raise ValueError(f"a study already exists at {root}; use resume: true or a new output_dir")
        saved = read_json(state)
        if saved["signature"] != signature:
            raise ValueError("the tuning algorithm, search settings, base config or source inputs changed; use a new output_dir")
        trials = [Trial(**t) for t in saved["trials"]]
        if settings.max_trials < sum(t.status != "skipped" for t in trials):
            raise ValueError("max_trials is below the number of already reserved trials")
        return trials
    snapshots = {
        "tune.yaml": original,
        "base_config.yaml": yaml.safe_dump(space.base, allow_unicode=True, sort_keys=False).encode("utf-8"),
    }
    for path in root.iterdir():
        if path.name == ".tune.lock":
            continue
        if settings.resume and path.name in {"base_config.yaml.tmp", "tune.yaml.tmp", "study.json.tmp"}:
            continue
        if path.name not in snapshots or not path.is_file() or path.read_bytes() != snapshots[path.name]:
            raise ValueError(f"output_dir already contains unrelated files: {path}")
    for name, content in snapshots.items():
        with atomic_path(root / name) as temporary:
            temporary.write_bytes(content)
    write_json(state, {"signature": signature, "trials": []})
    return []


def _launch(directory, device, mask):
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": mask, "PYTHONUNBUFFERED": "1"}
    command = [sys.executable, "-m", "hatchfinder.tuning.worker", str(directory), "cpu" if device == "cpu" else "cuda"]
    with (directory / "worker.log").open("ab") as log:
        return subprocess.Popen(command, env=environment, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)


def _finish(directory, trial, returncode):
    result = directory / "result.json"
    if result.is_file():
        for key, value in read_json(result).items():
            setattr(trial, key, value)
    else:
        trial.status = "failed"
        trial.error = f"worker exited with code {returncode}; see {directory / 'worker.log'}"
    detail = f"best valid_loss={trial.best_valid_loss:.6g}" if trial.status == "completed" else trial.error
    print(f"Trial {trial.number} {trial.status} on {trial.device}: {detail}", flush=True)


def _recover_reservations(root, space, trials):
    pending = []
    for trial in trials:
        if trial.status in ("running", "pending"):
            directory = _trial_dir(root, trial)
            if (directory / "result.json").is_file():
                _finish(directory, trial, 0)
            else:
                trial.status = "pending"
                pending.append(trial)
    if not pending:
        return
    # A legacy study can have multiple reservations for the same disabled branch.
    # Reuse a completed result first, then prefer resuming an existing checkpoint.
    reserved = {space.key(t.params): t.number for t in trials if t.status == "completed"}

    def has_checkpoint(t):
        folder = _trial_dir(root, t)
        return (folder / "last.pt").is_file() or (folder / "best.pt").is_file()

    for trial in sorted(pending, key=has_checkpoint, reverse=True):
        kept = reserved.setdefault(space.key(trial.params), trial.number)
        if kept != trial.number:
            trial.status, trial.duplicate_of = "skipped", kept
            print(f"Skipping duplicate reservation {trial.number}, using trial {kept}", flush=True)


def _run(settings, original, space, search, devices):
    root = settings.output_dir
    signature = _signature(settings, space)
    trials = _open_study(settings, original, space, signature)
    report_blocked = False

    def persist():
        nonlocal report_blocked
        write_json(root / "study.json", {"signature": signature, "trials": [asdict(t) for t in trials]})
        try:
            _report(root, space, trials)
            report_blocked = False
        except PermissionError as error:
            # A spreadsheet viewer on Windows can lock the CSV while the study is running.
            if not report_blocked:
                print(f"Study saved. Report update deferred until the file is writable: {error}", file=sys.stderr)
            report_blocked = True

    _recover_reservations(root, space, trials)
    persist()
    active = {}
    try:
        while True:
            progress = False
            for device, (trial, process) in list(active.items()):
                code = process.poll()
                if code is not None:
                    process.stdin.close()
                    del active[device]
                    _finish(_trial_dir(root, trial), trial, code)
                    persist()
                    progress = True
            for device, mask in devices.items():
                if device in active:
                    continue
                trial = next((t for t in trials if t.status == "pending"), None)
                if trial is None:
                    if sum(t.status != "skipped" for t in trials) >= settings.max_trials:
                        break
                    point = search.ask(trials)
                    if point is None:
                        break
                    trial = Trial(len(trials), point)
                    trials.append(trial)
                progress = True
                directory = _trial_dir(root, trial)
                directory.mkdir(parents=True, exist_ok=True)
                trial.device, trial.status = device, "running"
                persist()  # Reserve before launching so a crash cannot lose or duplicate this proposal.
                try:
                    config = space.config(trial.params)
                    config.output.directory = directory
                    config.runtime.device = "cpu" if device == "cpu" else "cuda"
                    with atomic_path(directory / "input.yaml") as temporary:
                        save_config(config, temporary)
                    active[device] = (trial, _launch(directory, device, mask))
                    print(f"Trial {trial.number} on {device}: {trial.params}", flush=True)
                except (ValueError, OSError) as error:
                    trial.status, trial.error = "failed", str(error)
                    print(f"Trial {trial.number} failed: {error}", file=sys.stderr, flush=True)
                    persist()
            if not progress:
                if not active:
                    break
                time.sleep(0.25)
    finally:
        for _, process in active.values():
            if process.poll() is None:
                process.terminate()
        for _, process in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdin.close()
    return trials


def tune(config_path: Path | str, *, dry_run: bool = False) -> list[Trial]:
    """Run or resume a study; dry_run validates its inputs without starting workers."""
    settings, original = load_settings(Path(config_path).resolve())
    space = SearchSpace(settings)
    space.config(space.baseline)
    devices = _devices(settings.devices)
    search = Search(settings, space)
    if dry_run:
        print(f"{settings.algorithm}, devices={settings.devices}, max_trials={settings.max_trials}")
        print(f"Baseline: {space.baseline}")
        return []
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Study {settings.output_dir} | {settings.algorithm} | devices {settings.devices}", flush=True)
    try:
        with FileLock(settings.output_dir / ".tune.lock", timeout=0):
            return _run(settings, original, space, search, devices)
    except Timeout as error:
        raise ValueError(f"another tuner owns {settings.output_dir}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="path to tune.yaml")
    parser.add_argument("--dry-run", action="store_true", help="check the search configuration and visible devices")
    args = parser.parse_args()
    try:
        trials = tune(args.config, dry_run=args.dry_run)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(2, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Tuning interrupted. Use resume: true to continue.\n")
    if trials:
        completed = [t for t in trials if t.status == "completed"]
        if not completed:
            parser.exit(1, "No trial completed with a finite validation result. See results.csv.\n")
        winner = min(completed, key=lambda t: t.best_valid_loss)
        print(f"Best trial {winner.number}: valid_loss={winner.best_valid_loss:.8g} at epoch {winner.best_epoch:g}")


if __name__ == "__main__":
    main()
