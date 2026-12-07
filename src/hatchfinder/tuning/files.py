import json
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(destination: Path):
    # Each destination has a single writer under the study or trial lock. Reuse an
    # unfinished temporary checkpoint after a hard process exit.
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
