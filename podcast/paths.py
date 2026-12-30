"""Workspace paths shared by the command-line tools."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_paper(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        if not path.exists() and path.parent.resolve() == PROJECT_ROOT:
            relocated = PROJECT_ROOT / "papers" / path.name
            if relocated.is_file():
                return relocated
        return path
    for candidate in (path, PROJECT_ROOT / path, PROJECT_ROOT / "papers" / path):
        if candidate.is_file():
            return candidate.resolve()
    return path.resolve()


def find_key_file(value: str) -> Path:
    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()
    if path.is_absolute() and path.parent.resolve() == PROJECT_ROOT:
        path = Path(path.name)
    if len(path.parts) != 1:
        return path.resolve()
    for folder in ("config", ""):
        candidate = PROJECT_ROOT / folder / path
        if candidate.is_file():
            return candidate
    return PROJECT_ROOT / "config" / path


@contextmanager
def lock_episode(directory: Path) -> Iterator[None]:
    """Protect the transcript, audio, and playlist for one episode from overlapping runs."""
    with (directory / ".episode.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise OSError(f"Could not lock the episode folder {directory}. {exc}") from exc
        yield
