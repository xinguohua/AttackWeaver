"""Publish related output files together without replacing previous runs."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _check_destination(path):
    if path.is_symlink() or (
        path.exists() and (not path.is_dir() or any(path.iterdir()))
    ):
        raise FileExistsError(
            f"Refusing to overwrite {path}. Choose a new or empty output directory."
        )


@contextmanager
def staged_directory(destination):
    """Write next to the destination and publish only after all writes succeed."""
    target = Path(destination)
    _check_destination(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".attackweaver-") as temp:
        work = Path(temp)
        yield work
        # Another run may have finished while this one was computing.
        _check_destination(target)
        if os.name == "nt" and target.is_dir():
            # Windows rename requires an absent target. rmdir only removes empty dirs.
            target.rmdir()
        work.rename(target)
