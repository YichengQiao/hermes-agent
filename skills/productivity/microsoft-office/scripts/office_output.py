"""Publish a completed Office file without truncating an existing destination."""
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_output(destination):
    """Stage beside the destination so replacement stays on one filesystem."""
    # Saving through a symlink should still update its target, leaving the link intact.
    target = Path(destination).resolve()
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(f"Cannot write to {target}")
    # Give path-based writers a private directory and let them create the file
    # with the usual umask. Close all handles before replacing it on Windows.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".office-") as tmp:
        staged = Path(tmp) / ("output" + target.suffix)
        yield str(staged)
        with staged.open("r+b") as stream:
            os.fsync(stream.fileno())
        if target.exists():
            shutil.copymode(target, staged)
        os.replace(staged, target)
