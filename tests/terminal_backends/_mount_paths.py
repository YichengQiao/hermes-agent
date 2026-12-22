"""Host directory aliases for mount tests that compare resolved paths."""

import os
from pathlib import Path


def link_directory(link: Path, target: Path | str) -> None:
    """Use an NTFS junction when this Windows account cannot create directory symlinks."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if os.name != "nt" or exc.winerror != 1314:
            raise
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
