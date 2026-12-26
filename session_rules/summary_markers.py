"""Locate compaction boundaries without treating fenced transcript examples as framing."""

import re
from collections.abc import Iterator

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$", re.MULTILINE)


def _closed_fences(text: str) -> Iterator[tuple[int, int]]:
    """An unfinished code sample must not swallow the boundary appended by the writer."""
    opener = ""
    start = 0
    for match in _FENCE.finditer(text):
        run, tail = match.groups()
        if opener:
            if run.startswith(opener) and not tail.strip():
                yield start, match.end()
                opener = ""
        elif run[0] != "`" or "`" not in tail:
            opener, start = run, match.start()


def marker_line_start(text: str, marker: str, *, last: bool = False) -> int | None:
    """Select a line-start marker outside paired backtick or tilde fences."""
    if not marker or marker not in text:
        return None
    fences = _closed_fences(text)
    fence = next(fences, None)
    found = None
    for match in re.finditer("^" + re.escape(marker), text, re.MULTILINE):
        pos = match.start()
        while fence and fence[1] <= pos:
            fence = next(fences, None)
        if not fence or pos < fence[0]:
            if not last:
                return pos
            found = pos
    return found
