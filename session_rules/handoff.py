"""Text boundaries shared by compaction writers and transcript repair."""

from typing import Any, Optional

# Explicit end boundary: weak models otherwise read quoted headers as fresh
# user input or replay an assistant-role summary as their own output.
_SUMMARY_END_MARKER = "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"

# Merged-into-tail case: prior tail content is kept BEFORE the summary inside
# these delimiters, so the summary prefix is not at content start.
_MERGED_PRIOR_CONTEXT_HEADER = "[PRIOR CONTEXT — for reference only; not a new message]"
_MERGED_SUMMARY_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"

# Prefixes the copy of a still-running request that compaction re-states after the handoff boundary
# (#100818): SUMMARY_PREFIX tells the model to do nothing when no user message follows the summary.
# The copy is its own user row (flagged INFLIGHT_TASK_RESTATEMENT in display_metadata, so a human
# pasting the text is never mistaken for it) or sits right after a carrier's LAST end marker, where
# only the compressor writes. The frame is for the model: transcripts show the request once, as typed.
_INFLIGHT_TASK_REPLAY_HEADER = (
    "[STILL IN PROGRESS — this is the active request, restated after the "
    "compaction boundary because it was not finished yet. Continue it; do not "
    "start over.]"
)


def _part_text(item: Any) -> Optional[str]:
    """Text of a content part: the string itself, a dict's ``text``, else None."""
    return item if isinstance(item, str) else item.get("text") if isinstance(item, dict) else None


def _with_part_text(item: Any, text: str) -> Any:
    """Copy of a content part carrying ``text`` (string parts become the text itself)."""
    return {**item, "text": text} if isinstance(item, dict) else text


def _content_text_for_contains(content: Any) -> str:
    """Return a best-effort text view of message content (for substring checks only)."""
    if isinstance(content, list):
        return "\n".join(t for t in map(_part_text, content) if isinstance(t, str) and t)
    return "" if content is None else content if isinstance(content, str) else str(content)


def quote_handoff_markers(content: Any) -> Any:
    """Keep a nested transcript from closing a new handoff or starting a second replay."""
    # A quoted handoff may span several text parts. Only the whole message
    # can open with a live replay frame, not each part independently.
    text = _content_text_for_contains(content)
    if _MERGED_SUMMARY_DELIMITER not in text and _SUMMARY_END_MARKER not in text:
        return content

    def quoted(text: str, first: bool) -> str:
        lead = _INFLIGHT_TASK_REPLAY_HEADER if first and text.startswith(_INFLIGHT_TASK_REPLAY_HEADER) else ""
        body = text[len(lead):]
        for marker in (_MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, _INFLIGHT_TASK_REPLAY_HEADER):
            body = body.replace(marker, marker.replace("[", "(").replace("]", ")").replace("---", "--"))
        return lead + body

    if not isinstance(content, list):
        return quoted(content, True) if isinstance(content, str) else content

    parts = []
    first = True
    for part in content:
        value = _part_text(part)
        if isinstance(value, str) and value.strip():
            part = _with_part_text(part, quoted(value, first))
            first = False
        parts.append(part)
    return parts
