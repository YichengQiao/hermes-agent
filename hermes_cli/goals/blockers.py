"""Which prerequisite paused a goal, shared by the judge and the reply/check loop."""

from __future__ import annotations

NEEDS_USER_PAUSE_PREFIX = "waiting on you: "
EXTERNAL_PAUSE_PREFIX = "waiting for evidence: "
CHECKABLE_PAUSES = (NEEDS_USER_PAUSE_PREFIX, EXTERNAL_PAUSE_PREFIX)
NEEDS_USER_HINT = "waiting on you — resumes when you reply that it is done, or /goal resume"

JUDGE_BLOCKER_POLICY = (
    "NEEDS_USER — the user must answer, decide, give permission or provide input. "
    "Use this for ANY approval or stop condition, mixed blockers, or an uncertain blocker type.\n"
    "NEEDS_EXTERNAL — the only blocker is a change the agent can independently "
    "verify with a read-only tool (e.g. a sign-in or missing file). Never use "
    "for a decision, permission or consent. Describe the check in the reason.\n"
    "Identify who owns the outstanding action. If another agent is doing a check "
    "and the only dependency is its observable result in a shared record, use "
    "NEEDS_EXTERNAL and name the agent and record to check. A question about "
    "goal status or Resume does not transfer ownership or grant permission.\n"
)


def pending_verdict(last_verdict: str | None) -> str:
    return "needs_external" if last_verdict == "needs_external" else "needs_user"


def restored_reason(data: dict) -> str | None:
    """Old external pauses shared the user prefix. Never infer ownership from free text or a timer."""
    reason = data.get("paused_reason")
    if (data.get("status") == "paused" and data.get("last_verdict") == "needs_external"
            and isinstance(reason, str) and reason.startswith(NEEDS_USER_PAUSE_PREFIX)):
        return EXTERNAL_PAUSE_PREFIX + reason.removeprefix(NEEDS_USER_PAUSE_PREFIX)
    return reason


def blocker_text(reason: str | None) -> str:
    """Both checked pause prefixes end in ': '. Preserve any separators inside the evidence."""
    return (reason or "").partition(": ")[2]


def pause_details(verdict: str, reason: str) -> tuple[str, str]:
    if verdict == "needs_external":
        # Idle verification isn't available on every surface.
        return EXTERNAL_PAUSE_PREFIX + reason, f"⏸ Goal waiting for evidence — {reason}"
    return NEEDS_USER_PAUSE_PREFIX + reason, (
        f"⏸ Goal waiting on you — paused: {reason} Reply once it's done and I'll check and resume, "
        "or /goal resume."
    )
