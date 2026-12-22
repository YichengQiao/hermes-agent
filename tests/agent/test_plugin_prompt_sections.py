from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import textwrap

from agent.system_prompt import build_system_prompt, invalidate_system_prompt
from hermes_cli import plugins
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from run_agent import AIAgent


def _real_agent(*, session_id: str = "plugin-section-test") -> AIAgent:
    return AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        provider="openrouter",
        platform="cli",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        session_id=session_id,
    )


def _install_test_section(manager: PluginManager, content) -> None:
    manager._discovered = True
    ctx = PluginContext(
        PluginManifest(name="example-plugin", key="example-plugin", source="user"),
        manager,
    )
    ctx.register_system_prompt_section(
        "example.rules",
        content,
        position="after_memory",
        max_chars=1000,
    )


def test_real_aiagent_freezes_section_within_life_and_rerenders_on_invalidate(monkeypatch):
    # Pin the workspace snapshot: build_coding_workspace_block shells out to
    # live `git status`/`git log` on every build, and a git call failing or
    # timing out under test-suite contention makes the two builds differ in
    # the Branch/Recent-commits lines — a flake unrelated to what this test
    # asserts (plugin sections). Byte-stability of the REAL workspace block
    # is coding_context's contract, covered by its own tests.
    monkeypatch.setattr(
        "agent.coding_context.build_coding_workspace_block",
        lambda cwd=None: "Workspace (snapshot at session start):\n- Root: /pinned",
    )
    calls = []

    def section(session_info):
        calls.append(dict(session_info))
        return f"rules render {len(calls)}"

    manager = PluginManager()
    _install_test_section(manager, section)
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    agent = _real_agent()

    first = build_system_prompt(agent)
    # Within a prompt's life the frozen section is reused: a second build
    # WITHOUT invalidation must not re-run plugin code.
    again = build_system_prompt(agent)
    assert again == first
    assert len(calls) == 1

    # invalidate_system_prompt is the compaction/rebuild boundary (#98426):
    # plugin sections re-render there like every other prompt block, so a
    # long-lived session's plugin context converges instead of freezing at
    # its birth bytes.
    invalidate_system_prompt(agent)
    rebuilt = build_system_prompt(agent)

    assert len(calls) == 2
    assert "rules render 2" in rebuilt
    assert "rules render 1" not in rebuilt
    assert calls[0]["session_id"] == agent.session_id
    assert calls[1]["session_id"] == agent.session_id
    assert "## Plugin Context: example.rules" in rebuilt
    assert rebuilt.index("## Plugin Context: example.rules") < rebuilt.index("Conversation started:")
    assert "example.rules" not in agent._cached_system_prompt_static


def test_restore_accepts_legacy_memory_and_ignores_quoted_identity_blocks():
    from agent import system_prompt as prompts

    from hermes_cli.plugins_dispatch import format_system_prompt_section

    quoted = format_system_prompt_section("nested", "example")
    block = plugins.format_system_prompt_sections([
        plugins.RenderedPluginSystemPromptSection(
            id="guide", content=quoted, position="after_memory", plugin="example"),
    ])
    legacy = "Memory\n\n" + block + "\n\nConversation started: Monday"
    restored = prompts._restore_plugin_prompt_sections(legacy)
    assert [(s.id, s.content, s.position) for s in restored] == [("guide", quoted, "after_memory")]

    help_text = prompts.HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS
    project = f"Identity\n\n{help_text}\n\nProject docs\n\n{block}\n\n{help_text}"
    assert prompts._restore_plugin_prompt_sections(project) == ()
    assert prompts._restore_plugin_prompt_sections(legacy.replace(f"chars:{len(quoted)}", "chars:2")) == ()


def test_plugin_start_follows_the_branch_across_rotation_and_resume(tmp_path):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from agent.system_prompt import _plugin_session_info
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "parent", "cli")
        seed_session(db, "branch", "cli", parent_session_id="parent", end_reason="compression")
        seed_session(db, "20260601_103000_rotated", "cli", parent_session_id="branch")
        expected = datetime.fromtimestamp(db.sessions.get("branch").started_at, UTC).isoformat()
        for sid, year in (("branch", 2025), ("20260601_103000_rotated", 2026), ("branch", 2027)):
            agent = SimpleNamespace(session_id=sid, session_start=datetime(year, 1, 1),
                                    persistence=db, _session_db=db)
            info = _plugin_session_info(agent)
            assert info["conversation_id"] == "branch"
            assert info["session_started_at"] == expected
    finally:
        db.close()


def test_identity_section_is_frozen_between_identity_and_help(monkeypatch):
    from datetime import UTC, datetime

    from agent import system_prompt as prompts

    manager = PluginManager()
    manager._discovered = True
    ctx = PluginContext(PluginManifest(name="orientation", key="orientation", source="user"), manager)
    calls = []
    ctx.register_system_prompt_section(
        "orientation.daily", lambda info: calls.append(info["session_started_at"]) or "daily notes",
        position="after_identity",
    )
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    monkeypatch.setattr(prompts._pb, "load_soul_md", lambda ctx_len, home_override: "My persona")
    agent = _real_agent(session_id="20260214_163500_chat")
    agent.load_soul_identity = True
    first = build_system_prompt(agent)
    assert first.startswith("My persona\n\n" + plugins.PLUGIN_SECTIONS_START)
    assert first.index("daily notes") < first.index("For help with Hermes Agent")
    assert calls == [datetime(2026, 2, 14, 16, 35).astimezone(UTC).isoformat()]
    assert prompts._restore_plugin_prompt_sections(first)[0].position == "after_identity"
    invalidate_system_prompt(agent)
    build_system_prompt(agent)
    assert calls == [calls[0], calls[0]]


def test_fresh_process_resume_restores_identical_full_prompt_without_callback(tmp_path):
    """The existing persisted full prompt is the only resume state required."""
    db_path = tmp_path / "state.db"
    calls_path = tmp_path / "calls.txt"
    child = textwrap.dedent(
        """
        import base64
        import json
        import os
        from pathlib import Path

        from agent.conversation_loop import _restore_or_build_system_prompt
        from agent.system_prompt import build_system_prompt, invalidate_system_prompt
        from hermes_cli import plugins
        from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope
        from run_agent import AIAgent

        db = open_persistence(profile_scope(home=Path(os.environ["TEST_DB"]).parent))
        session_id = "resume-plugin-section"
        db.sessions.create(NewSession(session_id=session_id, source="cli", model="test/model"))
        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            provider="openrouter",
            platform="cli",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            session_id=session_id,
            persistence=db,
        )

        manager = PluginManager()
        manager._discovered = True
        ctx = PluginContext(
            PluginManifest(name="example-plugin", key="example-plugin", source="user"),
            manager,
        )
        calls_path = Path(os.environ["TEST_CALLS"])
        def render(_session_info):
            count = int(calls_path.read_text() or "0") if calls_path.exists() else 0
            calls_path.write_text(str(count + 1))
            return "original bytes" if os.environ["TEST_PHASE"] == "first" else "CHANGED"
        ctx.register_system_prompt_section("example.rules", render, position="after_identity")
        ctx.register_system_prompt_section("example.late", "after memory")
        agent._use_prompt_caching = True
        plugins._plugin_manager = manager

        history = [] if os.environ["TEST_PHASE"] == "first" else [
            {"role": "user", "content": "already persisted"}
        ]
        _restore_or_build_system_prompt(agent, None, history)
        restored = agent._cached_system_prompt
        snapshot = {s.id: s.position for s in agent._plugin_system_prompt_sections_snapshot}
        assert snapshot == {"example.rules": "after_identity", "example.late": "after_memory"}, snapshot
        static = agent._cached_system_prompt_static
        assert static and restored.startswith(static)
        assert "original bytes" in static and "example.late" not in static
        calls_after_restore = int(calls_path.read_text())
        rebuilt_equal = None
        rebuilt_has_changed = None
        calls_after_rebuild = None
        if os.environ["TEST_PHASE"] != "first":
            # invalidate_system_prompt is the compaction boundary (#98426):
            # plugin sections re-render there, so the rebuilt prompt picks
            # up the plugin's CURRENT output — it is EXPECTED to differ
            # from the restored bytes when the plugin's render changed.
            invalidate_system_prompt(agent)
            rebuilt = build_system_prompt(agent)
            rebuilt_equal = rebuilt == restored
            rebuilt_has_changed = "CHANGED" in rebuilt
            calls_after_rebuild = int(calls_path.read_text())
        print(json.dumps({
            "prompt_b64": base64.b64encode(
                restored.encode("utf-8")
            ).decode("ascii"),
            "calls": calls_after_restore,
            "rebuilt_equal": rebuilt_equal,
            "rebuilt_has_changed": rebuilt_has_changed,
            "calls_after_rebuild": calls_after_rebuild,
        }))
        db.close()
        """
    )

    outputs = []
    for phase in ("first", "resume"):
        env = os.environ.copy()
        env.update(
            HERMES_HOME=str(tmp_path / "hermes-home"),
            TEST_DB=str(db_path),
            TEST_CALLS=str(calls_path),
            TEST_PHASE=phase,
        )
        proc = subprocess.run(
            [sys.executable, "-c", child],
            cwd=os.getcwd(),
            env=env,
            text=True,
            capture_output=True,
            timeout=90,
            check=True,
        )
        outputs.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    first_prompt = base64.b64decode(outputs[0]["prompt_b64"])
    resumed_prompt = base64.b64decode(outputs[1]["prompt_b64"])
    if first_prompt != resumed_prompt:
        diff_at = next(
            i for i, (left, right) in enumerate(zip(first_prompt, resumed_prompt))
            if left != right
        )
        raise AssertionError(
            f"prompt bytes differ at {diff_at}: "
            f"first={first_prompt[diff_at - 100:diff_at + 100]!r} "
            f"resumed={resumed_prompt[diff_at - 100:diff_at + 100]!r}"
        )
    assert b"original bytes" in first_prompt
    # RESTORE stays frozen: the resumed prompt is byte-identical, plugin
    # render never ran (calls unchanged). The REBUILD boundary re-renders:
    # the rebuilt prompt carries the plugin's current output and the
    # render ran exactly once more.
    assert b"CHANGED" not in resumed_prompt
    assert outputs[0]["calls"] == outputs[1]["calls"] == 1
    assert outputs[1]["rebuilt_equal"] is False
    assert outputs[1]["rebuilt_has_changed"] is True
    assert outputs[1]["calls_after_rebuild"] == 2
