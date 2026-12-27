"""Compaction recovery pointers (summary footer, demoted-tail stub) name a session_search call that
reaches the compacted rows."""


class TestRecoveryFooterRoleScope:
    """Recovery pointers must include tool output.

    Search defaults to user/assistant rows, so the tool demotion path needs a
    tool-only search while the general footer needs all roles and full result
    hydration.
    """

    def test_recovery_footer_searches_all_roles_with_full_detail(self):
        from agent.context_compressor import _build_recovery_footer

        footer = _build_recovery_footer("sess-123", region_len=10)
        assert (
            "session_search(query='<keywords>', session_id='sess-123', "
            "role_filter='user,assistant,tool', detail='full')"
        ) in footer

    def test_recovery_footer_empty_without_session(self):
        from agent.context_compressor import _build_recovery_footer

        assert _build_recovery_footer("", region_len=10) == ""

    def test_lean_recovery_stub_searches_tool_output_with_full_detail(self):
        from agent.compaction.attempt import _lean_recovery_stub

        stub = _lean_recovery_stub("web_extract", 2500, "sess-123")
        assert (
            "session_search(query=..., session_id='sess-123', role_filter='tool', detail='full')"
        ) in stub


def test_recovery_hints_follow_session_tool_reach_without_losing_archives(tmp_path, monkeypatch):
    from agent.compaction.compaction_display import compaction_summary
    from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
    from run_agent import AIAgent
    from tools.results import PRUNED_SUBDIR

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    agent = AIAgent(api_key="test-key", base_url="http://127.0.0.1:9/v1", model="test/model",
                    session_id="sess-lean", quiet_mode=True, skip_context_files=True,
                    skip_memory=True, skip_background_review=True, enabled_toolsets=["file", "terminal"])
    try:
        compressor = agent.context_compressor
        turns = [{"role": "assistant", "content": "Changed src/main.py"}]
        for i in range(7):
            turns.extend([
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"call_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"call_{i}", "content": "x" * 3000},
            ])

        def check(reachable):
            summary = compressor._augment_summary_lean("Summary", turns)
            stub = compressor._demote_stale_tail_tools(turns, 1)[2]["content"]
            assert "src/main.py" in summary
            assert "sess-lean_" in stub
            display = compaction_summary({"role": "user", "content": summary, COMPRESSED_SUMMARY_METADATA_KEY: True})
            assert display["compacted_messages"] == len(turns)
            assert ("session_search(query=" in summary) is reachable
            assert ("session_search" in summary) is reachable
            assert ("session_search" in stub) is reachable
            return stub

        # A bridge alone does not put history search in this session's catalog.
        agent.valid_tool_names = {"read_file", "tool_search", "tool_call"}
        restricted = check(False)
        (archive,) = (tmp_path / PRUNED_SUBDIR).iterdir()
        assert archive.name in restricted
        assert archive.read_bytes() == turns[2]["content"].encode()
        agent.enabled_toolsets = ["file", "session_search"]
        check(True)
        agent.valid_tool_names = {"read_file", "tool_search"}
        check(False)
        agent.valid_tool_names = {"read_file", "session_search"}
        check(True)
    finally:
        agent.close()
