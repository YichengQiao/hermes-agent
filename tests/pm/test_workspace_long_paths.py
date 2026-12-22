"""Regression for #130242: deep core workspace snapshots must use long-path roots.

The file operations are real on each host.  The wrapper observes which paths
reach the outer copytree call; it does not fake Windows or lower MAX_PATH.
"""

from pathlib import Path
import shutil

import pytest

from pm import filesystem, workspace

pytestmark = pytest.mark.platforms("windows", "posix")


@pytest.mark.parametrize("kind", ["manifest", "metadata", "copied"])
def test_plugin_member_writes_deep_pyproject_and_returns_an_ordinary_path(tmp_path, kind):
    import tomllib

    plugin = tmp_path / "demo"
    plugin.mkdir()
    if kind == "manifest":
        (plugin / "plugin.yaml").write_text('name: demo\npip_dependencies: ["httpx>=0.27"]\n', encoding="utf-8")
    else:
        project = '[project]\nname = "demo"\nversion = "1.0"\ndependencies = ["httpx>=0.27"]\n'
        if kind == "copied":  # A local source forces a tree copy followed by a virtual project rename.
            project += '[tool.uv.sources]\nhttpx = {path = "vendor/httpx"}\n'
        (plugin / "pyproject.toml").write_text(project, encoding="utf-8")

    generation = tmp_path / "generation"
    root = generation / ("a" * 100) / ("b" * 100) / "workspace"
    try:
        member = workspace._workspace_member(plugin, root, identity=plugin)
        assert member.relative_to(root).parts[0] == ("plugin-deps" if kind == "manifest" else "plugin-sources")
        metadata = member / "pyproject.toml"
        assert len(str(metadata)) > 260
        saved = tomllib.loads(filesystem.long_root(metadata).read_text(encoding="utf-8"))
        assert saved["project"]["name"] == f"hermes-plugin-{member.name}"
        assert saved["project"]["dependencies"] == ["httpx>=0.27"]
    finally:
        shutil.rmtree(filesystem.long_root(generation), ignore_errors=True)


def test_core_snapshot_copies_deep_package_through_long_roots(tmp_path, monkeypatch):
    source = tmp_path / "core"
    destination = tmp_path / "installs" / "workspace"
    source.mkdir()
    destination.mkdir(parents=True)
    (source / "pyproject.toml").write_text(
        '[project]\nname = "deep-copy-probe"\nversion = "0.1.0"\n'
        '[tool.setuptools.packages.find]\ninclude = ["plugins"]\n',
        encoding="utf-8",
    )

    relative = (Path("plugins") / "config_backends" / "remote" / "vendor" /
                "conformance" / "config-resolution" / ("a" * 80) /
                ("b" * 80) / "probe.json")
    original = source / relative
    copied = destination / relative
    assert len(str(copied)) > 260  # Windows' real default MAX_PATH, not a reduced limit
    filesystem.long_root(original.parent).mkdir(parents=True)
    filesystem.long_root(original).write_bytes(b'{"copied": true}\n')

    returned_roots = []

    def record_long_root(path):
        rooted = Path(filesystem.long_root(path))
        returned_roots.append(rooted)
        return rooted

    first_copy = []
    real_copytree = shutil.copytree

    def observe_copytree(src, dst, *args, **kwargs):
        if not first_copy:
            first_copy.append((src, dst))
        return real_copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(workspace, "long_root", record_long_root, raising=False)
    monkeypatch.setattr(workspace.shutil, "copytree", observe_copytree)
    try:
        workspace._copy_core_inputs(source, destination)
        assert filesystem.long_root(copied).read_bytes() == b'{"copied": true}\n'
        assert first_copy
        assert all(any(argument is rooted for rooted in returned_roots)
                   for argument in first_copy[0]), (
            "copytree must receive both extended-length roots, not plain paths"
        )
    finally:
        shutil.rmtree(filesystem.long_root(source / "plugins"), ignore_errors=True)
        shutil.rmtree(filesystem.long_root(destination / "plugins"), ignore_errors=True)
