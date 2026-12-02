"""CLI tests for linked records: analyze warnings, status count, `rules` commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from synaptiq.cli.main import app

runner = CliRunner()

CONFIG = """
[records]
paths = ["rules"]
label = "Rule"
id_prefix = "br:"
link_types = ["depends_on"]
"""


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("synaptiq.cli.main._healthy_server_socket", lambda _d: None)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "200")


def _rule(rule_id: str, anchor: str) -> str:
    return (
        f"---\nid: {rule_id}\nstatus: proposed\ndisputed: false\n"
        f"governs:\n  - symbol: {anchor}\n---\n\n**Rule:** {rule_id} holds.\n"
    )


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "rules/core").mkdir(parents=True)
    (repo / "synaptiq.toml").write_text(CONFIG, encoding="utf-8")
    (repo / "src/main.py").write_text(
        "def main():\n    return helper()\n\n\ndef helper():\n    return 42\n", encoding="utf-8"
    )
    for i in range(12):
        (repo / f"src/f{i}.py").write_text(f"def fn{i}():\n    return {i}\n", encoding="utf-8")
    (repo / "rules/core/helper.md").write_text(
        _rule("br:core/helper", "src/main.py#helper"), encoding="utf-8"
    )
    (repo / "rules/core/ghost.md").write_text(
        _rule("br:core/ghost", "src/main.py#ghost"), encoding="utf-8"
    )
    return repo


def test_analyze_warns_status_counts_and_rule_only_edit_stays_incremental(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)

    first = runner.invoke(app, ["analyze", "--embeddings", "off"])
    assert first.exit_code == 0, first.output
    assert "br:core/ghost: symbol anchor src/main.py#ghost matches no indexed symbol" in (
        first.output
    )
    assert "Rules:          2 (1 unresolved anchor(s))" in first.output

    status = runner.invoke(app, ["status"])
    assert "Rules:          2 (1 unresolved anchor(s))" in status.output

    (repo / "rules/core/ghost.md").write_text(
        _rule("br:core/ghost", "src/main.py#main"), encoding="utf-8"
    )
    second = runner.invoke(app, ["analyze", "--embeddings", "off"])
    assert second.exit_code == 0, second.output
    meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
    assert meta["last_index"]["mode"] == "incremental"
    assert meta["stats"]["records"]["unresolved_anchors"] == 0
    assert "Rules:          2 (0 unresolved anchor(s), 1 file(s) changed)" in second.output

    context = runner.invoke(app, ["context", "main"])
    assert "br:core/ghost (proposed)  via symbol: src/main.py#main" in context.output

    impact = runner.invoke(app, ["rules", "impact", "br:core/helper"])
    assert impact.exit_code == 0, impact.output
    assert "Rule: br:core/helper (proposed)" in impact.output
    assert "helper (Function) -- src/main.py:5" in impact.output
    assert "- main  src/main.py:1" in impact.output

    unclassified = runner.invoke(app, ["rules", "unclassified"])
    assert unclassified.exit_code == 0, unclassified.output
    assert "br:core/ghost <-> br:core/helper  via main" in unclassified.output
    assert "pass --all for every tier" in unclassified.output
    every = runner.invoke(app, ["rules", "unclassified", "--all"])
    assert every.exit_code == 0, every.output
    assert "pass --all" not in every.output
    assert "br:core/ghost <-> br:core/helper  via main" in every.output


def test_status_without_config_has_no_rules_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    (repo / "synaptiq.toml").unlink()
    monkeypatch.chdir(repo)

    result = runner.invoke(app, ["analyze", "--embeddings", "off"])
    assert result.exit_code == 0, result.output
    assert "Rules:" not in result.output
    assert "Rules:" not in runner.invoke(app, ["status"]).output
    assert runner.invoke(app, ["rules", "unclassified"]).output.startswith(
        "No linked records indexed."
    )


def test_rules_refresh_picks_up_rule_only_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--refresh` re-links records when only a record file changed."""
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    assert runner.invoke(app, ["analyze", "--embeddings", "off"]).exit_code == 0
    (repo / "rules/core/ghost.md").write_text(
        _rule("br:core/ghost", "src/main.py#main"), encoding="utf-8"
    )

    out = runner.invoke(app, ["rules", "unclassified", "--refresh"])
    assert out.exit_code == 0, out.output
    assert "refreshed:" in out.output
    meta = json.loads((repo / ".synaptiq" / "meta.json").read_text())
    assert meta["stats"]["records"]["unresolved_anchors"] == 0

    again = runner.invoke(app, ["rules", "unclassified", "--refresh"])
    assert again.exit_code == 0, again.output
    assert "refresh" not in again.output  # records unchanged: nothing to do
