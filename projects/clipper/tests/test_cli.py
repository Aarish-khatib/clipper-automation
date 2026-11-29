"""The command line: every subcommand parses, and the new commands run clean."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from cg import cli, db, paths, settings

#: Command name -> the argv that makes it parse without side effects.
PARSE_CASES = {
    "init": ["init"],
    "doctor": ["doctor"],
    "status": ["status"],
    "discover": ["discover", "--creator", "demo", "--limit", "5"],
    "run": ["run", "--no-discover", "--max-sources", "2"],
    "loop": ["loop"],
    "dashboard": ["dashboard", "--port", "9999", "--open"],
    "report": ["report", "--weekly"],
    "creators": ["creators"],
    "approve": ["approve", "demo", "--evidence", "https://example.org/policy"],
    "selftest": ["selftest"],
    "checklist": ["checklist"],
    "kpis": ["kpis"],
    "archive": ["archive"],
    "archive --apply": ["archive", "--apply"],
    "health": ["health", "--offline"],
    "wheretoday": ["wheretoday"],
}


def test_every_registered_command_has_a_parse_case():
    parser = cli.build_parser()
    registered = {a for action in parser._subparsers._group_actions  # noqa: SLF001
                  for a in action.choices}
    assert registered == set(cli.COMMANDS), "COMMANDS and the parser disagree"
    covered = {argv[0] for argv in PARSE_CASES.values()}
    assert registered == covered, f"untested subcommands: {registered - covered}"


@pytest.mark.parametrize("name,argv", sorted(PARSE_CASES.items()))
def test_subcommand_parses(name, argv):
    args = cli.build_parser().parse_args(argv)
    assert callable(args.func)
    assert args.command == argv[0]


@pytest.mark.parametrize("argv", [[], ["not_a_command"]])
def test_bad_usage_exits_nonzero(argv):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(argv)
    assert exc.value.code != 0


def test_archive_defaults_to_dry_run():
    assert cli.build_parser().parse_args(["archive"]).apply is False
    assert cli.build_parser().parse_args(["archive", "--apply"]).apply is True


@pytest.fixture
def cli_root(tmp_root):
    """A temp root with one approved creator, so commands see a realistic state."""
    db.init_db()
    db.upsert_creator("demo", name="Demo", status="approved",
                      evidence_url="https://example.org/policy")
    (paths.dir("config") / "creators.yaml").write_text(
        yaml.safe_dump([{"slug": "demo", "name": "Demo", "platform": "youtube",
                         "status": "approved",
                         "permission": {"evidence_url": "https://example.org/policy"}}]),
        encoding="utf-8")
    yield tmp_root


def test_status_returns_zero(tmp_root):
    assert cli.main(["status"]) == 0


def test_creators_returns_zero(cli_root):
    assert cli.main(["creators"]) == 0


def test_checklist_writes_and_returns_zero(cli_root):
    assert cli.main(["checklist"]) == 0
    out = paths.dir("reports") / "CHECKLIST.md"
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    for heading in ("## A) To get clips out today", "## B) This week", "## C) Optional"):
        assert heading in text
    assert "owner_attested" in text          # names the real approval mechanism


def test_kpis_writes_json_and_returns_zero(tmp_root):
    assert cli.main(["kpis"]) == 0
    out = paths.dir("reports") / "kpis.json"
    assert out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["clips_per_day"]) == 14
    assert data["recurring_cost"] == "₹0/month"
    assert data["api_spend"] == "₹0"
    assert "assumptions" in data["throughput_estimate"]


def test_archive_dry_run_returns_zero_and_changes_nothing(cli_root):
    clip = paths.export_dir("youtube", "demo", "videos") / "demo_funny_moment_001.mp4"
    clip.write_bytes(b"x" * 64)
    db.add_clip("demo_funny_moment_001", start_s=1.0, end_s=20.0)
    db.update_clip("demo_funny_moment_001", created_at="2020-01-01T00:00:00+00:00")

    assert cli.main(["archive"]) == 0
    assert clip.is_file(), "a dry run moved a file"
    assert not (paths.dir(".keep/archive") / "demo_funny_moment_001").exists()


def test_archive_apply_moves_the_clip(cli_root):
    from cg import archive

    clip = paths.export_dir("youtube", "demo", "videos") / "demo_funny_moment_001.mp4"
    clip.write_bytes(b"x" * 64)
    db.add_clip("demo_funny_moment_001", start_s=1.0, end_s=20.0)
    db.update_clip("demo_funny_moment_001", created_at="2020-01-01T00:00:00+00:00")

    result = archive.run(apply=True)
    assert result["apply"] is True and result["moved"] == 1
    assert not clip.exists()
    archived = list((paths.dir(".keep/archive") / "demo_funny_moment_001").rglob("*.mp4"))
    assert len(archived) == 1 and archived[0].name == "demo_funny_moment_001.mp4"
    assert archived[0].parent.parent.name in ("demo",)


def test_archive_keeps_each_clip_in_its_own_day_folder(cli_root):
    from cg import archive

    today = datetime.now(settings.tzinfo()).isoformat()
    clip = paths.export_dir("insta", "demo", "videos", today) / "demo_funny_moment_002.mp4"
    clip.write_bytes(b"x" * 32)
    db.add_clip("demo_funny_moment_002", start_s=1.0, end_s=20.0, created_at=today)
    db.update_clip("demo_funny_moment_002", created_at="2020-01-01T00:00:00+00:00")

    archive.run(apply=True)
    moved = list((paths.dir(".keep/archive") / "demo_funny_moment_002").rglob("*.mp4"))
    assert len(moved) == 1
    assert moved[0].parent.name == "videos" and moved[0].parent.parent.name == "demo"


def test_archive_never_deletes_files_without_a_db_row(cli_root):
    from cg import archive

    orphan = paths.export_dir("insta", "ghost", "videos") / "ghost_clip_999.mp4"
    orphan.write_bytes(b"o" * 32)
    result = archive.run(apply=True)
    # Assert on THIS temp root's orphan, not a global count: the fixture root
    # isolates the DB, and a global count would depend on whatever the real
    # project tree happens to contain.
    mine = [o for o in result["plan"]["orphans"]
            if str(o["path"]).startswith(str(paths.data()))]
    assert len(mine) == 1, f"expected exactly the planted orphan, got {result['plan']['orphans']}"
    assert Path(mine[0]["path"]) == orphan
    assert orphan.is_file(), "orphan deleted; it must be reported and left alone"
