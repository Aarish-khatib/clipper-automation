"""Regression checks for the upload desk's targeted accessibility fixes."""
from __future__ import annotations

import re
from pathlib import Path


UI = (Path(__file__).resolve().parents[1] / "scripts" / "dashboard" / "ui.html").read_text(
    encoding="utf-8"
)


def test_dashboard_tables_have_keyboard_reachable_horizontal_scrollers() -> None:
    table_count = len(re.findall(r"<table(?=[\s>])", UI))
    scroll_region_count = UI.count('class="table-scroll" role="region"')

    assert table_count > 0
    assert scroll_region_count == table_count
    assert ".table-scroll{min-width:0;max-width:100%;overflow-x:auto" in UI
    assert 'tabindex="0"><table>' in UI


def test_dashboard_announces_feedback_and_copy_actions_are_distinct() -> None:
    assert '<div id="toast" role="status" aria-live="polite" aria-atomic="true">' in UI
    assert 'aria-label="Copy YouTube folder path for ${esc(c.title || c.clip_id)}"' in UI
    assert 'aria-label="Copy Instagram folder path for ${esc(c.title || c.clip_id)}"' in UI


def test_dashboard_reflows_copy_paths_and_toast_on_narrow_screens() -> None:
    assert "@media(max-width:680px)" in UI
    assert ".pathline{flex-wrap:wrap" in UI
    assert "#toast{left:12px;right:12px" in UI
