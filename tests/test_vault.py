"""Tests for the draft-only Obsidian vault writer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.vault import VaultError, VaultWriter, sanitize_slug


def test_save_draft_writes_frontmatter_and_unicode_content(tmp_path: Path) -> None:
    writer = VaultWriter(tmp_path / "vault")
    fixed_time = datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc)

    saved = writer.save_draft(
        task_type="note",
        title="Встреча: Q1 plan",
        body="Обсудили бюджет и сроки.",
        request_id="req-123456",
        source_request='Note from "today" meeting:\nbudget',
        urgency="medium",
        provider="groq",
        model="openai/gpt-oss-20b",
        human_reviewed=True,
        extra_context="Budget approved.",
        created_at=fixed_time,
    )

    assert saved.exists()
    assert saved.is_relative_to((tmp_path / "vault" / "drafts" / "note").resolve())
    text = saved.read_text(encoding="utf-8")
    assert "draft: true" in text
    assert "side_effect: none" in text
    assert "human_reviewed: true" in text
    assert 'source_request: "Note from \\"today\\" meeting:\\nbudget"' in text
    assert "# Встреча: Q1 plan" in text
    assert "Обсудили бюджет и сроки." in text
    assert "## Human-Provided Details\n\nBudget approved." in text


def test_save_draft_never_overwrites_existing_file(tmp_path: Path) -> None:
    writer = VaultWriter(tmp_path / "vault")
    fixed_time = datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc)

    first = writer.save_draft(
        task_type="post",
        title="Release",
        body="First draft",
        request_id="same-id",
        source_request="Draft release post",
        created_at=fixed_time,
    )
    second = writer.save_draft(
        task_type="post",
        title="Release",
        body="Second draft",
        request_id="same-id",
        source_request="Draft release post",
        created_at=fixed_time,
    )

    assert first != second
    assert second.stem.endswith("-2")
    assert "First draft" in first.read_text(encoding="utf-8")
    assert "Second draft" in second.read_text(encoding="utf-8")


def test_save_draft_rejects_invalid_task_type_and_sanitizes_slugs(tmp_path: Path) -> None:
    writer = VaultWriter(tmp_path / "vault")
    with pytest.raises(VaultError, match="Unsupported draft task_type"):
        writer.save_draft(
            task_type="../escape",
            title="Bad",
            body="Nope",
            request_id="req-1",
            source_request="Bad",
        )

    assert sanitize_slug("CON") == "draft-CON"
    assert sanitize_slug('a<b>c:d/e\\f|g?h*i') == "a-b-c-d-e-f-g-h-i"
    assert sanitize_slug("   ...   ") == "draft"
