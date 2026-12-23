"""Draft-only Obsidian vault writer that never overwrites or deletes files."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

ALLOWED_DRAFT_TASK_TYPES = frozenset({"reply", "post", "plan", "note", "email"})

_INVALID_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_NON_SLUG_RE = re.compile(r"[^\w-]+", re.UNICODE)
_MULTI_DASH_RE = re.compile(r"-{2,}")
_WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class VaultError(RuntimeError):
    """Raised when a draft path is invalid or cannot be written safely."""


def sanitize_slug(value: str, *, max_length: int = 48) -> str:
    """Convert arbitrary text into a safe cross-platform filename slug."""
    cleaned = _INVALID_CHARS_RE.sub("-", value.strip())
    cleaned = _NON_SLUG_RE.sub("-", cleaned)
    cleaned = _MULTI_DASH_RE.sub("-", cleaned).strip("-._ ")
    if not cleaned:
        cleaned = "draft"
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("-._ ") or "draft"
    if cleaned.upper() in _WINDOWS_RESERVED:
        cleaned = f"draft-{cleaned}"
    return cleaned


def _yaml_scalar(value: object) -> str:
    """Encode a scalar safely for YAML frontmatter using JSON syntax."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return json.dumps(str(value), ensure_ascii=False)


class VaultWriter:
    """Writes Markdown drafts inside ``vault_dir/drafts/<task_type>/`` exclusively."""

    def __init__(self, vault_dir: Path) -> None:
        self.vault_dir = vault_dir

    def save_draft(
        self,
        *,
        task_type: str,
        title: str,
        body: str,
        request_id: str,
        source_request: str,
        urgency: str = "low",
        provider: str | None = None,
        model: str | None = None,
        human_reviewed: bool = False,
        extra_context: str | None = None,
        created_at: datetime | None = None,
    ) -> Path:
        """Create a new Markdown draft file without overwriting existing files."""
        if task_type not in ALLOWED_DRAFT_TASK_TYPES:
            raise VaultError(f"Unsupported draft task_type: {task_type!r}")

        timestamp = (created_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
        date_prefix = timestamp.date().isoformat()
        title_slug = sanitize_slug(title, max_length=48)
        id_slug = sanitize_slug(request_id, max_length=12)

        root = self.vault_dir.resolve()
        target_dir = (root / "drafts" / task_type).resolve()
        if not target_dir.is_relative_to(root):
            raise VaultError("Target vault directory escapes vault root")
        target_dir.mkdir(parents=True, exist_ok=True)

        content = self._render_markdown(
            task_type=task_type,
            title=title.strip() or "Draft",
            body=body.strip(),
            request_id=request_id,
            source_request=source_request.strip(),
            urgency=urgency,
            provider=provider,
            model=model,
            human_reviewed=human_reviewed,
            extra_context=extra_context.strip() if extra_context else None,
            created_at=timestamp.isoformat(),
        )

        base_stem = f"{date_prefix}-{title_slug}-{id_slug}"
        for counter in range(1, 1000):
            suffix = "" if counter == 1 else f"-{counter}"
            candidate = (target_dir / f"{base_stem}{suffix}.md").resolve()
            if not candidate.is_relative_to(root):
                raise VaultError("Target draft path escapes vault root")
            try:
                with candidate.open("x", encoding="utf-8", newline="\n") as handle:
                    handle.write(content)
                return candidate
            except FileExistsError:
                continue

        raise VaultError(f"Could not allocate unique filename for draft {base_stem}")

    def _render_markdown(
        self,
        *,
        task_type: str,
        title: str,
        body: str,
        request_id: str,
        source_request: str,
        urgency: str,
        provider: str | None,
        model: str | None,
        human_reviewed: bool,
        extra_context: str | None,
        created_at: str,
    ) -> str:
        frontmatter = [
            "---",
            f"request_id: {_yaml_scalar(request_id)}",
            f"task_type: {_yaml_scalar(task_type)}",
            f"urgency: {_yaml_scalar(urgency)}",
            "side_effect: none",
            "draft: true",
            f"human_reviewed: {_yaml_scalar(human_reviewed)}",
            f"provider: {_yaml_scalar(provider)}",
            f"model: {_yaml_scalar(model)}",
            f"created_at: {_yaml_scalar(created_at)}",
            f"source_request: {_yaml_scalar(source_request)}",
            "---",
        ]
        parts = ["\n".join(frontmatter), "", f"# {title}", "", body]
        if extra_context:
            parts.extend(["", "## Human-Provided Details", "", extra_context])
        return "\n".join(parts).rstrip() + "\n"
