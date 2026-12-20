"""Validation tests for portable HMM/transducer environment-discovery skills."""

from __future__ import annotations

import os
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).parents[1]
CANONICAL_DIR = ROOT / ".agents" / "skills"
SYMLINK_DIRS = (
    ROOT / ".devin" / "skills",
    ROOT / ".cursor" / "skills",
)

EXPECTED_SKILLS = (
    "env-commission",
    "env-discovery-orchestrator",
    "env-formulate-and-sweep",
    "env-critic-math",
    "env-critic-science",
    "env-critic-impl",
    "env-critic-downstream",
    "env-gpu-screen",
    "env-viewer",
)

EXPECTED_REFERENCES = (
    "env-commission/references/brief_template.md",
    "env-gpu-screen/references/rl_field_guide.md",
    "env-gpu-screen/references/trainability_report_template.md",
)

PERSONAL_REPO_RE = re.compile(r"\b[a-z]+[-_]rl[-_]experiments\b", re.IGNORECASE)
HARDCODED_MODEL_RE = re.compile(
    r"\b(?:claude-[a-z0-9.-]+|gpt-[345][a-z0-9.-]*|gemini-[0-9][a-z0-9.-]*|o[134]-(?:mini|pro|high))\b",
    re.IGNORECASE,
)


def _parse_frontmatter(skill_md: Path) -> dict[str, str]:
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{skill_md} must start with YAML frontmatter"
    parts = text.split("---\n", 2)
    assert len(parts) == 3, f"{skill_md} has unterminated YAML frontmatter"
    data: dict[str, str] = {}
    current_key: str | None = None
    for raw_line in parts[1].splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if raw_line[:1].isspace() and current_key is not None:
            data[current_key] = f"{data[current_key]} {line.strip()}".strip()
            continue
        assert ":" in line, f"{skill_md} has malformed frontmatter line: {line!r}"
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        data[key] = value
        current_key = key
    assert data, f"{skill_md} frontmatter must be a non-empty mapping"
    return data


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
def test_canonical_skill_exists_with_valid_frontmatter(skill_name: str):
    skill_dir = CANONICAL_DIR / skill_name
    skill_md = skill_dir / "SKILL.md"
    assert skill_dir.is_dir(), f"Missing canonical skill dir: {skill_dir}"
    assert skill_md.is_file(), f"Missing canonical SKILL.md: {skill_md}"

    frontmatter = _parse_frontmatter(skill_md)
    assert frontmatter.get("name") == skill_name
    description = frontmatter.get("description")
    assert isinstance(description, str) and len(description.strip()) >= 20


@pytest.mark.parametrize("rel_path", EXPECTED_REFERENCES)
def test_expected_reference_files_exist(rel_path: str):
    ref_file = CANONICAL_DIR / rel_path
    assert ref_file.is_file(), f"Missing reference file: {ref_file}"
    assert len(ref_file.read_text(encoding="utf-8").strip()) > 0


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
@pytest.mark.parametrize("mirror_dir", SYMLINK_DIRS)
def test_skill_symlinks_are_relative_and_intact(skill_name: str, mirror_dir: Path):
    link = mirror_dir / skill_name
    assert link.is_symlink(), f"Expected symlink at {link}"
    raw_target = os.readlink(link)
    assert not os.path.isabs(raw_target), f"Symlink {link} must be relative, got {raw_target}"
    assert link.resolve() == (CANONICAL_DIR / skill_name).resolve()
    assert (link / "SKILL.md").is_file(), f"Broken symlink target for {link}"


def test_skills_do_not_hardcode_personal_repo_or_model_names():
    offenders: list[str] = []
    for skill_name in EXPECTED_SKILLS:
        for md_file in (CANONICAL_DIR / skill_name).rglob("*.md"):
            text = md_file.read_text(encoding="utf-8")
            rel = md_file.relative_to(ROOT)
            if match := PERSONAL_REPO_RE.search(text):
                offenders.append(f"{rel}: personal repo name '{match.group(0)}'")
            if match := HARDCODED_MODEL_RE.search(text):
                offenders.append(f"{rel}: hardcoded model name '{match.group(0)}'")
    assert offenders == [], f"Portability violations: {offenders}"
