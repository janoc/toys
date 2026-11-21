"""Discovery of Claude Code "skill" files.

A skill is a directory containing a SKILL.md file: YAML frontmatter with at
least `name` and `description`, followed by a Markdown body of instructions.
See https://docs.claude.com/en/docs/claude-code/skills for the format this
mirrors. Nested resource files (scripts/, references/, assets/) and the
`allowed-tools` frontmatter field are not read or enforced here -- a skill's
body text is all this project loads.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

SKILL_FILENAME = "SKILL.md"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    """Directory the skill was loaded from (its SKILL.md's parent)."""

    def body(self) -> str:
        """The skill's instructions: SKILL.md's content after the frontmatter."""
        _frontmatter, body = _split_frontmatter((self.path / SKILL_FILENAME).read_text())
        return body.strip()


def discover_skills(skills_dir: Path) -> list[Skill]:
    """Scan skills_dir for immediate subdirectories containing a SKILL.md.

    Returns an empty list if skills_dir doesn't exist. A subdirectory with no
    SKILL.md is silently ignored; one with a SKILL.md that fails to parse, or
    is missing `name`/`description`, is skipped with a warning on stderr
    rather than failing the whole scan.
    """
    if not skills_dir.is_dir():
        return []

    skills: list[Skill] = []
    for entry in sorted(skills_dir.iterdir()):
        skill_file = entry / SKILL_FILENAME
        if not entry.is_dir() or not skill_file.is_file():
            continue

        try:
            frontmatter, _body = _split_frontmatter(skill_file.read_text())
        except (OSError, yaml.YAMLError) as exc:
            print(f"coding-agent: skipping skill '{entry.name}': {exc}", file=sys.stderr)
            continue

        name = frontmatter.get("name")
        description = frontmatter.get("description")
        if not name or not description:
            print(
                f"coding-agent: skipping skill '{entry.name}': "
                f"{SKILL_FILENAME} needs both 'name' and 'description' in its frontmatter",
                file=sys.stderr,
            )
            continue

        skills.append(Skill(name=str(name), description=str(description), path=entry))

    return skills


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """Split "---\\nYAML\\n---\\nbody" into (parsed YAML dict, body).

    Returns ({}, text) unchanged if there's no leading frontmatter block.
    """
    if not text.startswith("---"):
        return {}, text

    _, _sep, rest = text.partition("---\n")
    frontmatter_text, sep, body = rest.partition("\n---")
    if not sep:
        return {}, text

    frontmatter = yaml.safe_load(frontmatter_text) or {}
    if not isinstance(frontmatter, dict):
        raise yaml.YAMLError(f"frontmatter must be a YAML mapping, got {type(frontmatter).__name__}")
    return frontmatter, body.lstrip("\n")
