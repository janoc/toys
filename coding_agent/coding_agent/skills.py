"""Discovery of Claude Code "skill" files.

A skill is a directory containing a SKILL.md file: YAML frontmatter with at
least `name` and `description`, optionally `allowed-tools`, followed by a
Markdown body of instructions. See
https://docs.claude.com/en/docs/claude-code/skills for the format this
mirrors.

Two layouts are recognized under the configured skills directory:
  - <skills_dir>/<skill-name>/SKILL.md           -> Skill.name = "<skill-name>"
  - <skills_dir>/<namespace>/<skill-name>/SKILL.md -> Skill.name = "<namespace>:<skill-name>"
A directory one level down from skills_dir that has no SKILL.md of its own
is treated as a namespace (mirroring Claude Code's "plugin:skill" naming)
and is searched one level deeper; it is not searched recursively beyond that.

What's not implemented: this project doesn't have a plugin system, so
"namespace" here is just a directory name, not an installed/versioned
plugin. `allowed-tools` is enforced against this project's own tool names
(see agent.py); a name that doesn't match any of them is simply inert.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

SKILL_FILENAME = "SKILL.md"

# "---\n" or "---\r\n", frontmatter, then a line that's just "---", then the body.
# DOTALL so "." in the non-greedy frontmatter group can span lines.
_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(?P<frontmatter>.*?)\r?\n---[ \t]*\r?\n?(?P<body>.*)\Z",
    re.DOTALL,
)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    """Directory the skill was loaded from (its SKILL.md's parent)."""
    body: str
    """SKILL.md's content after the frontmatter, read once at discovery."""
    allowed_tools: tuple[str, ...] | None = None
    """Tool names this skill's frontmatter restricts the agent to while
    active (see agent.py's tool-gating), or None if unrestricted."""


def discover_skills(skills_dir: Path) -> list[Skill]:
    """Scan skills_dir for skills, directly or one namespace level down.

    Returns an empty list if skills_dir doesn't exist. A directory with no
    SKILL.md (directly, or one level down) is silently ignored; a SKILL.md
    that fails to parse, or is missing a non-empty string `name`/
    `description`, is skipped with a warning on stderr rather than failing
    the whole scan. The same goes for a directory that can't actually be
    listed (e.g. permission denied) -- skipped with a warning, same as a
    single bad SKILL.md, rather than failing startup entirely over one
    unreadable subdirectory.
    """
    if not skills_dir.is_dir():
        return []

    skills: list[Skill] = []
    try:
        top_level = sorted(skills_dir.iterdir())
    except OSError as exc:
        print(f"coding-agent: couldn't list skills directory '{skills_dir}': {exc}", file=sys.stderr)
        return []

    for entry in top_level:
        if not entry.is_dir():
            continue

        if (entry / SKILL_FILENAME).is_file():
            skill = _load_skill(entry, namespace=None)
            if skill is not None:
                skills.append(skill)
            continue

        # No SKILL.md directly in `entry` -- treat it as a namespace and look
        # exactly one level deeper, not recursively further than that.
        try:
            nested_entries = sorted(entry.iterdir())
        except OSError as exc:
            print(f"coding-agent: skipping namespace '{entry.name}': {exc}", file=sys.stderr)
            continue
        for nested in nested_entries:
            if nested.is_dir() and (nested / SKILL_FILENAME).is_file():
                skill = _load_skill(nested, namespace=entry.name)
                if skill is not None:
                    skills.append(skill)

    return skills


def _load_skill(skill_dir: Path, namespace: str | None) -> Skill | None:
    skill_file = skill_dir / SKILL_FILENAME
    label = f"{namespace}/{skill_dir.name}" if namespace else skill_dir.name

    try:
        frontmatter, body = _split_frontmatter(skill_file.read_text())
    except (OSError, yaml.YAMLError) as exc:
        print(f"coding-agent: skipping skill '{label}': {exc}", file=sys.stderr)
        return None

    name = frontmatter.get("name")
    description = frontmatter.get("description")
    bad_fields = [
        field_name
        for field_name, value in (("name", name), ("description", description))
        if not isinstance(value, str) or not value.strip()
    ]
    if bad_fields:
        print(
            f"coding-agent: skipping skill '{label}': {SKILL_FILENAME} needs "
            f"{' and '.join(bad_fields)} as non-empty quoted string(s) in its frontmatter "
            f"(got {[(f, frontmatter.get(f)) for f in bad_fields]})",
            file=sys.stderr,
        )
        return None

    full_name = f"{namespace}:{name}" if namespace else name
    return Skill(
        name=full_name,
        description=description,
        path=skill_dir,
        body=body.strip(),
        allowed_tools=_parse_allowed_tools(frontmatter.get("allowed-tools")),
    )


def _parse_allowed_tools(value: object) -> tuple[str, ...] | None:
    if isinstance(value, str):
        names = value.split(",")
    elif isinstance(value, list):
        names = [str(item) for item in value]
    else:
        return None
    cleaned = tuple(name.strip() for name in names if name.strip())
    return cleaned or None


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """Split "---\\nYAML\\n---\\nbody" into (parsed YAML dict, body).

    Tolerates CRLF line endings. Returns ({}, text) unchanged if there's no
    well-formed leading frontmatter block.
    """
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text

    frontmatter = yaml.safe_load(match.group("frontmatter")) or {}
    if not isinstance(frontmatter, dict):
        raise yaml.YAMLError(f"frontmatter must be a YAML mapping, got {type(frontmatter).__name__}")
    return frontmatter, match.group("body")
