from __future__ import annotations

from pathlib import Path

from coding_agent.skills import Skill, discover_skills


def _write_skill(skills_dir: Path, dirname: str, frontmatter: str, body: str = "Body text.") -> None:
    skill_dir = skills_dir / dirname
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(f"---\n{frontmatter}---\n\n{body}\n")


def test_discover_skills_returns_empty_for_missing_dir(tmp_path):
    assert discover_skills(tmp_path / "does-not-exist") == []


def test_discover_skills_finds_well_formed_skill(tmp_path):
    _write_skill(
        tmp_path,
        "my-skill",
        "name: my-skill\ndescription: Does a thing.\n",
        body="# Instructions\n\nDo the thing.",
    )

    skills = discover_skills(tmp_path)

    assert len(skills) == 1
    skill = skills[0]
    assert skill.name == "my-skill"
    assert skill.description == "Does a thing."
    assert skill.path == tmp_path / "my-skill"
    assert skill.body() == "# Instructions\n\nDo the thing."


def test_discover_skills_skips_missing_frontmatter_fields(tmp_path, capsys):
    _write_skill(tmp_path, "no-description", "name: no-description\n")
    _write_skill(tmp_path, "no-name", "description: missing a name\n")

    skills = discover_skills(tmp_path)

    assert skills == []
    assert "no-description" in capsys.readouterr().err


def test_discover_skills_skips_directory_with_no_skill_md(tmp_path):
    (tmp_path / "not-a-skill").mkdir()
    (tmp_path / "not-a-skill" / "readme.txt").write_text("hello")

    assert discover_skills(tmp_path) == []


def test_discover_skills_skips_file_with_no_frontmatter(tmp_path):
    skill_dir = tmp_path / "plain-text"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("Just prose, no frontmatter at all.\n")

    assert discover_skills(tmp_path) == []


def test_discover_skills_multiple_skills_sorted_by_directory_name(tmp_path):
    _write_skill(tmp_path, "zebra", "name: zebra\ndescription: Z.\n")
    _write_skill(tmp_path, "alpha", "name: alpha\ndescription: A.\n")

    skills = discover_skills(tmp_path)

    assert [s.name for s in skills] == ["alpha", "zebra"]


def test_skill_body_strips_leading_and_trailing_whitespace(tmp_path):
    skill_dir = tmp_path / "s"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: s\ndescription: d\n---\n\n\nBody.\n\n")

    skill = Skill(name="s", description="d", path=skill_dir)

    assert skill.body() == "Body."
