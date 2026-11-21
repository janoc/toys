from __future__ import annotations

from pathlib import Path

from coding_agent.skills import discover_skills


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
    assert skill.body == "# Instructions\n\nDo the thing."
    assert skill.allowed_tools is None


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
    _write_skill(tmp_path, "s", "name: s\ndescription: d\n", body="\n\nBody.\n\n")

    skill = discover_skills(tmp_path)[0]

    assert skill.body == "Body."


def test_discover_skills_handles_crlf_line_endings(tmp_path):
    skill_dir = tmp_path / "crlf-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_bytes(
        b"---\r\nname: crlf-skill\r\ndescription: Works with CRLF.\r\n---\r\n\r\nBody.\r\n"
    )

    skills = discover_skills(tmp_path)

    assert len(skills) == 1
    assert skills[0].name == "crlf-skill"
    assert skills[0].description == "Works with CRLF."


def test_discover_skills_rejects_non_string_name_with_clear_message(tmp_path, capsys):
    """A YAML 1.1 bare word like `no` parses to the boolean False, not the
    string "no" -- regression test for a bug where this was silently
    treated as a *missing* field with a misleading error."""
    _write_skill(tmp_path, "boolname", "name: no\ndescription: Handles the no-op case.\n")

    skills = discover_skills(tmp_path)

    assert skills == []
    err = capsys.readouterr().err
    assert "boolname" in err
    assert "name" in err


def test_discover_skills_parses_allowed_tools_as_yaml_list(tmp_path):
    _write_skill(
        tmp_path,
        "restricted",
        "name: restricted\ndescription: d\nallowed-tools:\n  - read_file\n  - list_dir\n",
    )

    skill = discover_skills(tmp_path)[0]

    assert skill.allowed_tools == ("read_file", "list_dir")


def test_discover_skills_parses_allowed_tools_as_comma_string(tmp_path):
    _write_skill(tmp_path, "restricted", "name: restricted\ndescription: d\nallowed-tools: read_file, list_dir\n")

    skill = discover_skills(tmp_path)[0]

    assert skill.allowed_tools == ("read_file", "list_dir")


def test_discover_skills_finds_namespaced_skill(tmp_path):
    _write_skill(tmp_path / "myplugin", "nested-skill", "name: nested-skill\ndescription: d\n")

    skills = discover_skills(tmp_path)

    assert len(skills) == 1
    assert skills[0].name == "myplugin:nested-skill"


def test_discover_skills_does_not_recurse_past_one_namespace_level(tmp_path):
    _write_skill(tmp_path / "ns1" / "ns2", "deep-skill", "name: deep-skill\ndescription: d\n")

    assert discover_skills(tmp_path) == []
