import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).parents[2] / "scripts" / "collect_changelog.py"
_SPEC = importlib.util.spec_from_file_location("collect_changelog", _PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
collect_changelog = importlib.util.module_from_spec(_SPEC)
sys.modules["collect_changelog"] = collect_changelog
_SPEC.loader.exec_module(collect_changelog)

Entry = collect_changelog.Entry
PullRequest = collect_changelog.PullRequest


def test_entries_are_read_from_the_changelog_section_only():
    body = (
        "## Change and rationale\n\n- Added: not an entry\n\n"
        "## Changelog\n\n"
        "<!-- - Removed: template hint -->\n"
        "- Added: Replay stored skeletons\n"
        "  frame by frame.\n"
        "- fixed: Keep angle curves inside the plot.\r\n\n"
        "## Verification\n\nRan the tests.\n"
    )

    entries = collect_changelog.parse_changelog(body)

    assert entries == [
        Entry("Added", "Replay stored skeletons frame by frame."),
        Entry("Fixed", "Keep angle curves inside the plot."),
    ]


@pytest.mark.parametrize("line", ["None", "- None.", "none"])
def test_none_means_no_user_visible_change(line):
    assert collect_changelog.parse_changelog(f"## Changelog\n\n{line}\n") == []


@pytest.mark.parametrize(
    "body",
    [
        "## Change and rationale\n\nNo changelog here.\n",
        "## Changelog\n\n<!-- Only the template hint. -->\n\n## Verification\n",
        "## Changelog\n\n- Improved: Something.\n",
        "## Changelog\n\nAdded a viewer.\n",
    ],
    ids=["missing", "template-only", "unknown-category", "not-a-bullet"],
)
def test_unusable_sections_are_reported(body):
    with pytest.raises(collect_changelog.ChangelogError):
        collect_changelog.parse_changelog(body)


def test_entries_are_grouped_by_category_and_linked_to_their_pull_request():
    viewer = PullRequest(73, "https://github.com/o/r/pull/73", "", "a" * 40)
    docker = PullRequest(76, "https://github.com/o/r/pull/76", "", "b" * 40)
    pulls = [
        (viewer, [Entry("Fixed", "Keep curves inside the plot."), Entry("Added", "Viewer.")]),
        (docker, [Entry("Added", "Docker image for the Jetson.")]),
    ]

    text = collect_changelog.render(pulls)

    assert text == (
        "### Added\n\n"
        "- Viewer. ([#73](https://github.com/o/r/pull/73))\n"
        "- Docker image for the Jetson. ([#76](https://github.com/o/r/pull/76))\n\n"
        "### Fixed\n\n"
        "- Keep curves inside the plot. ([#73](https://github.com/o/r/pull/73))"
    )


def test_the_pull_request_merged_at_the_since_commit_is_not_collected_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def commit(message: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(
            ["git", *identity, "commit", "-q", "--allow-empty", "-m", message],
            check=True,
        )
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, check=True, encoding="utf-8"
        ).stdout.strip()

    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    released = PullRequest(72, "https://github.com/o/r/pull/72", "", commit("#72"))
    later = PullRequest(73, "https://github.com/o/r/pull/73", "", commit("#73"))

    pulls = collect_changelog.not_contained_in([released, later], released.merge_commit)

    assert pulls == [later]
