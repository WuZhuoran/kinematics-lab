"""Collect changelog entries from merged pull requests for a release.

Pull requests don't edit CHANGELOG.md. Each one describes its user-visible
changes in the ``## Changelog`` section of its description, one entry per
bullet, starting with a Keep a Changelog category::

    ## Changelog

    - Added: Replay stored skeletons and angles frame by frame.
    - Fixed: Keep angle curves inside the plot.

or ``None`` when users and contributors wouldn't notice the change. Before a
release, this script reads the pull requests merged into ``main`` since the
last tag with the GitHub CLI and prints their entries grouped by category, to
go under the new version heading in CHANGELOG.md. Pull requests without a
usable section are listed on stderr and make the exit status 1.

Usage::

    python scripts/collect_changelog.py [--since REF_OR_DATE] [--repo OWNER/NAME]
"""

import argparse
import json
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from datetime import UTC, datetime

CATEGORIES = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_SECTION = re.compile(r"^##[ \t]+Changelog[ \t]*$(.*?)(?=^##[ \t]|\Z)", re.MULTILINE | re.DOTALL)
_ENTRY = re.compile(r"^[-*][ \t]+([A-Za-z]+):[ \t]*(.*)$")
_NONE = re.compile(r"^(?:[-*][ \t]+)?none\.?$", re.IGNORECASE)


class ChangelogError(ValueError):
    """A pull request description has no usable ``## Changelog`` section."""


@dataclass(frozen=True)
class Entry:
    category: str
    text: str


@dataclass(frozen=True)
class PullRequest:
    number: int
    url: str
    body: str
    merge_commit: str


def parse_changelog(body: str) -> list[Entry]:
    """Return the entries in a pull request description's Changelog section.

    Returns an empty list when the section says ``None``. Raises
    ``ChangelogError`` when the section is missing or empty, or a line isn't
    an entry with a known category or the continuation of one.
    """
    match = _SECTION.search(_COMMENT.sub("", body.replace("\r\n", "\n")))
    lines = [line.rstrip() for line in match.group(1).splitlines() if line.strip()] if match else []
    if not lines:
        raise ChangelogError("no ## Changelog section with entries or 'None'")
    if len(lines) == 1 and _NONE.match(lines[0].strip()):
        return []

    entries: list[Entry] = []
    for line in lines:
        entry = _ENTRY.match(line)
        if entry:
            category = entry.group(1).capitalize()
            if category not in CATEGORIES:
                raise ChangelogError(f"unknown category {entry.group(1)!r} in {line!r}")
            entries.append(Entry(category, entry.group(2).strip()))
        elif entries and line[0].isspace():
            previous = entries[-1]
            entries[-1] = Entry(previous.category, f"{previous.text} {line.strip()}".strip())
        else:
            raise ChangelogError(f"expected '- <Category>: <text>', got {line!r}")
    return entries


def render(pulls: list[tuple[PullRequest, list[Entry]]]) -> str:
    """Group entries by category in Keep a Changelog order, each linked to its pull request."""
    sections = []
    for category in CATEGORIES:
        items = [
            textwrap.fill(
                f"- {entry.text} ([#{pull.number}]({pull.url}))",
                width=79,
                subsequent_indent="  ",
                break_long_words=False,
                break_on_hyphens=False,
            )
            for pull, entries in pulls
            for entry in entries
            if entry.category == category
        ]
        if items:
            sections.append(f"### {category}\n\n" + "\n".join(items))
    return "\n\n".join(sections)


def not_contained_in(pulls: list[PullRequest], ref: str) -> list[PullRequest]:
    """Drop the pull requests whose merge commit ``ref`` already contains.

    GitHub can record a merge a second after its commit's timestamp, so a
    search for pull requests merged after ``ref``'s time can return the one
    merged at ``ref`` itself.
    """
    return [
        pull
        for pull in pulls
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", pull.merge_commit, ref], capture_output=True
        ).returncode
        != 0
    ]


def _run(*args: str) -> str:
    return subprocess.run(args, capture_output=True, check=True, encoding="utf-8").stdout.strip()


def _since(value: str | None) -> tuple[datetime, str | None]:
    """Return the time to search from and, unless ``value`` is a date, the commit or tag."""
    if value is None:
        try:
            value = _run("git", "describe", "--tags", "--abbrev=0")
        except subprocess.CalledProcessError:
            sys.exit("No release tag yet; pass --since with a commit or an ISO date.")
    ref: str | None = None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        moment = datetime.fromisoformat(_run("git", "log", "-1", "--format=%cI", value))
        ref = value
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)), ref


def _merged_since(repo: str | None, since: datetime) -> list[PullRequest]:
    stamp = since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    command = ["gh", "pr", "list", "--state", "merged", "--base", "main", "--limit", "1000"]
    command += ["--search", f"merged:>{stamp}", "--json", "number,url,body,mergedAt,mergeCommit"]
    if repo:
        command += ["--repo", repo]
    data = json.loads(_run(*command))
    data.sort(key=lambda pull: pull["mergedAt"])
    return [
        PullRequest(pull["number"], pull["url"], pull["body"], pull["mergeCommit"]["oid"])
        for pull in data
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--since",
        help="commit, tag or ISO date; collect pull requests merged after it (default: last tag)",
    )
    parser.add_argument("--repo", help="OWNER/NAME (default: the current repository)")
    args = parser.parse_args(argv)

    collected: list[tuple[PullRequest, list[Entry]]] = []
    problems: list[str] = []
    since, ref = _since(args.since)
    pulls = _merged_since(args.repo, since)
    for pull in not_contained_in(pulls, ref) if ref else pulls:
        try:
            collected.append((pull, parse_changelog(pull.body)))
        except ChangelogError as error:
            problems.append(f"#{pull.number} {pull.url}: {error}")

    print(render(collected))
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
