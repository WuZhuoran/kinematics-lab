---
applyTo: "**/*.md"
description: How to write documentation for Kinematics Lab.
---

# Documentation

Write for a new contributor who has the hardware but not the history.

## Style

- Use short sentences in the active voice, with one idea per paragraph.
- Start with what the reader does. Put commands in fenced blocks that can be
  copied and run as they are, followed by the expected output.
- Give every measurement a unit, and every hardware statement the exact model
  or version.
- Don't show participants' names, faces or footage.

## Proposed versus verified

Keep plans apart from measurements. Mark pages or sections that describe
behaviour with a status line:

- `Status: Proposed`. The behaviour is planned and not built or tested.
- `Status: Verified on <hardware>, <JetPack version>, <date> (#<issue>)`.
- `Status: Verified on replay (#<issue>)`. This does not verify hardware.

## Structure

- Keep each page to one kind of content, following
  [Diátaxis](https://diataxis.fr/): tutorials, how-to guides, reference and
  explanation.
- Structure how-to guides as **Prerequisites**, **Steps** and **Expected
  result**, with **Troubleshooting** when needed.
- Draw diagrams in Mermaid in the Markdown file, not as images.
- Don't write API reference by hand. Generate it from Google-style docstrings
  with `mkdocstrings`.

## Links and checks

- Link within the repository with relative paths. When you rename a heading,
  update every link to its anchor.
- Once documentation workflows exist, CI will check links with `lychee` and
  spelling with `codespell`. Until then, check them by hand.

## Publishing

The documentation site will be built with MkDocs from `docs/` and published to
GitHub Pages when changes merge to `main`. This is planned, not yet set up.
