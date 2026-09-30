# OpenDataLoader Publication Adapter

Small output adapter for OpenDataLoader PDF JSON.

It does not modify OpenDataLoader itself. The intended pipeline is:

```text
PDF -> opendataloader-pdf -> original JSON -> publication_adapter.py -> review Markdown
                                      \
                                       page_furniture.py -> cleaned JSON -> adapter
```

`page_furniture.py` is the optional pre-pass for scanned books: it strips
geometry-verified folios and redundant page scans out of the JSON, so the
adapter never merges a page number into a paragraph and cross-page joins are
not blocked by a page scan sitting on the boundary.

## What It Changes

- Removes page markers by generating Markdown from JSON directly.
- Joins line fragments into paragraphs, both within a page and across page
  boundaries, in either vertical direction (see `Publication Cleanup Principles`).
- Closes words broken across fragments, for both the ASCII hyphen and the OCR
  soft hyphen `U+00AD`. Inside a fragment (where the engine already joined the
  lines) only the soft hyphen is closed, and only when a letter follows: a
  hyphen there is more often a compound than a line break.
- Repairs drop caps when the oversized first letter is already present in JSON.
- Reorders high-confidence two-column pages by column.
- Keeps tables out of paragraph merging and renders them as Markdown tables when possible.
- Optionally pairs page-bottom footnotes with inline references as GFM footnotes.
- Optionally removes running headers/page furniture and separates unmatched bottom insert blocks.
- Optionally drops every image for a pure-text deliverable.

## What It Does Not Guess

- It does not recover missing OCR text.
- It does not split a table of contents that OpenDataLoader already emitted as one flat paragraph.
- It does not force column reflow on pages with three or more detected x-clusters.
- It does not decide whether a hyphen is a line-break artifact or part of a
  compound word; both are closed up (`коммунисты-` + `футуристы` reads as one
  word). A hyphen *after a digit* is the exception — it is a range or ordinal
  mark and is kept (`1917-` + `1922` reads `1917-1922`, `2-` + `го` reads `2-го`).

## Publication Cleanup Principles

The rules below were derived from cleaning a 321-page scanned book (Russian
correspondence, OCR text layer over page scans). They are the criteria for
deciding what is page furniture and what is content — apply them before
reaching for `--detachable-blocks`.

1. **Furniture is decided by geometry, not by text.** A page number is a bare
   number sitting in an end band at an outer x position, in a size close to the
   body — *either* end, because the text layer may run top-down or bottom-up and
   you cannot know which without measuring. Matching counts (`y0` inside the end
   band, outer x, bare digits) found 119 folios in the sample book, including
   OCR-degraded values such as `14` for `114` — those are still folios, because
   position and size say so. Never remove a number by value alone: letter
   numbers, dates and index page references live in the same pages.
2. **Repetition is not the test for a running head.** Repeated short lines
   (`Твой Счен`, `Целую.`) were letter signatures — content, not headers. This
   book had no running heads at all; the folios were the only page furniture.
3. **A page scan is furniture when the OCR layer already carries the text.**
   Full-page images sit exactly on every page boundary and block cross-page
   merging: dropping them took the sample book from 3 cross-page joins to 75.
   Keep the scans on pages whose text is thin — photo plates, covers, front
   matter — because there the image *is* the content.
4. **Reading direction is measured, not assumed.** Scanned books often carry a
   text layer that runs bottom-up (the page box is rotated), so
   `current.y0 < previous.y1` is the *normal* next line. Adjacency is decided by
   the edge-to-edge gap between boxes in either direction, never by a fixed
   sign of the y delta.
5. **A blank line is a paragraph break; a touching edge is not.** Two boxes that
   only touch are consecutive lines; a gap of roughly one line box means a new
   paragraph, and must stay separate. Measure that gap against a *line* box
   (the font size), never against the fragment height — two multi-line
   fragments one blank line apart would otherwise slip through and lose the
   break.
6. **A word cannot be interrupted by a block boundary.** A fragment ending in a
   hyphen or soft hyphen is continued by the next fragment whatever the engine
   called it — type, font and geometry guards do not apply. Require a lowercase
   continuation so a word tail lost at a page break is not glued onto unrelated
   text, and drop any block prefix from the join: a mis-tagged tail otherwise
   lands `######` or `- ` inside the word. Across a page boundary the column
   width is the only usable evidence, so that guard stays.
7. **Prefer a JSON-level fix over a rule-level one.** Page numbers are removed
   from the JSON before adapting, not patched out of the Markdown, so the merge
   logic never sees them in the first place.
8. **Doubt is reported, not resolved silently.** Every structural change can be
   written to `--audit`; unmatched footnotes, inserts and leftover hyphen
   markers stay visible in the output rather than disappearing.

## Usage

```zsh
python3 publication_adapter.py \
  /path/to/opendataloader-output.json \
  -o /path/to/output.publication.md
```

With opt-in footnote pairing:

```zsh
python3 publication_adapter.py \
  /path/to/opendataloader-output.json \
  -o /path/to/output.publication.md \
  --footnote-pairing
```

Footnote pairing rewrites body `<sup>N</sup>` markers to `[^N]` only when a matching small page-bottom `N text` definition is detected. Unmatched candidates stay in the body so content is not silently dropped.

With opt-in detachable block rules:

```zsh
python3 publication_adapter.py \
  /path/to/opendataloader-output.json \
  -o /path/to/output.publication.md \
  --footnote-pairing \
  --detachable-blocks
```

Detachable block rules remove high-confidence running headers/page furniture and move unmatched small bottom inserts into a `Detached Blocks` section.

With opt-in pure-text output:

```zsh
python3 publication_adapter.py \
  /path/to/opendataloader-output.json \
  -o /path/to/output.cleaned.text.publication.md \
  --no-images
```

`--no-images` drops every image element — page scans, plates, diagrams — so the
Markdown carries text only. The image files themselves are untouched on disk.

The drop happens before adaptation, not at render time: the structural passes
then see a document without images, so `--no-images` combined with
`--detachable-blocks` can classify a thin bottom block as an insert where an
image caption would otherwise have protected it, and page bands are measured
without the scans. Use it when you want the text as it reads without the
pictures; use `page_furniture.py` when you want the image removal to be a
deliberate, auditable step.

Scanned books: prune the furniture out of the JSON first.

```zsh
python3 page_furniture.py \
  /path/to/opendataloader-output.json \
  -o /path/to/output.cleaned.json \
  --keep-scan-pages 1-9,193-225

python3 publication_adapter.py \
  /path/to/output.cleaned.json \
  -o /path/to/output.cleaned.publication.md
```

Add `--no-images` to the second command for a pure-text deliverable. Scans on
thin-text pages survive pruning on their own; `--keep-scan-pages` pins the page
blocks where the images are the content but the captions push the page over the
text threshold (covers, photo inserts).

Example:

```zsh
python3 publication_adapter.py \
  '/Users/kicker114/Downloads/opendataloader-pdf-测试/测试.json' \
  -o '/Users/kicker114/Downloads/opendataloader-pdf-测试/测试.publication.md'
```

## Development

```zsh
python3 -m unittest
```
