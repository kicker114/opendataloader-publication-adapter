# OpenDataLoader Publication Adapter

Small output adapter for OpenDataLoader PDF JSON.

It does not modify OpenDataLoader itself. The intended pipeline is:

```text
PDF -> opendataloader-pdf -> original JSON -> publication_adapter.py -> review Markdown
```

## What It Changes

- Removes page markers by generating Markdown from JSON directly.
- Merges conservative cross-page paragraph breaks.
- Repairs drop caps when the oversized first letter is already present in JSON.
- Reorders high-confidence two-column pages by column.
- Keeps tables out of paragraph merging and renders them as Markdown tables when possible.
- Optionally pairs page-bottom footnotes with inline references as GFM footnotes.
- Optionally removes running headers/page furniture and separates unmatched bottom insert blocks.

## What It Does Not Guess

- It does not recover missing OCR text.
- It does not split a table of contents that OpenDataLoader already emitted as one flat paragraph.
- It does not force column reflow on pages with three or more detected x-clusters.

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
