#!/usr/bin/env python3
"""Strip geometry-verified page furniture from an OpenDataLoader PDF JSON.

Sits between ``opendataloader-pdf`` and ``publication_adapter.py``:

```text
PDF -> opendataloader-pdf -> JSON -> page_furniture.py -> cleaned JSON -> adapter
```

Pruning the JSON — rather than patching the Markdown afterwards — matters
because page furniture sits between the two halves of a broken paragraph. A
folio left in place is not just a stray line: it blocks the adapter's
cross-page merge, and it gets glued onto the paragraph as a trailing number.

Two classes of furniture are removed, both decided by geometry:

* **Folios** — a bare number in the top band at an outer x position. The value
  is never used as evidence, so OCR-degraded folios (``14`` for ``114``) go too.
* **Redundant page scans** — a full-page image on a page whose text layer
  already carries the content. Scans stay wherever the image *is* the content:
  thin-text pages (plates, covers, blank leaves) and any page block passed with
  ``--keep-scan-pages`` (e.g. a photo insert whose captions push some pages over
  the text threshold).

```zsh
python3 page_furniture.py book.json -o book.cleaned.json
python3 page_furniture.py book.json -o book.cleaned.json --keep-scan-pages 1-9,193-225
```
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

#: Page box used to normalise the geometry rules. OpenDataLoader reports the
#: same coordinate space for every element on a page.
DEFAULT_PAGE_WIDTH = 488.0
DEFAULT_PAGE_HEIGHT = 623.0

TEXT_TYPES = frozenset({"paragraph", "heading", "list item", "list"})
BARE_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")
PAGE_RANGE_RE = re.compile(r"^(\d+)(?:-(\d+))?$")


def _page_ranges(value: str) -> set[int]:
    """Parse ``1-9,193-225,300`` into a set of page numbers."""
    pages: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        match = PAGE_RANGE_RE.match(part)
        if not match:
            raise argparse.ArgumentTypeError(f"not a page or page range: {part!r}")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if end < start:
            raise argparse.ArgumentTypeError(f"reversed page range: {part!r}")
        pages.update(range(start, end + 1))
    return pages


def _iter_nodes(items: list[Any]):
    """Yield every node in the tree, containers included."""
    for item in items:
        if not isinstance(item, dict):
            continue
        yield item
        for key in ("kids", "list items"):
            children = item.get(key)
            if isinstance(children, list):
                yield from _iter_nodes(children)


def _child_lists(item: dict[str, Any]) -> list[str]:
    return [key for key in ("kids", "list items") if isinstance(item.get(key), list)]


def page_text_lengths(kids: list[Any]) -> dict[int, int]:
    """Characters of text on each page, containers excluded (they hold no text
    of their own, their children are counted instead)."""
    lengths: dict[int, int] = {}
    for node in _iter_nodes(kids):
        if str(node.get("type", "")).strip() not in TEXT_TYPES:
            continue
        text = (node.get("content") or "").strip()
        if not text:
            continue
        page = int(node.get("page number") or 0)
        lengths[page] = lengths.get(page, 0) + len(text)
    return lengths


def is_folio(node: dict[str, Any], page_width: float, page_height: float, band: float) -> bool:
    """A page number: bare digits in an end band, at an outer x position.

    Both ends of the page are checked. An OCR text layer may run top-down or
    bottom-up depending on how the page box is rotated, and the caller cannot
    know which without measuring, so the folio is recognised by *shape* —
    isolated digits at an outer x, at either end — rather than by "the top".
    """
    if str(node.get("type", "")).strip() not in {"paragraph", "heading", "list item"}:
        return False
    bbox = node.get("bounding box")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    if not BARE_NUMBER_RE.match(node.get("content") or ""):
        return False
    outer_left, outer_right = 0.25 * page_width, 0.68 * page_width
    outer_x = bbox[0] < outer_left or bbox[0] > outer_right
    in_end_band = bbox[1] < band * page_height or bbox[3] > (1.0 - band) * page_height
    return outer_x and in_end_band


def is_full_page_image(node: dict[str, Any], page_width: float, page_height: float, ratio: float) -> bool:
    bbox = node.get("bounding box")
    if str(node.get("type", "")).strip() != "image" or not isinstance(bbox, list) or len(bbox) != 4:
        return False
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    return area / (page_width * page_height) > ratio


def keeps_its_scan(page: int, text_lengths: dict[int, int], keep_pages: set[int], min_text: int) -> bool:
    """Scan pages are kept where the image *is* the content: pages the operator
    pinned, and pages whose own text layer is too thin to stand in for it."""
    if page in keep_pages:
        return True
    return text_lengths.get(page, 0) < min_text


def _prune(
    items: list[Any],
    text_lengths: dict[int, int],
    keep_pages: set[int],
    stats: dict[str, int],
    options: argparse.Namespace,
) -> list[Any]:
    kept: list[Any] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if is_folio(item, options.page_width, options.page_height, options.folio_band):
            stats["folio"] += 1
            continue
        page = int(item.get("page number") or 0)
        if is_full_page_image(item, options.page_width, options.page_height, options.full_page_ratio) and not (
            keeps_its_scan(page, text_lengths, keep_pages, options.min_text_chars)
        ):
            stats["scan"] += 1
            continue
        pruned = dict(item)
        for key in _child_lists(item):
            pruned[key] = _prune(item[key], text_lengths, keep_pages, stats, options)
        kept.append(pruned)
    return kept


def strip_page_furniture(data: dict[str, Any], options: argparse.Namespace) -> tuple[dict[str, Any], dict[str, int]]:
    kids = data.get("kids") or []
    keep_pages = options.keep_scan_pages or set()
    text_lengths = page_text_lengths(kids)
    stats = {"folio": 0, "scan": 0}
    pruned = dict(data)
    pruned["kids"] = _prune(kids, text_lengths, keep_pages, stats, options)
    return pruned, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_path", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--keep-scan-pages",
        type=_page_ranges,
        metavar="RANGES",
        help="Page ranges whose full-page scans must survive pruning, e.g. '1-9,193-225' (photo inserts).",
    )
    parser.add_argument("--min-text-chars", type=int, default=250, help="A page below this many characters keeps its scan.")
    parser.add_argument("--folio-band", type=float, default=0.085, help="Height of the band at either end of the page, as a fraction of the page.")
    parser.add_argument("--full-page-ratio", type=float, default=0.85, help="Image area / page area above which a scan counts as full page.")
    parser.add_argument("--page-width", type=float, default=DEFAULT_PAGE_WIDTH)
    parser.add_argument("--page-height", type=float, default=DEFAULT_PAGE_HEIGHT)
    options = parser.parse_args(argv)

    data = json.loads(options.json_path.read_text(errors="replace"))
    pruned, stats = strip_page_furniture(data, options)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(pruned, ensure_ascii=False))
    print(f"Wrote {options.output}")
    print(f"Removed folios={stats['folio']} page-scans={stats['scan']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
