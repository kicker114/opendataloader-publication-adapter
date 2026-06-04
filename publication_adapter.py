#!/usr/bin/env python3
"""Convert OpenDataLoader PDF JSON into publication-friendly Markdown."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from typing import Any


TEXT_TYPES = {"paragraph", "heading", "list item", "caption", "text block"}
BODY_TYPES = {"paragraph", "text block"}
BLOCK_TYPES = TEXT_TYPES | {"list", "table"}
TERMINAL_RE = re.compile(r"""[.!?;:)"'\]\}]\s*$""")


@dataclass(frozen=True)
class Element:
    index: int
    type: str
    page: int
    bbox: tuple[float, float, float, float] | None
    content: str
    font: str | None
    font_size: float | None
    raw: dict[str, Any]

    @property
    def x0(self) -> float:
        return self.bbox[0] if self.bbox else 0.0

    @property
    def y0(self) -> float:
        return self.bbox[1] if self.bbox else 0.0

    @property
    def x1(self) -> float:
        return self.bbox[2] if self.bbox else 0.0

    @property
    def y1(self) -> float:
        return self.bbox[3] if self.bbox else 0.0

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)


def load_elements(path: Path) -> list[Element]:
    data = json.loads(path.read_text(errors="replace"))
    elements: list[Element] = []
    for index, item in enumerate(data.get("kids", [])):
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type", "")).strip()
        if item_type not in BLOCK_TYPES:
            continue
        bbox = _bbox(item.get("bounding box"))
        elements.append(
            Element(
                index=index,
                type=item_type,
                page=int(item.get("page number") or 0),
                bbox=bbox,
                content=_content(item),
                font=item.get("font"),
                font_size=_float(item.get("font size")),
                raw=item,
            )
        )
    return elements


def adapt(elements: list[Element]) -> str:
    ordered = order_elements(elements)
    repaired = repair_drop_caps(ordered)
    blocks = render_blocks(repaired)
    return "\n\n".join(block for block in blocks if block.strip()).strip() + "\n"


def order_elements(elements: list[Element]) -> list[Element]:
    pages: dict[int, list[Element]] = {}
    for element in elements:
        pages.setdefault(element.page, []).append(element)

    ordered: list[Element] = []
    for page in sorted(pages):
        page_elements = sorted(pages[page], key=lambda item: item.index)
        ordered.extend(order_page(page_elements))
    return ordered


def order_page(elements: list[Element]) -> list[Element]:
    columns = detect_two_columns(elements)
    if not columns:
        return elements

    left, right = columns
    left_items: list[Element] = []
    right_items: list[Element] = []
    before_columns: list[Element] = []
    after_columns: list[Element] = []
    passthrough: list[Element] = []

    column_tops = [item.y1 for item in elements if item.bbox and item.type in BODY_TYPES]
    column_bottoms = [item.y0 for item in elements if item.bbox and item.type in BODY_TYPES]
    top = max(column_tops) if column_tops else 0.0
    bottom = min(column_bottoms) if column_bottoms else 0.0

    for item in elements:
        if not item.bbox or item.type == "table":
            passthrough.append(item)
            continue
        if item.type not in TEXT_TYPES or is_full_width(item, elements):
            if item.y0 >= top - 12:
                before_columns.append(item)
            elif item.y1 <= bottom + 12:
                after_columns.append(item)
            else:
                passthrough.append(item)
            continue

        distance_left = abs(item.x0 - left)
        distance_right = abs(item.x0 - right)
        if distance_left <= distance_right:
            left_items.append(item)
        else:
            right_items.append(item)

    by_position = lambda item: (-item.y1, item.x0, item.index)
    return (
        sorted(before_columns, key=by_position)
        + sorted(left_items, key=by_position)
        + sorted(right_items, key=by_position)
        + sorted(passthrough, key=lambda item: item.index)
        + sorted(after_columns, key=by_position)
    )


def detect_two_columns(elements: list[Element]) -> tuple[float, float] | None:
    candidates = [
        item
        for item in elements
        if item.bbox
        and item.type in BODY_TYPES
        and len(item.content.strip()) >= 20
        and item.width >= 40
    ]
    if len(candidates) < 4:
        return None

    page_min = min(item.x0 for item in candidates)
    page_max = max(item.x1 for item in candidates)
    page_width = max(1.0, page_max - page_min)
    narrow = [item for item in candidates if item.width <= page_width * 0.62]
    if len(narrow) < 4:
        return None

    clusters = _cluster_x([item.x0 for item in narrow], max(42.0, page_width * 0.18))
    if len(clusters) != 2:
        return None
    if min(len(cluster) for cluster in clusters) < 2:
        return None

    centers = [median(cluster) for cluster in clusters]
    if abs(centers[1] - centers[0]) < page_width * 0.28:
        return None
    return min(centers), max(centers)


def repair_drop_caps(elements: list[Element]) -> list[Element]:
    repaired: list[Element] = []
    i = 0
    while i < len(elements):
        current = elements[i]
        nxt = elements[i + 1] if i + 1 < len(elements) else None
        if nxt and is_drop_cap(current, nxt):
            repaired.append(replace(nxt, content=join_drop_cap(current.content, nxt.content)))
            i += 2
            continue
        repaired.append(current)
        i += 1
    return repaired


def is_drop_cap(first: Element, second: Element) -> bool:
    if first.page != second.page or not first.bbox or not second.bbox:
        return False
    if first.type not in TEXT_TYPES or second.type not in BODY_TYPES:
        return False
    if len(first.content.strip()) != 1 or not first.content.strip().isalpha():
        return False
    if not first.font_size or not second.font_size:
        return False
    if first.font_size < second.font_size * 1.8:
        return False
    if first.x0 > second.x0 + 8:
        return False
    return vertical_overlap(first.bbox, second.bbox) > 0


def render_blocks(elements: list[Element]) -> list[str]:
    blocks: list[str] = []
    previous: Element | None = None
    for element in elements:
        rendered = render_element(element)
        if not rendered:
            continue
        if previous and should_merge_cross_page(previous, element) and blocks:
            blocks[-1] = merge_text(blocks[-1], rendered)
        else:
            blocks.append(rendered)
        previous = replace(element, content=rendered)
    return blocks


def render_element(element: Element) -> str:
    if element.type == "table":
        return render_table(element.raw)
    if element.type == "list":
        return render_list(element.raw)
    text = normalize_text(element.content)
    if not text:
        return ""
    if element.type == "heading":
        level = int(element.raw.get("heading level") or 2)
        level = min(max(level, 1), 6)
        return f"{'#' * level} {text}"
    if element.type == "list item":
        return f"- {text}"
    if element.type == "caption":
        return f"> {text}"
    return text


def should_merge_cross_page(previous: Element, current: Element) -> bool:
    if previous.page + 1 != current.page:
        return False
    if previous.type not in BODY_TYPES or current.type not in BODY_TYPES:
        return False
    if previous.content.startswith("#") or current.content.startswith("#"):
        return False
    if TERMINAL_RE.search(previous.content.strip()):
        return False
    if previous.font_size and current.font_size and abs(previous.font_size - current.font_size) > 1.2:
        return False
    if previous.font and current.font and previous.font != current.font:
        return False
    if previous.bbox and current.bbox:
        width_base = max(previous.width, current.width, 1.0)
        if abs(previous.width - current.width) / width_base > 0.28:
            return False
    return True


def render_table(raw: dict[str, Any]) -> str:
    rows = raw.get("rows")
    if not isinstance(rows, list) or not rows:
        return ""
    rendered_rows: list[list[str]] = []
    for row in rows:
        cells = row.get("cells") if isinstance(row, dict) else None
        if not isinstance(cells, list):
            continue
        rendered_rows.append([escape_cell(_content(cell)) for cell in cells])
    if not rendered_rows:
        return ""
    width = max(len(row) for row in rendered_rows)
    rendered_rows = [row + [""] * (width - len(row)) for row in rendered_rows]
    header = rendered_rows[0]
    sep = ["---"] * width
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    for row in rendered_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_list(raw: dict[str, Any]) -> str:
    items = raw.get("list items")
    if not isinstance(items, list):
        return normalize_text(_content(raw))
    lines = []
    for item in items:
        text = normalize_text(_content(item))
        if text:
            lines.append(f"- {text}")
    return "\n".join(lines)


def _content(raw: dict[str, Any]) -> str:
    content = raw.get("content")
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for key in ("kids", "list items"):
        value = raw.get(key)
        if isinstance(value, list):
            for child in value:
                if isinstance(child, dict):
                    text = _content(child)
                    if text:
                        parts.append(text)
    return " ".join(parts)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def merge_text(left: str, right: str) -> str:
    if left.endswith("-"):
        return left[:-1] + right.lstrip()
    return left.rstrip() + " " + right.lstrip()


def join_drop_cap(letter: str, text: str) -> str:
    return letter.strip() + text.lstrip()


def escape_cell(text: str) -> str:
    return normalize_text(text).replace("|", "\\|")


def is_full_width(item: Element, elements: list[Element]) -> bool:
    boxes = [element.bbox for element in elements if element.bbox]
    if not boxes:
        return False
    page_width = max(box[2] for box in boxes) - min(box[0] for box in boxes)
    return item.width >= page_width * 0.72


def vertical_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return min(a[3], b[3]) - max(a[1], b[1])


def _cluster_x(values: list[float], threshold: float) -> list[list[float]]:
    clusters: list[list[float]] = []
    for value in sorted(values):
        if not clusters or abs(value - median(clusters[-1])) > threshold:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    return clusters


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        return tuple(float(item) for item in value)  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    markdown = adapt(load_elements(args.json_path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
