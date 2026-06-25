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
FOOTNOTE_DEF_RE = re.compile(r"^\s*(\d{1,3}|[*#])[\).:\]]?\s+(.+)$")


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


@dataclass(frozen=True)
class FootnoteDefinition:
    number: str
    marker: str
    page: int
    text: str
    remove_indexes: frozenset[int]


@dataclass(frozen=True)
class DetachedBlock:
    kind: str
    page: int
    content: str
    source_indexes: frozenset[int]


@dataclass(frozen=True)
class StructuredBlock:
    kind: str
    page: int
    title: str
    content: str
    source_indexes: frozenset[int]


@dataclass(frozen=True)
class DetachableBlockRules:
    top_band_ratio: float = 0.88
    bottom_band_ratio: float = 0.22
    small_font_ratio: float = 0.9
    max_running_header_font_ratio: float = 1.3
    max_running_header_chars: int = 90


DEFAULT_DETACHABLE_RULES = DetachableBlockRules()


def load_elements(path: Path, include_footnote_candidates: bool = False) -> list[Element]:
    data = json.loads(path.read_text(errors="replace"))
    elements: list[Element] = []
    block_types = BLOCK_TYPES | {"footer"} if include_footnote_candidates else BLOCK_TYPES
    for index, item in enumerate(data.get("kids", [])):
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type", "")).strip()
        if item_type not in block_types:
            continue
        if item_type == "footer" and not FOOTNOTE_DEF_RE.match(normalize_text(_content(item))):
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


def adapt(
    elements: list[Element],
    footnote_pairing: bool = False,
    detachable_blocks: bool = False,
    detachable_rules: DetachableBlockRules = DEFAULT_DETACHABLE_RULES,
) -> str:
    ordered = order_elements(elements)
    if detachable_blocks:
        ordered, _ = remove_page_furniture(ordered, detachable_rules)
        ordered, structured = separate_structured_blocks(ordered, detachable_rules)
    else:
        structured = []
    repaired = repair_drop_caps(ordered)
    if footnote_pairing:
        repaired, footnotes = pair_footnotes(repaired, residual_footnotes=detachable_blocks)
    else:
        footnotes = []
    if detachable_blocks:
        repaired, detached = separate_insert_blocks(repaired, detachable_rules)
    else:
        detached = []
    blocks = render_blocks(repaired)
    if footnotes:
        blocks.append(render_footnotes(footnotes))
    if structured:
        blocks.append(render_structured_blocks(structured))
    if detached:
        blocks.append(render_detached_blocks(detached))
    return "\n\n".join(block for block in blocks if block.strip()).strip() + "\n"


def remove_page_furniture(
    elements: list[Element],
    rules: DetachableBlockRules,
) -> tuple[list[Element], list[DetachedBlock]]:
    kept: list[Element] = []
    removed: list[DetachedBlock] = []
    for element in elements:
        if is_page_furniture(element, elements, rules):
            removed.append(DetachedBlock("page-furniture", element.page, element.content, frozenset({element.index})))
        else:
            kept.append(element)
    return kept, removed


def separate_insert_blocks(
    elements: list[Element],
    rules: DetachableBlockRules,
) -> tuple[list[Element], list[DetachedBlock]]:
    kept: list[Element] = []
    detached: list[DetachedBlock] = []
    for element in elements:
        if is_insert_block(element, elements, rules):
            detached.append(DetachedBlock("insert", element.page, element.content, frozenset({element.index})))
        else:
            kept.append(element)
    return kept, detached


def separate_structured_blocks(
    elements: list[Element],
    rules: DetachableBlockRules,
) -> tuple[list[Element], list[StructuredBlock]]:
    kept: list[Element] = []
    structured: list[StructuredBlock] = []
    used_indexes: set[int] = set()
    page_elements: dict[int, list[Element]] = {}
    structured_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    for element in elements:
        page_elements.setdefault(element.page, []).append(element)

    for element in elements:
        if element.type != "table" or element.index in used_indexes:
            continue
        if element.bbox:
            structured_boxes.setdefault(element.page, []).append(element.bbox)
        structured.append(build_structured_table_block(element, page_elements.get(element.page, []), used_indexes))

    for element in elements:
        if element.index in used_indexes:
            continue
        if is_structured_figure_anchor(element):
            if element.bbox:
                structured_boxes.setdefault(element.page, []).append(element.bbox)
            structured.append(build_structured_figure_block(element, page_elements.get(element.page, []), used_indexes))

    for page, page_items in page_elements.items():
        fragments = structured_diagram_fragments(page_items, used_indexes, rules)
        if fragments:
            for fragment in fragments:
                if fragment.bbox:
                    structured_boxes.setdefault(page, []).append(fragment.bbox)
            structured.append(build_structured_diagram_block(page, fragments, used_indexes))

    for page, page_items in page_elements.items():
        residual_captions = structured_caption_fragments(page_items, used_indexes, structured_boxes.get(page, []), rules)
        for caption in residual_captions:
            structured.append(build_structured_caption_block(caption))
            used_indexes.add(caption.index)

    for element in elements:
        if element.index in used_indexes:
            continue
        if element.type == "caption" and is_structured_caption(element, page_elements.get(element.page, [])):
            structured.append(build_structured_caption_block(element))
            used_indexes.add(element.index)
            continue
        kept.append(element)
    return kept, structured


def build_structured_table_block(table: Element, page_items: list[Element], used_indexes: set[int]) -> StructuredBlock:
    used_indexes.add(table.index)
    caption = nearest_structured_caption(table, page_items, used_indexes)
    notes = structured_table_notes(table, page_items, used_indexes)
    parts: list[str] = []
    title = caption.content.strip() if caption else f"Table p{table.page}"
    if caption:
        used_indexes.add(caption.index)
    table_md = render_table(table.raw)
    if table_md:
        parts.append(table_md)
    if notes:
        for note in notes:
            used_indexes.add(note.index)
        parts.append("\n".join(f"- {normalize_text(note.content)}" for note in notes if normalize_text(note.content)))
    source_indexes = {table.index}
    if caption:
        source_indexes.add(caption.index)
    for note in notes:
        source_indexes.add(note.index)
    return StructuredBlock("table", table.page, title, "\n\n".join(part for part in parts if part.strip()), frozenset(source_indexes))


def build_structured_caption_block(caption: Element) -> StructuredBlock:
    text = normalize_text(caption.content)
    return StructuredBlock("caption", caption.page, f"Caption p{caption.page}", text, frozenset({caption.index}))


def build_structured_figure_block(anchor: Element, page_items: list[Element], used_indexes: set[int]) -> StructuredBlock:
    used_indexes.add(anchor.index)
    labels = structured_figure_labels(anchor, page_items, used_indexes)
    parts: list[str] = []
    for label in labels:
        used_indexes.add(label.index)
    if labels:
        parts.append("\n".join(normalize_text(label.content) for label in labels if normalize_text(label.content)))
    source_indexes = {anchor.index}
    for label in labels:
        source_indexes.add(label.index)
    return StructuredBlock(
        "figure",
        anchor.page,
        normalize_text(anchor.content),
        "\n\n".join(part for part in parts if part.strip()),
        frozenset(source_indexes),
    )


def build_structured_diagram_block(page: int, fragments: list[Element], used_indexes: set[int]) -> StructuredBlock:
    for fragment in fragments:
        used_indexes.add(fragment.index)
    content = "\n".join(normalize_text(fragment.content) for fragment in fragments if normalize_text(fragment.content))
    source_indexes = frozenset(fragment.index for fragment in fragments)
    title = f"Diagram p{page}"
    return StructuredBlock("diagram", page, title, content, source_indexes)


def render_structured_blocks(blocks: list[StructuredBlock]) -> str:
    grouped: dict[str, list[StructuredBlock]] = {"table": [], "figure": [], "diagram": [], "caption": []}
    for block in blocks:
        grouped.setdefault(block.kind, []).append(block)

    sections: list[str] = []
    for section_title, kinds in (("Tables", ["table"]), ("Figures", ["figure"]), ("Diagrams", ["diagram"]), ("Captions", ["caption"])):
        section_blocks = [block for kind in kinds for block in grouped.get(kind, [])]
        if not section_blocks:
            continue
        lines = [f"## {section_title}"]
        for block in section_blocks:
            lines.append(f"### {block.title}")
            content = block.content.strip()
            if content:
                lines.append(content)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def render_detached_blocks(blocks: list[DetachedBlock]) -> str:
    lines = ["## Detached Blocks"]
    for block in blocks:
        text = normalize_text(block.content)
        if text:
            lines.append(f"- [{block.kind}, p{block.page}] {text}")
    return "\n".join(lines)


def pair_footnotes(
    elements: list[Element],
    residual_footnotes: bool = False,
) -> tuple[list[Element], list[tuple[str, str]]]:
    definitions = collect_footnote_definitions(elements)
    if residual_footnotes and definitions:
        definitions = definitions + collect_residual_footnote_definitions(elements, definitions)
    if not definitions:
        return elements, []

    used_numbers: set[str] = set()
    rewritten: dict[int, Element] = {}
    definition_indexes = {index for definition in definitions for index in definition.remove_indexes}

    for element in elements:
        if element.index in definition_indexes:
            continue
        page_definitions = [definition for definition in definitions if definition.page == element.page]
        content, used = rewrite_footnote_references(element.content, page_definitions)
        if used:
            used_numbers.update(used)
            rewritten[element.index] = replace(element, content=content)

    paired: list[Element] = []
    footnotes: list[tuple[str, str]] = []
    emitted: set[str] = set()
    remove_indexes = {
        index
        for definition in definitions
        if definition.number in used_numbers
        for index in definition.remove_indexes
    }
    for element in elements:
        if element.index in remove_indexes:
            continue
        for definition in definitions:
            if definition.number in used_numbers and definition.number not in emitted:
                footnotes.append((definition.number, definition.text))
                emitted.add(definition.number)
        paired.append(rewritten.get(element.index, element))
    return paired, footnotes


def collect_footnote_definitions(elements: list[Element], residual_footnotes: bool = False) -> list[FootnoteDefinition]:
    definitions: list[FootnoteDefinition] = []
    by_index = {element.index: offset for offset, element in enumerate(elements)}
    for element in elements:
        if element.type == "list":
            definitions.extend(parse_footnote_list(element, elements, by_index))
            continue
        parsed = parse_footnote_definition(element, elements)
        if parsed:
            marker, text = parsed
            remove_indexes = {element.index}
            continuation = next_cross_page_footnote_continuation(element, elements)
            if continuation:
                text = merge_text(text, continuation.content)
                remove_indexes.add(continuation.index)
            definitions.append(FootnoteDefinition(footnote_label(marker, element), marker, element.page, text, frozenset(remove_indexes)))
    if residual_footnotes:
        definitions.extend(collect_residual_footnote_definitions(elements, definitions))
    return definitions


def collect_residual_footnote_definitions(
    elements: list[Element],
    existing_definitions: list[FootnoteDefinition],
) -> list[FootnoteDefinition]:
    existing_indexes = {index for definition in existing_definitions for index in definition.remove_indexes}
    existing_numbers = {definition.number for definition in existing_definitions}
    residual: list[FootnoteDefinition] = []
    for element in elements:
        if element.index in existing_indexes:
            continue
        parsed = parse_residual_footnote_definition(element, elements)
        if not parsed:
            continue
        marker, text = parsed
        number = footnote_label(marker, element)
        if number in existing_numbers:
            continue
        residual.append(FootnoteDefinition(number, marker, element.page, text, frozenset({element.index})))
        existing_numbers.add(number)
    return residual


def parse_footnote_definition(element: Element, page_elements: list[Element]) -> tuple[str, str] | None:
    if element.type not in BODY_TYPES | {"list item", "footer"}:
        return None
    if not element.bbox:
        return None
    match = FOOTNOTE_DEF_RE.match(normalize_text(element.content))
    if not match:
        return None
    body_size = page_body_font_size(element.page, page_elements)
    if body_size and element.font_size and element.font_size >= body_size * 0.9:
        return None
    if not is_page_bottom(element, page_elements):
        return None
    return match.group(1), match.group(2).strip()


def parse_residual_footnote_definition(element: Element, page_elements: list[Element]) -> tuple[str, str] | None:
    if element.type not in BODY_TYPES | {"list item", "footer"}:
        return None
    if not element.bbox:
        return None
    text = normalize_text(element.content)
    match = FOOTNOTE_DEF_RE.match(text)
    if not match:
        return None
    body_size = page_body_font_size(element.page, page_elements)
    if body_size and element.font_size and element.font_size >= body_size * 1.05:
        return None
    if not is_page_bottom_with_rules(element, page_elements, DetachableBlockRules(bottom_band_ratio=0.32)):
        return None
    if len(text) > 260:
        return None
    return match.group(1), match.group(2).strip()


def footnote_label(marker: str, element: Element) -> str:
    if marker == "*":
        return f"p{element.page}-star"
    if marker == "#":
        return f"p{element.page}-hash"
    return marker


def parse_footnote_list(
    element: Element,
    page_elements: list[Element],
    by_index: dict[int, int],
) -> list[FootnoteDefinition]:
    if not element.bbox or not is_page_bottom(element, page_elements):
        return []
    items = element.raw.get("list items")
    if not isinstance(items, list):
        return []
    parsed: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = normalize_text(list_item_content(item))
        match = FOOTNOTE_DEF_RE.match(text)
        if not match:
            return []
        item_size = _float(item.get("font size"))
        body_size = page_body_font_size(element.page, page_elements)
        if body_size and item_size and item_size >= body_size * 0.9:
            return []
        parsed.append((match.group(1), match.group(2).strip()))
    if not parsed:
        return []

    remove_indexes = {element.index}
    continuation = next_footnote_continuation(element, page_elements, by_index)
    if continuation:
        number, text = parsed[-1]
        parsed[-1] = (number, merge_text(text, continuation.content))
        remove_indexes.add(continuation.index)

    return [
        FootnoteDefinition(footnote_label(marker, element), marker, element.page, text, frozenset(remove_indexes))
        for marker, text in parsed
    ]


def next_footnote_continuation(
    element: Element,
    page_elements: list[Element],
    by_index: dict[int, int],
) -> Element | None:
    offset = by_index.get(element.index)
    if offset is None or offset + 1 >= len(page_elements):
        return None
    candidate = page_elements[offset + 1]
    if candidate.page != element.page or candidate.type not in BODY_TYPES:
        return None
    if FOOTNOTE_DEF_RE.match(normalize_text(candidate.content)):
        return None
    if not candidate.bbox or not is_page_bottom(candidate, page_elements):
        return None
    body_size = page_body_font_size(candidate.page, page_elements)
    if body_size and candidate.font_size and candidate.font_size >= body_size * 0.9:
        return None
    return candidate


def next_cross_page_footnote_continuation(element: Element, elements: list[Element]) -> Element | None:
    if TERMINAL_RE.search(element.content.strip()):
        return None
    candidates = [
        candidate
        for candidate in elements
        if candidate.page == element.page + 1
        and candidate.type in BODY_TYPES
        and candidate.bbox
        and is_page_bottom(candidate, elements)
        and not FOOTNOTE_DEF_RE.match(normalize_text(candidate.content))
    ]
    if not candidates:
        return None
    body_size = page_body_font_size(element.page + 1, elements)
    small = [
        candidate
        for candidate in candidates
        if not body_size or not candidate.font_size or candidate.font_size < body_size * 0.9
    ]
    if not small:
        return None
    return sorted(small, key=lambda item: (item.y0, item.index))[0]


def rewrite_footnote_references(content: str, definitions: list[FootnoteDefinition]) -> tuple[str, set[str]]:
    used: set[str] = set()
    rewritten = content
    for definition in sorted(definitions, key=lambda item: len(item.marker), reverse=True):
        if definition.marker == "*":
            patterns = [re.compile(r"(?<=\S)\*")]
        elif definition.marker == "#":
            patterns = [re.compile(r"(?<=\S)#")]
        else:
            marker = re.escape(definition.marker)
            patterns = [
                re.compile(rf"<sup>\s*{marker}\s*</sup>"),
                re.compile(rf"(?<!\d\.)(?<=[.!?;:)\"'\]”’]){marker}\b"),
            ]
        count = 0
        for pattern in patterns:
            rewritten, pattern_count = pattern.subn(f"[^{definition.number}]", rewritten)
            count += pattern_count
        if count:
            used.add(definition.number)
    return rewritten, used


def render_footnotes(footnotes: list[tuple[str, str]]) -> str:
    return "\n".join(f"[^{number}]: {normalize_text(text)}" for number, text in footnotes)


def page_body_font_size(page: int, elements: list[Element]) -> float | None:
    sizes = [
        item.font_size
        for item in elements
        if item.page == page
        and item.type in BODY_TYPES
        and item.font_size
        and item.bbox
        and not is_page_bottom(item, elements)
        and len(item.content.strip()) >= 20
    ]
    return median(sizes) if sizes else None


def is_page_furniture(element: Element, elements: list[Element], rules: DetachableBlockRules) -> bool:
    if not element.bbox:
        return False
    text = normalize_text(element.content)
    if not text:
        return False
    if element.type in {"heading", "table", "caption"}:
        return False
    if len(text) > rules.max_running_header_chars:
        return False
    if not is_page_top(element, elements, rules):
        return False
    if not looks_like_running_header(text):
        return False
    body_size = page_body_font_size(element.page, elements)
    font_ratio = rules.max_running_header_font_ratio if has_letters(text) else rules.small_font_ratio
    if body_size and element.font_size and element.font_size > body_size * font_ratio:
        return False
    return True


def is_insert_block(element: Element, elements: list[Element], rules: DetachableBlockRules) -> bool:
    if not element.bbox or element.type not in BODY_TYPES | {"list item"}:
        return False
    text = normalize_text(element.content)
    if not text:
        return False
    if not is_page_bottom_with_rules(element, elements, rules):
        return False
    body_size = page_body_font_size(element.page, elements)
    if body_size and element.font_size and element.font_size >= body_size * rules.small_font_ratio:
        return False
    return True


def looks_like_running_header(text: str) -> bool:
    if re.fullmatch(r"\d{3,4}", text):
        return True
    if re.fullmatch(r"\d{1,4}\s+\S.{0,80}", text):
        return True
    if re.fullmatch(r"\S.{0,80}\s+\d{1,4}", text):
        return True
    return False


def has_letters(text: str) -> bool:
    return any(char.isalpha() for char in text)


def is_page_top(element: Element, elements: list[Element], rules: DetachableBlockRules) -> bool:
    boxes = [item.bbox for item in elements if item.page == element.page and item.bbox]
    if not boxes or not element.bbox:
        return False
    page_bottom = min(box[1] for box in boxes)
    page_top = max(box[3] for box in boxes)
    page_height = max(1.0, page_top - page_bottom)
    return element.y0 >= page_bottom + page_height * rules.top_band_ratio


def is_page_bottom_with_rules(element: Element, elements: list[Element], rules: DetachableBlockRules) -> bool:
    boxes = [item.bbox for item in elements if item.page == element.page and item.bbox]
    if not boxes or not element.bbox:
        return False
    page_bottom = min(box[1] for box in boxes)
    page_top = max(box[3] for box in boxes)
    page_height = max(1.0, page_top - page_bottom)
    return element.y1 <= page_bottom + page_height * rules.bottom_band_ratio


def is_page_bottom(element: Element, elements: list[Element]) -> bool:
    boxes = [item.bbox for item in elements if item.page == element.page and item.bbox]
    if not boxes or not element.bbox:
        return False
    page_bottom = min(box[1] for box in boxes)
    page_top = max(box[3] for box in boxes)
    page_height = max(1.0, page_top - page_bottom)
    return element.y1 <= page_bottom + page_height * 0.5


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


def is_structured_caption(element: Element, page_elements: list[Element]) -> bool:
    if element.type != "caption" or not element.bbox:
        return False
    text = normalize_text(element.content)
    if not text:
        return False
    if not re.match(r"^(table|figure|fig\.|chart|graph|图|表)\b|^(table|figure|fig\.|chart|graph|图|表)\s*[:.]?", text, re.I):
        return False
    return any(item.type == "table" and item.page == element.page for item in page_elements)


def is_structured_figure_anchor(element: Element) -> bool:
    if element.type not in BODY_TYPES | {"list item", "heading"}:
        return False
    text = normalize_text(element.content)
    if not text:
        return False
    if len(text) > 320:
        return False
    if element.font_size and element.font_size > 10.5:
        return False
    return bool(re.match(r"^(figure|fig\.|chart|graph|diagram|图)\b", text, re.I))


def structured_diagram_fragments(
    page_items: list[Element],
    used_indexes: set[int],
    rules: DetachableBlockRules,
) -> list[Element]:
    if not any(item.type in {"table", "caption"} or is_structured_figure_anchor(item) for item in page_items):
        return []
    body_size = page_body_font_size(page_items[0].page, page_items) if page_items else None
    candidates: list[Element] = []
    for item in page_items:
        if item.index in used_indexes:
            continue
        if item.type not in BODY_TYPES | {"list item"}:
            continue
        if not item.bbox:
            continue
        text = normalize_text(item.content)
        if not text or len(text) > 60:
            continue
        if is_page_bottom_with_rules(item, page_items, rules):
            continue
        if body_size and item.font_size and item.font_size > body_size * 0.96:
            continue
        if not looks_like_diagram_fragment(text):
            continue
        candidates.append(item)
    return sorted(candidates, key=lambda item: (item.y0, item.index))


def looks_like_diagram_fragment(text: str) -> bool:
    if not text:
        return False
    if re.search(r"[.!?;:]\s*$", text):
        return False
    if re.fullmatch(r"[\d\s,]+", text):
        return True
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9()/%\-]{0,40}", text):
        return True
    if len(text.split()) <= 4 and len(text) <= 40:
        return True
    return False


def structured_caption_fragments(
    page_items: list[Element],
    used_indexes: set[int],
    structured_boxes: list[tuple[float, float, float, float]],
    rules: DetachableBlockRules,
) -> list[Element]:
    if not structured_boxes:
        return []
    body_size = page_body_font_size(page_items[0].page, page_items) if page_items else None
    candidates: list[Element] = []
    for item in page_items:
        if item.index in used_indexes:
            continue
        if item.type not in BODY_TYPES | {"list item", "caption"}:
            continue
        if not item.bbox:
            continue
        text = normalize_text(item.content)
        if not text or len(text) > 180:
            continue
        if body_size and item.font_size and item.font_size > body_size * 0.95:
            continue
        if is_page_bottom_with_rules(item, page_items, rules):
            continue
        if not bbox_near_any(item.bbox, structured_boxes, padding=120):
            continue
        if not looks_like_residual_caption(text):
            continue
        candidates.append(item)
    return sorted(candidates, key=lambda item: (item.y0, item.index))


def looks_like_residual_caption(text: str) -> bool:
    if re.match(r"^(figure|fig\.|table|chart|graph|diagram|photo|image|illustration)\b", text, re.I):
        return True
    words = text.split()
    if len(text) <= 120 and len(words) <= 16:
        if re.search(r"\d", text):
            return True
        if not TERMINAL_RE.search(text):
            return True
    return False


def bbox_near_any(
    bbox: tuple[float, float, float, float],
    others: list[tuple[float, float, float, float]],
    padding: float,
) -> bool:
    for other in others:
        vertical_gap = min(abs(bbox[1] - other[3]), abs(other[1] - bbox[3]))
        if vertical_gap > padding:
            continue
        if _bbox_overlap_ratio(bbox, other) >= 0.12:
            return True
    return False


def nearest_structured_caption(table: Element, page_elements: list[Element], used_indexes: set[int]) -> Element | None:
    if not table.bbox:
        return None
    candidates = [
        item
        for item in page_elements
        if item.index not in used_indexes
        and item.type == "caption"
        and item.bbox
        and item.page == table.page
        and _bbox_overlap_ratio(item.bbox, table.bbox) >= 0.22
        and abs(item.y0 - table.y1) <= 140
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: (abs(item.y0 - table.y1), item.index))[0]


def structured_figure_labels(anchor: Element, page_elements: list[Element], used_indexes: set[int]) -> list[Element]:
    if not anchor.bbox:
        return []
    candidates = [
        item
        for item in page_elements
        if item.index not in used_indexes
        and item.page == anchor.page
        and item.type in BODY_TYPES | {"list item"}
        and item.bbox
        and len(normalize_text(item.content)) <= 24
        and min(abs(item.y0 - anchor.y1), abs(anchor.y0 - item.y1)) <= 260
        and _bbox_overlap_ratio(item.bbox, anchor.bbox) >= 0.04
    ]
    labels: list[Element] = []
    for item in candidates:
        text = normalize_text(item.content)
        if not text:
            continue
        if re.fullmatch(r"[\d\s]+", text):
            labels.append(item)
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9()/%-]{0,24}", text):
            labels.append(item)
            continue
    return sorted(labels, key=lambda item: (item.y0, item.index))


def structured_table_notes(table: Element, page_elements: list[Element], used_indexes: set[int]) -> list[Element]:
    if not table.bbox:
        return []
    candidates = [
        item
        for item in page_elements
        if item.index not in used_indexes
        and item.page == table.page
        and item.type in {"paragraph", "text block", "list item"}
        and item.bbox
        and _bbox_overlap_ratio(item.bbox, table.bbox) >= 0.16
        and min(abs(item.y0 - table.y1), abs(table.y0 - item.y1)) <= 180
    ]
    notes: list[Element] = []
    for item in candidates:
        text = normalize_text(item.content)
        if not text:
            continue
        if looks_like_table_note(text, item):
            notes.append(item)
    return sorted(notes, key=lambda item: (item.y0, item.index))


def looks_like_table_note(text: str, element: Element) -> bool:
    prefix = text.lower()
    if prefix.startswith(("note:", "notes:", "source:", "sources:")):
        return True
    if re.match(r"^[a-z]\)", text):
        return True
    if re.match(r"^[\*\u2020]\s+", text):
        return True
    return False


def _bbox_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    left = max(a[0], b[0])
    right = min(a[2], b[2])
    if right <= left:
        return 0.0
    intersection = right - left
    base = min(a[2] - a[0], b[2] - b[0])
    if base <= 0:
        return 0.0
    return intersection / base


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


def list_item_content(raw: dict[str, Any]) -> str:
    parts: list[str] = []
    content = raw.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content)
    kids = raw.get("kids")
    if isinstance(kids, list):
        for child in kids:
            if isinstance(child, dict):
                text = _content(child)
                if text:
                    parts.append(text)
    return " ".join(parts)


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
    parser.add_argument(
        "--footnote-pairing",
        action="store_true",
        help="Pair small page-bottom footnotes with inline <sup>N</sup> references and emit GFM footnotes.",
    )
    parser.add_argument(
        "--detachable-blocks",
        action="store_true",
        help="Apply configured detachable-block rules: remove page furniture and separate insert blocks.",
    )
    args = parser.parse_args()

    markdown = adapt(
        load_elements(args.json_path, include_footnote_candidates=args.footnote_pairing or args.detachable_blocks),
        footnote_pairing=args.footnote_pairing,
        detachable_blocks=args.detachable_blocks,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
