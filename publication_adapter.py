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


TEXT_TYPES = {"paragraph", "heading", "list item", "caption", "text block", "image"}
BODY_TYPES = {"paragraph", "text block"}
BLOCK_TYPES = TEXT_TYPES | {"list", "table"}
TERMINAL_RE = re.compile(r"""[.!?;:)"'\]\}]\s*$|[。！？《》”）]""")
FOOTNOTE_DEF_RE = re.compile(r"^\s*(\d{1,3}|[*#†‡§‖¶①②③])[\).:\]]?\s+(.+)$")
DOT_ENCODED_RE = re.compile(r"\.[A-Za-z]")
# 断词标记：ASCII 连字符或软连字符 U+00AD，允许其后有被折断留下的空白。
TRAILING_HYPHEN_RE = re.compile(r"(?:-|\xad)\s*$")
# Markdown 标题前缀（`#`..`######` + 空白），合并成正文块时需要去掉。
_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+")
# 承接断词的块可能带块级前缀（标题标记或列表符号），粘连前必须剥掉，
# 否则前缀会落进词中间（`свидетельству- ет`）。
_BLOCK_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d{1,3}[.)]\s+)")
# 可承接断词的块类型：正文、标题、列表。脚注、表格、图注不在其列 —— 断词
# 不会跨到这些块上，粘连会把脚注/图注并进正文。
_WORD_TAIL_TYPES = frozenset({"paragraph", "text block", "heading", "list item", "list"})


def _starts_word_tail(text: str) -> bool:
    """True when ``text`` opens with a lowercase letter — the shape of a word
    continuation after a line break, as opposed to a new sentence or a
    numbered block that happens to follow a hyphenated fragment."""
    stripped = text.strip()
    return bool(stripped) and stripped[0].islower()

# --- Dot-encoding detection and fix -----------------------------------------


def _is_dot_encoded(text: str) -> bool:
    """Detect dot-encoded text where '.' replaces spaces between words.

    A block is dot-encoded when over 15% of its words start with a dot
    followed by a letter (e.g. ".he .market .for .fine .wine").
    """
    words = text.split()
    if len(words) < 4:
        return False
    dot_words = sum(1 for w in words if DOT_ENCODED_RE.match(w))
    return dot_words > len(words) * 0.15


def _fix_dot_encoding(text: str) -> str:
    """Decode dot-encoded spaces back to normal spaces."""
    if not _is_dot_encoded(text):
        return text

    # 1.  .letter → space+letter  (the core encoding: "." = space)
    text = re.sub(r"\.([A-Za-zÀ-ÿ])", r" \1", text)

    # 2. Handle standalone ". " between words
    parts = text.split(" . ")
    result = parts[0]
    for i in range(1, len(parts)):
        prev_words = result.rstrip().split()
        prev_word = prev_words[-1] if prev_words else ""
        next_part = parts[i]
        nxt = next_part.lstrip().split()
        next_word = nxt[0] if nxt else ""

        # Heuristics — decide if ". " is a period or a space encoding
        is_period = True
        if not next_word:
            is_period = False
        elif next_word[0].islower():
            is_period = False
        elif prev_word.endswith(",") or prev_word.endswith(";"):
            is_period = False
        elif next_word[0].isdigit() or next_word[0] in "$£€":
            is_period = False
        elif prev_word.lower() in (
            "a", "an", "the", "in", "and", "or", "nor", "but", "for", "yet",
            "so", "since", "from", "with", "than", "of", "at", "by", "to",
            "on", "into", "particularly", "including", "especially", "notably",
        ):
            is_period = False
        elif prev_word[0].isupper() and len(prev_word) > 2 and next_word[0].isupper() and len(next_word) > 2:
            is_period = False

        result += ". " + next_part if is_period else " " + next_part

    text = result

    # 3. Dot-before-digit / dollar → clean up
    text = re.sub(r"\.(\d)", r"\1", text)
    text = re.sub(r"\.(\$)", r"\1", text)

    # 4. Anchor punctuation fixes
    text = re.sub(r" \.([,.!?;:)\]>])", r"\1", text)
    text = re.sub(r" \.\(", " (", text)
    text = re.sub(r" \.([–—])", r" \1", text)
    text = re.sub(r"\.(“)", r"\1", text)
    text = re.sub(r"\.(‘)", r"\1", text)
    text = re.sub(r" \. \.", ".", text)

    # 5. Whitespace cleanup
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --- Cross-page running-header detection -------------------------------------


def _find_running_header_indices(
    elements: list[Element],
    *,
    top_band_ratio: float = 0.88,
    min_consecutive_pages: int = 2,
    y_tolerance: float = 15.0,
) -> frozenset[int]:
    """Detect repetitive page-top text spanning multiple pages.

    An element is a running header when the *same normalised text* appears
    at nearly the *same vertical position* on at least *min_consecutive_pages*
    consecutive pages and its font is smaller than regular body text.
    """
    if not elements:
        return frozenset()

    # Group by page
    by_page: dict[int, list[Element]] = {}
    for el in elements:
        by_page.setdefault(el.page, []).append(el)

    # Per-page Y extents
    y_ranges: dict[int, tuple[float, float]] = {}
    for pn, items in by_page.items():
        tops = [item.y0 for item in items if item.bbox]
        bottoms = [item.y1 for item in items if item.bbox]
        if tops and bottoms:
            y_ranges[pn] = (min(tops), max(bottoms))

    # Collect top-band candidates per page
    page_top_els: dict[int, list[tuple[int, str, float]]] = {}
    for pn, items in by_page.items():
        y_range = y_ranges.get(pn)
        if not y_range:
            continue
        page_bottom, page_top = y_range
        page_height = max(1.0, page_top - page_bottom)
        threshold = page_bottom + page_height * top_band_ratio

        candidates: list[tuple[int, str, float]] = []
        for el in items:
            if not el.bbox or not el.content.strip():
                continue
            if el.type in ("heading", "table", "caption"):
                continue
            if el.y0 < threshold:
                continue
            normalized = normalize_text(el.content)
            if len(normalized) > 90:
                continue
            candidates.append((el.index, normalized, el.y0))
        if candidates:
            page_top_els[pn] = candidates

    sorted_pages = sorted(page_top_els.keys())
    if len(sorted_pages) < min_consecutive_pages:
        return frozenset()

    # Slide window: find text that repeats at same Y on consecutive pages
    running: set[int] = set()
    for i in range(len(sorted_pages) - min_consecutive_pages + 1):
        page_window = sorted_pages[i: i + min_consecutive_pages]

        # Compare first page's candidates against subsequent pages
        first_candidates = page_top_els[page_window[0]]
        for idx, text, y_pos in first_candidates:
            all_match = True
            for other_pn in page_window[1:]:
                other = page_top_els.get(other_pn, [])
                match = any(
                    other_text == text and abs(other_y - y_pos) <= y_tolerance
                    for _, other_text, other_y in other
                )
                if not match:
                    all_match = False
                    break
            if all_match:
                running.add(idx)
                # Also add matching indices on subsequent pages
                for other_pn in page_window[1:]:
                    other = page_top_els.get(other_pn, [])
                    for oidx, otext, oy in other:
                        if otext == text and abs(oy - y_pos) <= y_tolerance:
                            running.add(oidx)

    return frozenset(running)


# --- Map-annotation font detection --------------------------------------------


MAP_ANNOTATION_FONTS = frozenset({
    "NatGeoRiddiford",
    "NatGeoDarley-Light",
    "NatGeoSternRoman",
    "NatGeoGrazzini",
    "NatGeoGrazzini-Bold",
    "NatGeoGrazzini-Italic",
    "NatGeoGrazzini-Light",
    "NatGeoFritzHighway",
    "NatGeoChamberlin",
})


CJK_BODY_FONTS = frozenset({
    "FZLTHJW",
    "Droid Sans Fallback",
    "NotoSerif-Regular",
    "Noto Sans CJK",
    "Noto Serif CJK",
    "Songti",
    "Heiti",
    "PingFang",
    "Microsoft YaHei",
    "Microsoft JhengHei",
    "SimSun",
    "SimHei",
    "Source Han",
    "Yuanti",
    "Ming",
    "Mincho",
})


def _is_map_annotation(element: Element) -> bool:
    """Check if an element is a map/diagram annotation based on font face.

    Also checks list-item children — container elements (e.g. ``type="list"``)
    often have no font of their own while their children are NatGeo annotations.
    """
    if not element.bbox:
        return False
    if element.font and any(mf in element.font for mf in MAP_ANNOTATION_FONTS):
        return True
    # Check children (list items, kids) for map-annotation fonts
    for child in _collect_children(element.raw):
        child_font = child.get("font")
        if child_font and any(mf in child_font for mf in MAP_ANNOTATION_FONTS):
            return True
    return False


def _collect_children(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Recursively collect all child dicts (kids, list items) from a raw item."""
    children: list[dict[str, Any]] = []
    stack = [raw]
    while stack:
        node = stack.pop()
        for key in ("kids", "list items"):
            for child in node.get(key, []):
                if isinstance(child, dict):
                    children.append(child)
                    stack.append(child)
    return children


# --- Core data types ---------------------------------------------------------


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
    bottom_band_ratio: float = 0.12
    small_font_ratio: float = 0.9
    max_running_header_font_ratio: float = 1.3
    max_running_header_chars: int = 90


DEFAULT_DETACHABLE_RULES = DetachableBlockRules()

# --- Loading ----------------------------------------------------------------


def _nested_images(items: list[Any]) -> list[dict]:
    """Collect image dicts nested inside container blocks (``text block`` etc.).

    opendataloader occasionally wraps an image in a ``text block`` container
    instead of emitting it as a top-level ``image``. ``_content`` flattens text
    kids but drops an image's ``source`` (which lives outside ``content``), so
    those pictures would silently vanish. This walks nested ``kids``/``list
    items`` and returns every image found below the top level.
    """
    found: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in ("kids", "list items"):
            kids = item.get(key)
            if not isinstance(kids, list):
                continue
            for child in kids:
                if not isinstance(child, dict):
                    continue
                if str(child.get("type", "")).strip() == "image":
                    found.append(child)
                else:
                    found.extend(_nested_images([child]))
    return found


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
        content = _content(item)

        # Fix dot-encoding at load time so the rest of the pipeline
        # never sees the artifact.
        if _is_dot_encoded(content):
            content = _fix_dot_encoding(content)

        # Images: source path becomes content for Markdown rendering
        if item_type == "image":
            source = item.get("source", "")
            alt = normalize_text(content) if content else "image"
            if source:
                content = f"![{alt}]({source})"
            else:
                content = f"![{alt}](image.png)"

        elements.append(
            Element(
                index=index,
                type=item_type,
                page=int(item.get("page number") or 0),
                bbox=bbox,
                content=content,
                font=item.get("font"),
                font_size=_float(item.get("font size")),
                raw=item,
            )
        )

    # opendataloader wraps a few images in `text block` containers; `_content`
    # drops their `source`, so surface them as top-level images (unique indices
    # past the top-level kid count).
    base = len(data.get("kids", []))
    for offset, nested in enumerate(_nested_images(data.get("kids", []))):
        source = nested.get("source", "")
        alt = normalize_text(_content(nested)) or "image"
        elements.append(
            Element(
                index=base + offset,
                type="image",
                page=int(nested.get("page number") or 0),
                bbox=_bbox(nested.get("bounding box")),
                content=f"![{alt}]({source})" if source else f"![{alt}](image.png)",
                font=nested.get("font"),
                font_size=_float(nested.get("font size")),
                raw=nested,
            )
        )
    return elements


# --- Main adapt function ----------------------------------------------------


def adapt(
    elements: list[Element],
    footnote_pairing: bool = False,
    detachable_blocks: bool = False,
    detachable_rules: DetachableBlockRules = DEFAULT_DETACHABLE_RULES,
    audit: list[dict[str, Any]] | None = None,
    drop_images: bool = False,
) -> str:
    if drop_images:
        # Pure-text output: page scans and plates are not represented at all.
        elements = [element for element in elements if element.type != "image"]

    # Pre-compute running-header indices (uses original ordering by page)
    running_header_indices = _find_running_header_indices(elements)

    # Filter map annotations so they don't block drop-cap pairing
    body = [e for e in elements if not _is_map_annotation(e)]

    # Repair drop caps BEFORE ordering so that the merged element
    # (first letter + rest of paragraph) has the correct bbox and
    # can be properly positioned in the column flow.
    repaired = repair_drop_caps(body, audit)

    ordered = order_elements(repaired)
    if detachable_blocks:
        ordered, removed = remove_page_furniture(ordered, detachable_rules, running_header_indices)
        ordered, structured = separate_structured_blocks(ordered, detachable_rules)
        if audit is not None:
            for block in removed:
                audit.append({
                    "action": "remove-furniture",
                    "page": block.page,
                    "kind": block.kind,
                    "detail": _snippet(block.content),
                })
            for block in structured:
                audit.append({
                    "action": "structured-block",
                    "page": block.page,
                    "kind": block.kind,
                    "detail": _snippet(block.title),
                })
    else:
        structured = []
    repaired = ordered
    if footnote_pairing:
        repaired, footnotes = pair_footnotes(repaired, residual_footnotes=detachable_blocks)
    else:
        footnotes = []
    if detachable_blocks:
        repaired, detached = separate_insert_blocks(repaired, detachable_rules)
    else:
        detached = []
    if audit is not None:
        for block in detached:
            audit.append({
                "action": "detach-insert",
                "page": block.page,
                "kind": block.kind,
                "detail": _snippet(block.content),
            })
        for footnote in footnotes:
            audit.append({
                "action": "footnote-pair",
                "page": footnote.page,
                "detail": _snippet(footnote.text),
            })
    blocks = render_blocks(repaired, audit)
    if footnotes:
        blocks.append(render_footnotes(footnotes))
    if structured:
        blocks.append(render_structured_blocks(structured))
    if detached:
        blocks.append(render_detached_blocks(detached))
    return "\n\n".join(block for block in blocks if block.strip()).strip() + "\n"


# --- Page furniture / running headers / inserts -----------------------------


def remove_page_furniture(
    elements: list[Element],
    rules: DetachableBlockRules,
    running_header_indices: frozenset[int] = frozenset(),
) -> tuple[list[Element], list[DetachedBlock]]:
    kept: list[Element] = []
    removed: list[DetachedBlock] = []
    for element in elements:
        if element.index in running_header_indices:
            removed.append(DetachedBlock("page-furniture", element.page, element.content, frozenset({element.index})))
        elif looks_like_page_number(element.content):
            removed.append(DetachedBlock("page-furniture", element.page, element.content, frozenset({element.index})))
        elif is_page_furniture(element, elements, rules):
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
        # Only tables are separated into structured blocks. Image elements stay
        # in the reading flow (rendered as `![alt](source)`), so a photo-heavy
        # book keeps its pictures inline with their captions instead of turning
        # each image into an empty "Table pN" block.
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


# --- Footnote pairing -------------------------------------------------------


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
    if marker in ("†", "‡", "§", "‖", "¶"):
        return f"p{element.page}-sym{ord(marker)}"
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
    # Continues a footnote across a page break even when the first part
    # ends with terminal punctuation — many real footnotes wrap mid-sentence
    # across a page boundary.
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


# --- Font size helpers ------------------------------------------------------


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


def median_body_font_size(elements: list[Element]) -> float | None:
    """Estimate overall body-font size across all pages."""
    sizes = [
        item.font_size
        for item in elements
        if item.type in BODY_TYPES and item.font_size and item.font_size > 6
    ]
    return median(sizes) if sizes else None


def _infer_heading_level(element: Element, body_median: float) -> int:
    """Infer heading level from font-size ratio when JSON metadata is absent."""
    if not element.font_size or body_median <= 0:
        return 2
    ratio = element.font_size / body_median
    if ratio >= 2.2:
        return 1
    if ratio >= 1.6:
        return 2
    if ratio >= 1.25:
        return 3
    if ratio >= 1.05:
        return 4
    return 5


# --- Page furniture helpers -------------------------------------------------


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
    # Catch page-top decorative headers by font signature
    # (Didot-HTF-L06-Light at ~8-9pt is the running header font
    # used throughout the Sotheby's Wine book).
    if (
        element.font
        and any(f in element.font for f in ("Didot-HTF-L06-Light", "Didot-HTF-L06-Light", "WhitneyCondensed-Book"))
        and element.font_size is not None
        and 6 < element.font_size < 10
    ):
        return True
    if not looks_like_running_header(text):
        return False
    body_size = page_body_font_size(element.page, elements)
    font_ratio = rules.max_running_header_font_ratio if has_letters(text) else rules.small_font_ratio
    if body_size and element.font_size and element.font_size > body_size * font_ratio:
        return False
    return True


def is_image_caption(element: Element, elements: list[Element]) -> bool:
    """True when small page-bottom text sits on a page that carries an image.

    Photo captions (a credit line under a picture) are smaller than body text
    and often land in the page's bottom band, which would otherwise misclassify
    them as footnotes/sidebar inserts. In a photo-heavy book a spread that has
    an image treats its bottom small text as a caption, not a sidebar insert:
    the caption belongs in the reading flow beside its picture. Proximity-based
    matching does not work here because a two-page spread can put the image on
    one page and its credit on the other, and a full-bleed photo can end well
    above a bottom-margin caption.
    """
    if not element.bbox:
        return False
    return any(
        other.page == element.page and other.type == "image" and other.bbox
        for other in elements
    )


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
    if is_image_caption(element, elements):
        return False
    return True


# --- Mid-page column-insert detection ---------------------------------------


_COLUMN_INSERT_YEARS_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}s?\b(?:[–—]|$))"
    r"|(?:^RECENT\s)"
    r"|(?:\b(?:19|20)\d{2}\s+The\s)"
)
_MIN_INSERT_CHARS = 400


def _is_column_insert(element: Element, elements: list[Element]) -> bool:
    """Detect mid-page inserts / sidebars that break the column flow.

    These are text blocks that sit within a column (not full-width) but
    are structurally separate from the surrounding narrative — e.g. a
    vintage-year table, a data summary, or a sidebar list.

    Detection heuristics (any one triggers):
      - Element type is ``"text block"`` (not ``"paragraph"``) AND has
        no font metadata (opendataloader's signal for an irregular block)
      - Content contains year-range patterns (``2018 The proverbial``)
        AND is longer than ``_MIN_INSERT_CHARS``
    """
    if not element.bbox:
        return False
    text = normalize_text(element.content)
    if not text or len(text) < 80:
        return False

    # Signal 1: type == "text block" with no font metadata
    if element.type == "text block" and element.font is None and element.font_size is None:
        return len(text) >= _MIN_INSERT_CHARS

    # Signal 2: year-pattern content that looks like a data table / sidebar
    if len(text) >= _MIN_INSERT_CHARS and _COLUMN_INSERT_YEARS_RE.search(text):
        return True

    return False


def looks_like_running_header(text: str) -> bool:
    if re.fullmatch(r"\d{3,4}", text):
        return True
    if re.fullmatch(r"\d{1,4}\s+\S.{0,80}", text):
        return True
    if re.fullmatch(r"\S.{0,80}\s+\d{1,4}", text):
        return True
    return False


_PAGE_NUMBER_RE = re.compile(r"\d{1,4}\s+\d{1,4}")


def looks_like_page_number(text: str) -> bool:
    """True for a standalone spread page number like '086 087' or '384 385'.

    These are two space-separated integers (the two printed page numbers of a
    two-page spread). They are emitted as both ``heading`` and ``paragraph``
    elements, so detection is type-independent and lives outside
    :func:`is_page_furniture`, which deliberately skips headings.
    """
    return bool(_PAGE_NUMBER_RE.fullmatch(normalize_text(text)))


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
    # Bottom 15% of the page is considered "page bottom"
    # (tight enough to catch footnotes, loose enough for tall footnote blocks)
    return element.y1 <= page_bottom + page_height * 0.15


# --- Ordering: spatial grid inference ---------------------------------------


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
    """Order elements on a single page into visual reading order.

    Pipeline:
      1. Remove map-annotation elements (font-based).
      2. Remove column inserts (``_is_column_insert``) → appended at page end.
      3. Split remaining elements into horizontal bands.
      4. Within each band, infer the column grid (``_detect_grid``).
      5. If grid found → sort by column then top→bottom.
      6. If no grid   → XY topological sort.
      7. Independent blocks (sidebars, panels) detected and appended
         after the main text-flow of each band.
      8. Column inserts appended at the very end of the page.
    """
    body = [e for e in elements if not _is_map_annotation(e)]

    # Map-heavy pages → XY sort
    map_ratio = 1.0 - len(body) / max(len(elements), 1)
    if map_ratio >= 0.6:
        return _order_xy_topological(body)

    # Separate column inserts (sidebars, data tables) from the main flow
    inserts: list[Element] = []
    main_body: list[Element] = []
    for el in body:
        if _is_column_insert(el, body):
            inserts.append(el)
        else:
            main_body.append(el)

    bands = _split_page_bands(main_body)
    result: list[Element] = []

    for band_els in bands:
        band_body = [e for e in band_els if not _is_map_annotation(e)]
        if not band_body:
            continue

        grid = _detect_grid(band_body)
        if grid:
            ordered_main, independent = _order_by_grid(band_body, grid)
            result.extend(ordered_main)
            if independent:
                indep_sorted = sorted(
                    independent,
                    key=lambda e: (-e.y0 if e.bbox else 0, e.x0 if e.bbox else 0, e.index),
                )
                result.extend(indep_sorted)
        else:
            result.extend(_order_xy_topological(band_body))

    # Append column inserts at the page end, sorted top→bottom
    if inserts:
        inserts_sorted = sorted(
            inserts,
            key=lambda e: (-e.y0 if e.bbox else 0, e.x0 if e.bbox else 0, e.index),
        )
        result.extend(inserts_sorted)

    return result


# --- Grid detection via vertical-gutter scanning ----------------------------


class _ColumnGrid:
    """Describes an inferred column grid on the page (or page band)."""

    __slots__ = ("x0", "x1", "centers", "gutters")

    def __init__(
        self,
        x0: float,                     # left edge of the grid
        x1: float,                     # right edge
        centers: list[float],          # N column X-centers
        gutters: list[tuple[float, float]],  # (x0, x1) of each gutter
    ) -> None:
        self.x0 = x0
        self.x1 = x1
        self.centers = centers
        self.gutters = gutters

    @property
    def n(self) -> int:
        return len(self.centers)

    def column_for_x(self, cx: float) -> int | None:
        """Return the column index (0-based) that *cx* falls into."""
        if self.n == 0:
            return None
        distances = [(abs(cx - c), i) for i, c in enumerate(self.centers)]
        return min(distances, key=lambda p: p[0])[1]

    def best_column_for_bbox(
        self, x0: float, x1: float
    ) -> tuple[int | None, float]:
        """Return (col_index, overlap_ratio) of the column that has the
        most X-overlap with the given bbox.

        Uses overlap rather than center-distance so that centered
        display elements (e.g. 'Soil' spanning x=297-360) are not
        mis-assigned to the adjacent column.
        """
        best_idx: int | None = None
        best_overlap = 0.0
        n = self.n
        # Compute column boundaries: midpoints between centers,
        # with edges at self.x0 / self.x1
        boundaries = [self.x0]
        for i in range(n - 1):
            boundaries.append((self.centers[i] + self.centers[i + 1]) / 2.0)
        boundaries.append(self.x1)
        el_w = max(x1 - x0, 1.0)

        for i in range(n):
            col_left = boundaries[i]
            col_right = boundaries[i + 1]
            overlap = max(0.0, min(x1, col_right) - max(x0, col_left))
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = i

        if best_idx is not None:
            return best_idx, best_overlap / el_w
        return 0, 0.0


def _detect_grid(elements: list[Element]) -> _ColumnGrid | None:
    """Detect column grid by scanning for vertical gutters (empty X-bands).

    How it works:
      1. Build an X-occupancy histogram from all body-text bboxes.
      2. Find zero-occupancy bins that are wide enough → gutters.
      3. The bands between gutters → columns.
      4. Returns ``None`` when only one column is found or the grid is
         unreliable (too few elements, inconsistent column widths).

    This is *significantly* more robust than X-clustering element start
    positions, especially for DK-style layouts where a sidebar or figure
    label may start at an arbitrary X position that does not align with
    any column grid.
    """
    candidates = [
        item
        for item in elements
        if item.bbox
        and item.type in BODY_TYPES
        and item.font_size
        and item.font_size >= 6.5
    ]
    if len(candidates) < 4:
        return None

    # ── Robust page extents ────────────────────────────────────────
    # Running headers / margin notes inflate page_x1 and break the
    # narrow-element threshold.  Use percentile trimming on the
    # candidates' X-range to get a page-body width (15 % / 85 % so
    # that even with ~10 elements a single outlier is excluded).
    x0s = sorted(item.x0 for item in candidates)
    x1s = sorted(item.x1 for item in candidates)
    n_c = len(candidates)
    lo_idx = max(0, min(n_c - 1, int(n_c * 0.15)))
    hi_idx = max(0, min(n_c - 1, int(n_c * 0.85)))
    page_x0 = max(0.0, x0s[lo_idx])
    page_x1 = max(page_x0 + 20.0, x1s[hi_idx])
    page_width = max(1.0, page_x1 - page_x0)

    # ── Build occupancy histogram ──────────────────────────────────
    # Use *narrow* body-text elements only (width < 62 % of page,
    # width >= 60 pt, font-size not grossly larger than body).
    # This excludes: full-width paragraphs (span columns), very short
    # subheadings/labels (bridge gutters), and display headings
    # ("Soil" at 38 pt crosses between columns).
    body_font = median(
        [item.font_size for item in candidates if item.font_size]
    ) if candidates else 10.0
    useful_candidates = [
        item for item in candidates
        if item.width <= page_width * 0.62
        and item.width >= 60.0
        and item.font_size is not None
        and item.font_size <= body_font * 2.2
    ]
    if len(useful_candidates) < 4:
        useful_candidates = [
            item for item in candidates
            if item.width <= page_width * 0.62
            and item.font_size is not None
            and item.font_size <= body_font * 2.2
        ]
    if len(useful_candidates) < 4:
        useful_candidates = [
            item for item in candidates if item.width <= page_width * 0.62
        ]
    if len(useful_candidates) < 4:
        useful_candidates = candidates

    BIN_SIZE = 2.0
    nbins = int(page_width / BIN_SIZE) + 1
    occupancy = [0.0] * nbins

    for item in useful_candidates:
        left = max(0, int((item.x0 - page_x0) / BIN_SIZE))
        right = min(nbins - 1, int((item.x1 - page_x0) / BIN_SIZE))
        for b in range(left, right + 1):
            occupancy[b] += 1.0

    # Find gutter candidates: consecutive bins with occupancy == 0
    min_gutter_width = BIN_SIZE * 3  # ~6pt — any narrower isn't a real gutter
    min_column_width = page_width * 0.08  # ~8% of page — narrower isn't real

    in_gutter = False
    gutters: list[tuple[float, float]] = []
    gutter_start = 0
    for b in range(nbins):
        if occupancy[b] == 0:
            if not in_gutter:
                in_gutter = True
                gutter_start = b
        else:
            if in_gutter:
                g_width = (b - gutter_start) * BIN_SIZE
                if g_width >= min_gutter_width:
                    gx0 = page_x0 + gutter_start * BIN_SIZE
                    gx1 = page_x0 + b * BIN_SIZE
                    gutters.append((gx0, gx1))
                in_gutter = False

    if in_gutter:
        g_width = (nbins - gutter_start) * BIN_SIZE
        if g_width >= min_gutter_width:
            gx0 = page_x0 + gutter_start * BIN_SIZE
            gutters.append((gx0, page_x1))

    # Filter gutters at page edges — only interior gutters count
    interior_gutters = [
        g for g in gutters if g[0] > page_x0 + 5 and g[1] < page_x1 - 5
    ]

    # Build columns from bands between gutters
    boundaries = [page_x0]
    for g in interior_gutters:
        boundaries.append(g[0])
        boundaries.append(g[1])
    boundaries.append(page_x1)

    columns: list[tuple[float, float]] = []
    for i in range(0, len(boundaries) - 1, 2):
        cx0 = boundaries[i]
        cx1 = boundaries[i + 1]
        if cx1 - cx0 >= min_column_width:
            columns.append((cx0, cx1))

    if len(columns) < 2:
        return None

    centers = [(cx0 + cx1) / 2.0 for cx0, cx1 in columns]

    # Consistency check: column widths shouldn't vary too wildly
    col_widths = [c[1] - c[0] for c in columns]
    max_w = max(col_widths)
    min_w = min(col_widths)
    if min_w > 0 and max_w / min_w > 3.0:
        return None

    return _ColumnGrid(
        x0=page_x0,
        x1=page_x1,
        centers=centers,
        gutters=interior_gutters,
    )


# --- Band splitting ---------------------------------------------------------


def _split_page_bands(elements: list[Element]) -> list[list[Element]]:
    """Split page elements into horizontal bands separated by full-width
    structural elements or large Y-gaps.

    A *band boundary* is one of:
      - A heading (except probable drop-caps)
      - A table
      - A caption that spans the page width
      - A Y gap > 18pt between consecutive body-text items

    Each band is independently grid-ordered, which naturally handles
    mixed layouts (full-heading → 3-column body → full-width figure →
    2-column body → full-width table note).
    """
    if not elements:
        return []

    sorted_y = sorted(elements, key=lambda e: (-e.y0 if e.bbox else 0, e.index))
    bands: list[list[Element]] = []
    current: list[Element] = []
    gap = 18.0

    def _is_real_heading(el: Element) -> bool:
        if el.type != "heading":
            return False
        # Drop cap (single oversized char) is NOT a heading boundary
        if len(el.content.strip()) == 1 and el.font_size is not None and el.font_size >= 18:
            return False
        # Only h1-h3 break bands — h4/h5/h6 subheadings stay embedded
        # in the column flow (common in DK/encyclopedia layouts).
        raw_level = el.raw.get("heading level")
        if raw_level is not None:
            return int(raw_level) <= 3
        # Without metadata, use font-size heuristic
        body_median = median_body_font_size([el]) or 10.0
        return el.font_size is not None and el.font_size >= body_median * 1.4

    for el in sorted_y:
        # Images stay in their band — they are NOT band boundaries so that
        # figure-zone logic can group them with nearby captions.
        is_boundary = _is_real_heading(el) or el.type in ("table",)

        if is_boundary and current:
            bands.append(current)
            current = []
        current.append(el)
        if is_boundary:
            bands.append(current)
            current = []

    if current:
        bands.append(current)

    # If only one band, try Y-gap splitting
    if len(bands) <= 1:
        bands = []
        current = []
        for el in sorted_y:
            if current and el.bbox and current[-1].bbox:
                prev_bottom = current[-1].y1
                curr_top = el.y0
                if curr_top - prev_bottom > gap:
                    if any(e.type in BODY_TYPES for e in current):
                        bands.append(current)
                        current = []
            current.append(el)
        if current:
            bands.append(current)

    return bands if len(bands) > 1 else [elements]


# --- Grid-ordering with independent-block detection -------------------------


def _order_by_grid(
    elements: list[Element],
    grid: _ColumnGrid,
) -> tuple[list[Element], list[Element]]:
    """Order elements by column grid, returning (main_flow, independent_blocks).

    *Main flow*: elements assigned to columns, sorted top→bottom per column,
    columns output left→right.

    *Independent blocks*: elements whose bbox is narrower than the average
    column width or sits partly in a gutter → likely sidebar, figure panel,
    or diagram label.  Placed **after** the main flow of this band.
    """
    n = grid.n
    col_main: list[list[Element]] = [[] for _ in range(n)]
    independent: list[Element] = []
    before_main: list[Element] = []
    after_main: list[Element] = []
    passthrough: list[Element] = []

    avg_col_w = (grid.x1 - grid.x0) / n if n > 0 else 100.0
    bbox_items = [e for e in elements if e.bbox]

    def _straddles_gutter(el: Element) -> bool:
        """True when the element crosses a gutter."""
        el_x0, el_x1 = el.x0, el.x1
        for gx0, gx1 in grid.gutters:
            if el_x0 < gx0 and el_x1 > gx1:
                return True
            overlap = max(0.0, min(el_x1, gx1) - max(el_x0, gx0))
            if overlap > el.width * 0.3:
                return True
        return False

    # Compute band Y-range from all elements
    band_top = max(e.y0 for e in bbox_items) if bbox_items else 0.0
    band_bot = min(e.y1 for e in bbox_items) if bbox_items else 0.0
    band_mid = (band_top + band_bot) / 2.0 if bbox_items else 0.0

    for item in elements:
        if not item.bbox or item.type in ("table", "image"):
            passthrough.append(item)
            continue

        # Full-width → before or after the column block based on
        # whether the element sits in the upper or lower half of
        # the band. (Uses midpoint to avoid false negatives from
        # running headers at the extreme band top.)
        if is_full_width(item, elements):
            if item.y0 >= band_mid:
                before_main.append(item)
            else:
                after_main.append(item)
            continue

        # Gutter-straddling element: spans across a gutter (e.g.
        # a centered display heading).  Treat like full-width.
        if grid.gutters and _straddles_gutter(item):
            if item.y0 >= band_mid:
                before_main.append(item)
            else:
                after_main.append(item)
            continue

        # Detect independent block: narrower than 55% of a column
        # AND sits mostly in a gutter (little overlap with any column).
        # Captions and list items are NEVER independent —
        # they belong in the flow with their surrounding text.
        col_idx, overlap_ratio = grid.best_column_for_bbox(item.x0, item.x1)
        if col_idx is None:
            col_idx = 0

        if (
            item.type not in ("caption", "list item")
            and item.width < avg_col_w * 0.55
            and overlap_ratio < 0.2
        ):
            independent.append(item)
            continue

        # Assign to best-overlap column
        col_main[col_idx].append(item)

    def _pos_key(el: Element) -> tuple:
        return (-el.y1, el.x0, el.index)

    main_flow: list[Element] = []
    main_flow.extend(sorted(before_main, key=_pos_key))
    for c in col_main:
        main_flow.extend(sorted(c, key=_pos_key))
    # Sort passthrough by visual position, not index
    main_flow.extend(sorted(passthrough, key=_pos_key))
    main_flow.extend(sorted(after_main, key=_pos_key))

    return main_flow, independent


def _order_xy_topological(elements: list[Element]) -> list[Element]:
    """Topological sort by visual reading order (top→bottom, left→right)."""
    def _key(el: Element) -> tuple:
        if el.bbox:
            return (-el.y1, el.x0, el.index)
        return (0, 0, el.index)
    return sorted(elements, key=_key)


# --- Drop-cap repair --------------------------------------------------------


def repair_drop_caps(elements: list[Element], audit: list[dict[str, Any]] | None = None) -> list[Element]:
    repaired: list[Element] = []
    skip_indices: set[int] = set()
    for idx, current in enumerate(elements):
        if current.index in skip_indices:
            continue
        # Check if this looks like a drop cap candidate
        if not current.bbox or current.type not in TEXT_TYPES:
            repaired.append(current)
            continue
        if len(current.content.strip()) != 1:
            repaired.append(current)
            continue
        # Scan forward past non-body elements to find the body paragraph
        # this drop cap belongs to (intervening map annotations break
        # simple adjacency).
        matched = False
        scan_limit = min(idx + 15, len(elements))
        for j in range(idx + 1, scan_limit):
            candidate = elements[j]
            if candidate.page != current.page:
                break
            if candidate.type in ("heading", "table", "image"):
                break
            if candidate.type not in BODY_TYPES:
                continue
            if candidate.index in skip_indices:
                continue
            if is_drop_cap(current, candidate):
                merged = replace(candidate, content=join_drop_cap(current.content, candidate.content))
                repaired.append(merged)
                skip_indices.add(candidate.index)
                matched = True
                if audit is not None:
                    audit.append({
                        "action": "drop-cap",
                        "page": current.page,
                        "detail": _snippet(current.content) + " ⇥ " + _snippet(candidate.content),
                    })
                break
            # Found body text but not a drop cap match — keep scanning
            # (e.g. "I" should match "n terms", not "Liebfraumilch")
        if not matched:
            repaired.append(current)
    return repaired


def is_drop_cap(first: Element, second: Element) -> bool:
    if first.page != second.page or not first.bbox or not second.bbox:
        return False
    if first.type not in TEXT_TYPES or second.type not in BODY_TYPES:
        return False
    if not first.font_size or not second.font_size:
        return False
    if first.font_size < second.font_size * 1.8:
        return False
    if first.x0 > second.x0 + 12:
        return False
    # The body text must start close to the drop cap's right edge
    # (same-column adjacency, not cross-column).
    if second.x0 - first.x1 > 60:
        return False
    # Latin drop cap: single character, tightly overlapped
    if first.content.strip().isalpha():
        if len(first.content.strip()) == 1:
            return vertical_overlap(first.bbox, second.bbox) > 0
        return False
    # CJK drop cap: single CJK character, may not have vertical overlap
    if len(first.content.strip()) == 1:
        # CJK drop caps can float above the paragraph without overlap
        # Accept if the drop cap bottom is within 30px of the body top
        if first.y1 >= second.y0 - 30:
            return True
    return False


# --- Rendering ---------------------------------------------------------------


def _snippet(text: str, limit: int = 40) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_blocks(elements: list[Element], audit: list[dict[str, Any]] | None = None) -> list[str]:
    blocks: list[str] = []
    body_median = median_body_font_size(elements)
    previous: Element | None = None
    for element in elements:
        # TOC runs must be split on the RAW content: CJK space收敛 (applied by
        # normalize_text inside render_element) would otherwise strip the
        # 标题↔页码 separator before we can detect the page-number boundaries.
        toc_parts = _split_toc_entries(element.content) if element.type in BODY_TYPES else []
        if toc_parts:
            blocks.extend(toc_parts)
            previous = replace(element, content=element.content)
            if audit is not None:
                audit.append({
                    "action": "toc-split",
                    "page": element.page,
                    "entries": len(toc_parts),
                    "detail": _snippet(element.content),
                })
            continue

        rendered = render_element(element, body_median)
        if not rendered:
            continue

        # Glossary runs split into entries and re-merged into the surrounding
        # paragraph flow.
        glossary_parts = _split_glossary_entries(rendered) if element.type in BODY_TYPES else []

        if glossary_parts:
            for part in glossary_parts:
                if previous and should_merge_paragraph(previous, element) and blocks:
                    blocks[-1] = merge_text(blocks[-1], part)
                else:
                    blocks.append(part)
                previous = replace(element, content=part)
        else:
            if previous and should_merge_paragraph(previous, element) and blocks:
                if audit is not None:
                    audit.append({
                        "action": "merge",
                        "page": element.page,
                        "kind": "cross-page" if previous.page != element.page else "within-page",
                        "detail": _snippet(blocks[-1]) + " ⇥ " + _snippet(rendered),
                    })
                blocks[-1] = merge_text(blocks[-1], rendered)
            else:
                blocks.append(rendered)
            previous = replace(element, content=rendered)
    return blocks


def render_element(element: Element, body_median: float | None = None) -> str:
    if element.type == "image":
        # Images already have Markdown image syntax in content from load_elements
        return element.content.strip()

    if element.type == "table":
        return render_table(element.raw)

    if element.type == "list":
        return render_list(element.raw)

    text = normalize_text(element.content)
    if not text:
        return ""

    if element.type == "heading":
        raw_level = element.raw.get("heading level")
        if raw_level:
            level = int(raw_level)
        elif body_median is not None:
            level = _infer_heading_level(element, body_median)
        else:
            level = 2
        level = min(max(level, 1), 6)
        return f"{'#' * level} {text}"

    if element.type == "list item":
        return f"- {text}"

    if element.type == "caption":
        return f"> {text}"

    if element.type == "paragraph" and is_scene_break(text):
        # U+2217 asterisk operator: a literal dinkus that survives Markdown
        # parsers AND pandoc's docx writer (bare '* * *' is dropped there).
        return "∗ ∗ ∗"

    return text


# --- Structured-block helpers ------------------------------------------------


def is_structured_caption(element: Element, page_elements: list[Element]) -> bool:
    if element.type not in ("caption",) or not element.bbox:
        return False
    text = normalize_text(element.content)
    if not text:
        return False
    # Match: Table 1. / Figure 2-3 / Fig. 4 / 图 1 / 表 1 /
    #        照片 / 插图 / 示意图 / 表格
    if not re.match(
        r"^("
        r"table|figure|fig\.|chart|graph|diagram|photo|image|illustration|"
        r"图|表|照片|插图|示意图|图表|插画|图示"
        r")\b",
        text, re.I,
    ):
        return False
    return any(item.type in ("table", "image") and item.page == element.page for item in page_elements)


def is_structured_figure_anchor(element: Element) -> bool:
    if element.type not in BODY_TYPES | {"list item", "heading", "image"}:
        return False
    text = normalize_text(element.content)
    if not text:
        return False
    if len(text) > 320:
        return False
    if element.font_size and element.font_size > 10.5:
        return False
    return bool(re.match(r"^(figure|fig\.|chart|graph|diagram|图|图表|示意图|插画|图示|照片|插图)\b", text, re.I))


def structured_diagram_fragments(
    page_items: list[Element],
    used_indexes: set[int],
    rules: DetachableBlockRules,
) -> list[Element]:
    if not any(item.type in {"table", "caption", "image"} or is_structured_figure_anchor(item) for item in page_items):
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
    # Captions / labels with typical endings → NOT diagram fragments
    if re.search(r"[.!?;:]\s*$", text):
        return False
    # Explicit figure/table/chart references → NOT fragments
    if re.match(r"^(figure|fig\.|table|chart|graph|diagram|photo|image|illustration|"
                r"图|表|照片|插图|示意图)\b", text, re.I):
        return False
    # Pure digits
    if re.fullmatch(r"[\d\s,]+", text):
        return True
    # Single-word fragment
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9()/%\-]{0,20}", text):
        return True
    # Very short labels (≤4 words) — but NOT when it looks like a sentence fragment
    if len(text.split()) <= 4 and len(text) <= 40:
        # Exclude text that starts with a capital letter followed by more words
        # (likely a real sentence, not a map label)
        if re.match(r"^[A-Z][a-z]{3,}\s+", text):
            return False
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
    if re.match(r"^(figure|fig\.|table|chart|graph|diagram|photo|image|illustration|"
                r"图|表|照片|插图|示意图|插画|图示)\b", text, re.I):
        return True
    words = text.split()
    if len(text) <= 120 and len(words) <= 16:
        if re.search(r"\d", text):
            # Require at least 2 digits (e.g. "Figure 12", "1950 to 2000")
            # OR the text ends without terminal punctuation (typical label style)
            if len(re.findall(r"\d+", text)) >= 2 or not TERMINAL_RE.search(text):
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
    if re.match(r"^[\*†]\s+", text):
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


def should_merge_paragraph(previous: Element, current: Element) -> bool:
    """Whether ``current`` continues the paragraph opened by ``previous``.

    Merges both within a page (line reflow / vertical-text residual) and across
    an adjacent page boundary; a gap of 2+ pages never merges.
    """
    if current.page - previous.page > 1:
        return False
    # A fragment ending inside a word (trailing hyphen or soft hyphen) is
    # continued by the next element whatever the engine called it: a break in
    # the middle of a word cannot be a block boundary, so the type, font and
    # geometry guards do not apply. Require a lowercase tail so that a
    # continuation lost at a page break is not glued onto unrelated text.
    word_tail = (
        previous.type in _WORD_TAIL_TYPES
        and current.type in _WORD_TAIL_TYPES
        and TRAILING_HYPHEN_RE.search(previous.content)
        and _starts_word_tail(current.content)
    )
    if word_tail:
        if previous.page == current.page:
            return True
        # Across a page boundary the geometry guards no longer apply either
        # (the two coordinate systems are unrelated), so the column width is
        # the only remaining evidence that this is the same line of text.
        return _same_column_width(previous, current)
    if previous.type not in BODY_TYPES or current.type not in BODY_TYPES:
        return False
    if previous.content.startswith("#") or current.content.startswith("#"):
        return False
    if TERMINAL_RE.search(previous.content.strip()):
        return False
    if previous.font_size and current.font_size and abs(previous.font_size - current.font_size) > 2.5:
        return False
    # Relax font-match for CJK vs Latin: paragraphs can switch between
    # a CJK font and a Latin font mid-flow (the PDF engine uses different
    # font faces for CJK and Latin glyphs in the same paragraph).
    if previous.font and current.font and previous.font != current.font:
        prev_is_cjk = _is_cjk_font(previous)
        curr_is_cjk = _is_cjk_font(current)
        if not (prev_is_cjk != curr_is_cjk and _same_body_font_ratio(previous.font_size, current.font_size)):
            return False
    if previous.page == current.page:
        # Within a page, require geometric reading-flow adjacency — a merged
        # pair must sit on the same line or on consecutive lines of the same
        # column, otherwise we'd glue scattered infographic callouts.
        if previous.bbox and current.bbox and not _is_reading_adjacent(previous, current):
            return False
    elif previous.bbox and current.bbox:
        # Cross-page: bboxes live in different coordinate systems, so fall
        # back to a width-compatibility guard.
        if not _same_column_width(previous, current):
            return False
    return True


def _same_column_width(previous: Element, current: Element) -> bool:
    """Whether two fragments are wide enough alike to share a text column.

    The only usable evidence across a page boundary, where the two bboxes live
    in different coordinate systems.
    """
    width_base = max(previous.width, current.width, 1.0)
    return abs(previous.width - current.width) / width_base <= 0.28


def _is_reading_adjacent(previous: Element, current: Element) -> bool:
    """Whether ``current`` immediately follows ``previous`` in reading flow.

    Continuation requires geometric closeness: either the same visual line
    (small horizontal gap — e.g. a line-wrap split ``3.87`` → ``万亿``), or
    the next line of the same column (small edge-to-edge gap with horizontal
    overlap). Scattered infographic fragments fail both and are never merged.

    Line-to-line adjacency is measured edge-to-edge in *either* vertical
    direction, so text layers that run bottom-up (``current`` sits above
    ``previous``, as in scanned books whose page box is rotated) follow the
    same rule as top-down ones.
    """
    previous_height = previous.y1 - previous.y0
    current_height = current.y1 - current.y0
    y_overlap = vertical_overlap(previous.bbox, current.bbox)
    if y_overlap > 0 and y_overlap >= 0.5 * min(previous_height, current_height):
        # Same visual line: the fragments share most of their line box, so
        # the only gap left to close is horizontal. Consecutive lines whose
        # boxes merely touch must not take this branch — their horizontal gap
        # spans the column and would never match.
        gap = current.x0 - previous.x1
        return -8.0 <= gap <= 15.0
    y_gap = current.y0 - previous.y1
    if y_gap >= 0:
        # Normal flow: current starts below previous's last line.
        if y_gap > 30.0:
            return False
        return _bbox_overlap_ratio(previous.bbox, current.bbox) > 0.3
    # Bottom-up flow: current's top sits above previous's bottom. Either the
    # page box is rotated (the whole text layer reads bottom-up, as in scanned
    # books) or a tall fragment's bbox reaches up past the previous line
    # (e.g. `正式通过` → `《广东省…》`). Both are consecutive lines, so the
    # boxes must overlap or nearly touch; a blank line between them (a gap of
    # roughly one line box) is a paragraph break, not a continuation.
    #
    # The allowance is a fraction of a *line* box, never of the fragment
    # height: two multi-line fragments separated by a blank line would slip
    # through a height-scaled threshold and lose their paragraph break.
    gap = max(previous.y0, current.y0) - min(previous.y1, current.y1)
    line_box = min(previous_height, current_height)
    for size in (previous.font_size, current.font_size):
        if size:
            line_box = min(line_box, size)
    if gap > 0.5 * line_box:
        return False
    if -gap > 20.0:
        return False
    return _bbox_overlap_ratio(previous.bbox, current.bbox) > 0.85


def _is_cjk_font(element: Element) -> bool:
    if not element.font:
        return False
    return any(cjk_font in element.font for cjk_font in CJK_BODY_FONTS)


def _same_body_font_ratio(a: float | None, b: float | None) -> bool:
    """Check if two font sizes are within a reasonable ratio (CJK vs Latin body mix)."""
    if not a or not b:
        return True
    ratio = max(a, b) / min(a, b)
    return ratio < 1.25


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

    # Detect ordered list via numbering style
    numbering = raw.get("numbering style")
    is_ordered = bool(numbering and str(numbering).strip().lower() in (
        "arabic numbers", "roman numbers", "lower roman numbers",
        "upper roman numbers", "alpha numbers", "lower alpha numbers",
    ))

    lines = []
    for idx, item in enumerate(items, start=1):
        raw_text = _content(item)
        text = _split_toc_item(raw_text) or normalize_text(raw_text)
        if text:
            if is_ordered:
                lines.append(f"{idx}. {text}")
            else:
                lines.append(f"- {text}")
    return "\n".join(lines)


# --- Text utilities ---------------------------------------------------------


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
    return _cjk_aware_join(parts)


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
    return _cjk_aware_join(parts)


# --- Glossary-entry splitting -----------------------------------------------


# Pattern: sentence boundary followed by a capitalized word + lowercase word +
# another capitalized word (glossary term pattern, not regular text).
# The lookahead ensures the split point excludes the delimiter.
_GLOSSARY_SPLIT_RE = re.compile(
    r'[.!?;:]["""\'\)\]' "”’" r']?\s+'
    r'(?='
    r'[A-ZÀ-ÿ][a-zà-ÿ]*[\wÀ-ÿ-]*\s+'
    r'(?:'
    r'[a-zà-ÿ]+\s+[A-ZÀ-ÿ]'  # . Term lower-case Capitalized  (two-word term)
    r'|[A-ZÀ-ÿ]\s+[a-zà-ÿ]+'  # . SingleTerm A word  (one-word term, "Arkose A")
    r'))'
)


def _split_glossary_entries(text: str) -> list[str]:
    """Split a paragraph that contains multiple glossary/encyclopedia entries.

    In DK-style layouts, adjacent glossary entries (e.g. "Arène A coarse
    sand. Argillaceous soils This term...") are often extracted as a
    single text block.  This heuristic splits at sentence boundaries
    where the next sentence has the pattern ``. Term-word lower-case-word
    Capitalized-start`` — the second capitalized word is the description
    start, distinguishing glossary boundaries from regular sentences.
    """
    parts: list[str] = []
    start = 0
    for match in _GLOSSARY_SPLIT_RE.finditer(text):
        boundary = match.start()
        if boundary > start:
            parts.append(text[start:boundary].strip())
        # Skip the period+space; start the new entry at the capitalized word
        start = match.end()
    if start < len(text):
        remaining = text[start:].strip()
        if remaining:
            parts.append(remaining)
    return parts if len(parts) > 1 else []


# Zero-padded 3-digit TOC page number (e.g. "002"). Deliberately excludes
# bare 3-digit numerals like "283" that appear in ordinary body text.
_TOC_PAGE_RE = re.compile(r"0\d\d")


def _split_toc_entries(text: str) -> list[str]:
    """Split a merged table-of-contents run into ``标题<TAB>页码`` entries.

    A multi-column TOC is often extracted as a single block where several
    ``标题 三位补零页码`` pairs are concatenated (``推荐序 002 序 002 …``).
    Each zero-padded page number closes the preceding title; the result is one
    entry per line so the reader sees a normal TOC, not a glued string.
    """
    tokens = text.split()
    page_count = sum(1 for token in tokens if _TOC_PAGE_RE.fullmatch(token))
    if page_count < 2:
        return []
    entries: list[str] = []
    title_parts: list[str] = []
    for token in tokens:
        if _TOC_PAGE_RE.fullmatch(token):
            title = normalize_text(" ".join(title_parts))
            if title:
                entries.append(f"{title}\t{token}")
            title_parts = []
        else:
            title_parts.append(token)
    if title_parts:
        entries.append(normalize_text(" ".join(title_parts)))
    return entries


# Sub-TOC list item: chapter.subsection + title + trailing 3-digit page number
# (e.g. ``1.1 地火引爆深圳 020``, ``2.1 …（20 世纪 80 年代）134``). The
# chapter↔page separators are structural and must survive CJK space收敛.
_SUBTOC_ITEM_RE = re.compile(r"^(\d+\.\d+)\s+(.+?)\s*(\d{3})$")


def _split_toc_item(text: str) -> str | None:
    """Preserve a sub-TOC item's chapter↔page separator, collapsing CJK
    spaces inside the title only."""
    match = _SUBTOC_ITEM_RE.match(text)
    if not match:
        return None
    chapter, title, page = match.groups()
    return f"{chapter} {normalize_text(title)} {page}"


# CJK 字符/标点范围（用于 CJK 感知拼接与空格收敛）。
_CJK_RANGE = "一-鿿　-〿＀-￯"
_CJK_CHAR_RE = re.compile(rf"[{_CJK_RANGE}]")
# 与 CJK 字符/CJK 标点相邻的横向空格（出版流无需映射回 PDF，可安全收敛）。
_CJK_ADJACENT_SPACE_RE = re.compile(
    rf"(?<=[{_CJK_RANGE}])[ 　]+|[ 　]+(?=[{_CJK_RANGE}])"
)


# 片段内部残留的折行软连字符：只有后面确实还接着词尾（字母）时才闭合。
# 后接数字或标点说明该词的词尾已经丢失（页边界/结构断点），此时把标记和
# 空白留在原处，不要把残词粘到后面的编号或数字上。
_SOFT_HYPHEN_BREAK_RE = re.compile(r"\xad\s+(?=[^\W\d_])")


def normalize_text(text: str) -> str:
    text = _SOFT_HYPHEN_BREAK_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return _CJK_ADJACENT_SPACE_RE.sub("", text)


_SCENE_BREAK_RE = re.compile(r"^[\s~*·•◦‣❧❦✦✧◆◇–—]+$")


def is_scene_break(text: str) -> bool:
    """True when a paragraph is only an ornamental scene-break dinkus
    (e.g. '~~~', '* * *', '· · ·'). Markdown treats '~~~' as a code-fence
    delimiter, which swallows all following content until the next fence,
    so such ornaments must be re-emitted as a literal dinkus instead."""
    if len(text) < 3:
        return False
    if not _SCENE_BREAK_RE.match(text):
        return False
    return len(re.sub(r"\s+", "", text)) >= 3


def _is_cjk_char(ch: str) -> bool:
    return bool(_CJK_CHAR_RE.match(ch))


def _cjk_aware_join(parts: list[str]) -> str:
    """Join text fragments, inserting a space only between Latin/ASCII runs.

    CJK-adjacent fragments are joined directly (``所有``+``热爱深圳的``+``人``
    → ``所有热爱深圳的人``), while Latin runs keep their word separation.
    """
    if not parts:
        return ""
    result = parts[0]
    for part in parts[1:]:
        sep = " "
        if result and part and (_is_cjk_char(result[-1]) or _is_cjk_char(part[0])):
            sep = ""
        result += sep + part
    return result


def merge_text(left: str, right: str) -> str:
    # A word broken across lines ends with a hyphen — ASCII in latin typesetting,
    # the soft hyphen U+00AD in OCR text layers. Drop the marker, keep any
    # trailing space, and close the word up.
    closed = TRAILING_HYPHEN_RE.sub("", left)
    if closed != left:
        # The tail of a broken word is body text even when the engine tagged
        # its fragment as a heading or a list item, so a block prefix on the
        # tail is spurious — without this, `######` or `- ` lands inside the
        # word (e.g. `свидетельству###### ет`, `свидетельству- ет`).
        right = _BLOCK_PREFIX_RE.sub("", right).lstrip()
        if closed and closed[-1].isdigit():
            # A hyphen after a digit is a range or ordinal mark, not a line
            # break: `1917-` + `1922` reads `1917-1922`, `2-` + `го` reads
            # `2-го`. Keep a hyphen either way — a soft hyphen here would
            # otherwise leave an invisible marker inside the number.
            kept = left.rstrip()
            if kept.endswith("\xad"):
                kept = kept[:-1] + "-"
            return _HEADING_PREFIX_RE.sub("", kept) + right
        return _HEADING_PREFIX_RE.sub("", closed) + right
    left_stripped = left.rstrip()
    right_stripped = right.lstrip()
    if not left_stripped or not right_stripped:
        return left_stripped + right_stripped
    if _is_cjk_char(left_stripped[-1]) or _is_cjk_char(right_stripped[0]):
        return left_stripped + right_stripped
    return left_stripped + " " + right_stripped


def join_drop_cap(letter: str, text: str) -> str:
    return letter.strip() + text.lstrip()


def escape_cell(text: str) -> str:
    return normalize_text(text).replace("|", "\\|")


def is_full_width(item: Element, elements: list[Element]) -> bool:
    boxes = [element.bbox for element in elements if element.bbox]
    if not boxes:
        return False
    # Robust page-body width: exclude margin outliers (running headers)
    # via percentile trim, so full-span elements are correctly detected.
    x0s = sorted(b[0] for b in boxes)
    x1s = sorted(b[2] for b in boxes)
    n = len(x0s)
    lo_idx = max(0, n * 15 // 100)  # 15th percentile
    hi_idx = min(n - 1, n * 85 // 100)  # 85th percentile
    body_w = max(1.0, x1s[hi_idx] - x0s[lo_idx])
    return item.width >= body_w * 0.55


def vertical_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return min(a[3], b[3]) - max(a[1], b[1])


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


# --- CLI entry point ---------------------------------------------------------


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
    parser.add_argument(
        "--no-images",
        action="store_true",
        help=(
            "Emit pure text: drop every image element (page scans, plates, diagrams) instead of linking it. "
            "Images are dropped before adaptation, so structural decisions see the document without them."
        ),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        help="Write a JSON audit log of every structural change (removed furniture, merges, drop caps, TOC splits).",
    )
    args = parser.parse_args()

    audit: list[dict[str, Any]] = []
    markdown = adapt(
        load_elements(args.json_path, include_footnote_candidates=args.footnote_pairing or args.detachable_blocks),
        footnote_pairing=args.footnote_pairing,
        detachable_blocks=args.detachable_blocks,
        audit=audit if args.audit else None,
        drop_images=args.no_images,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown)
    print(f"Wrote {args.output}")

    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
        summary: dict[str, int] = {}
        for record in audit:
            summary[record["action"]] = summary.get(record["action"], 0) + 1
        parts = ", ".join(f"{k}={v}" for k, v in sorted(summary.items()))
        print(f"Wrote {args.audit} ({len(audit)} structural changes: {parts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
