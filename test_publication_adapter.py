import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from publication_adapter import (
    DEFAULT_DETACHABLE_RULES,
    Element,
    adapt,
    load_elements,
    merge_text,
    normalize_text,
    remove_page_furniture,
)


def element(index, kind, page, bbox, content, font="Body", size=10.0):
    return Element(index, kind, page, bbox, content, font, size, {"type": kind, "content": content})


class PublicationAdapterTest(unittest.TestCase):
    def test_repairs_drop_cap_and_cross_page_paragraph(self):
        elements = [
            element(0, "heading", 1, (10, 80, 25, 120), "D", size=30.0),
            element(1, "paragraph", 1, (26, 85, 200, 115), "r. H started a sentence that", size=10.0),
            element(2, "paragraph", 2, (10, 80, 200, 115), "continues on the next page.", size=10.0),
        ]

        self.assertEqual(adapt(elements), "Dr. H started a sentence that continues on the next page.\n")

    def test_orders_two_columns_by_column(self):
        elements = [
            element(0, "paragraph", 1, (10, 180, 90, 200), "left top paragraph with enough text"),
            element(1, "paragraph", 1, (120, 180, 200, 200), "right top paragraph with enough text"),
            element(2, "paragraph", 1, (10, 140, 90, 160), "left lower paragraph with enough text"),
            element(3, "paragraph", 1, (120, 140, 200, 160), "right lower paragraph with enough text"),
        ]

        self.assertEqual(
            adapt(elements),
            "left top paragraph with enough text\n\nleft lower paragraph with enough text\n\nright top paragraph with enough text\n\nright lower paragraph with enough text\n",
        )

    def test_pairs_page_bottom_footnote_when_enabled(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "A claim<sup>1</sup> continues in the body.", size=10.0),
            element(1, "paragraph", 1, (10, 35, 300, 50), "1 Footnote explains the claim.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements, footnote_pairing=True),
            "A claim[^1] continues in the body.\n\n[^1]: Footnote explains the claim.\n",
        )

    def test_pairs_plain_punctuation_footnote_marker(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "A sentence ends here.1 More body text.", size=10.0),
            element(1, "paragraph", 1, (10, 35, 300, 50), "1 Footnote explains the sentence.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements, footnote_pairing=True),
            "A sentence ends here.[^1] More body text.\n\n[^1]: Footnote explains the sentence.\n",
        )

    def test_pairs_star_footnote_marker_on_same_page(self):
        elements = [
            element(0, "paragraph", 5, (10, 500, 300, 525), "A sentence ends here.* More body text.", size=10.0),
            element(1, "paragraph", 5, (10, 35, 300, 50), "* Star footnote explains the sentence.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements, footnote_pairing=True),
            "A sentence ends here.[^p5-star] More body text.\n\n[^p5-star]: Star footnote explains the sentence.\n",
        )

    def test_pairs_cross_page_star_footnote_continuation(self):
        elements = [
            element(0, "paragraph", 5, (10, 500, 300, 525), "A sentence ends here.* More body text.", size=10.0),
            element(1, "paragraph", 5, (10, 35, 300, 50), "* Star footnote starts,", size=7.0),
            element(2, "paragraph", 6, (10, 500, 300, 525), "Next page body text.", size=10.0),
            element(3, "paragraph", 6, (10, 35, 300, 50), "and continues on the next page.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements, footnote_pairing=True),
            "A sentence ends here.[^p5-star] More body text.\n\nNext page body text.\n\n[^p5-star]: Star footnote starts, and continues on the next page.\n",
        )

    def test_detachable_blocks_remove_running_header(self):
        elements = [
            element(0, "paragraph", 2, (10, 590, 180, 610), "386 Life Story", size=8.0),
            element(1, "paragraph", 2, (10, 400, 300, 430), "Actual body paragraph with enough text.", size=10.0),
        ]

        self.assertEqual(
            adapt(elements, detachable_blocks=True),
            "Actual body paragraph with enough text.\n",
        )

    def test_detachable_blocks_keep_top_chart_number(self):
        elements = [
            element(0, "paragraph", 2, (10, 590, 30, 610), "12", size=8.0),
            element(1, "paragraph", 2, (10, 400, 300, 430), "Actual body paragraph with enough text.", size=8.5),
        ]

        kept, removed = remove_page_furniture(elements, DEFAULT_DETACHABLE_RULES)

        self.assertEqual([item.content for item in kept], ["12", "Actual body paragraph with enough text."])
        self.assertEqual(removed, [])

    def test_detachable_blocks_separate_unmatched_small_bottom_insert(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "Actual body paragraph with enough text.", size=10.0),
            element(1, "paragraph", 1, (10, 35, 300, 50), "Small detached note with no marker.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements, detachable_blocks=True),
            "Actual body paragraph with enough text.\n\n## Detached Blocks\n- [insert, p1] Small detached note with no marker.\n",
        )

    def test_detachable_blocks_separate_table_and_caption_section(self):
        elements = [
            element(0, "paragraph", 2, (10, 500, 300, 525), "Intro body paragraph with enough text.", size=10.0),
            element(1, "caption", 2, (120, 606, 280, 622), "Table 1. Sample caption", size=8.0),
            Element(
                2,
                "table",
                2,
                (120, 430, 330, 600),
                "",
                None,
                None,
                {
                    "type": "table",
                    "rows": [
                        {
                            "cells": [
                                {"content": "Head A"},
                                {"content": "Head B"},
                            ]
                        },
                        {
                            "cells": [
                                {"content": "1"},
                                {"content": "2"},
                            ]
                        },
                    ],
                },
            ),
            element(3, "paragraph", 2, (120, 404, 320, 420), "Note: sample table note.", size=8.0),
            element(4, "paragraph", 2, (10, 360, 300, 390), "Closing body paragraph with enough text.", size=10.0),
        ]

        output = adapt(elements, detachable_blocks=True)

        self.assertIn("Intro body paragraph with enough text.", output)
        self.assertIn("Closing body paragraph with enough text.", output)
        self.assertIn("## Tables", output)
        self.assertIn("### Table 1. Sample caption", output)
        self.assertIn("| Head A | Head B |", output)
        self.assertIn("- Note: sample table note.", output)
        self.assertNotIn("Table 1. Sample caption\n\n|", output)
        self.assertNotIn("Note: sample table note.\n\nClosing body paragraph", output)

    def test_detachable_blocks_separate_figure_anchor_section(self):
        elements = [
            element(0, "paragraph", 3, (10, 500, 300, 525), "Intro body paragraph with enough text.", size=10.0),
            element(1, "paragraph", 3, (80, 360, 260, 390), "Figure 31. Population chart", size=8.0),
            element(2, "paragraph", 3, (80, 410, 120, 425), "12", size=8.0),
            element(3, "paragraph", 3, (80, 385, 120, 400), "10", size=8.0),
            element(4, "paragraph", 3, (80, 345, 120, 360), "8", size=8.0),
            element(5, "paragraph", 3, (10, 300, 300, 330), "Closing body paragraph with enough text.", size=10.0),
        ]

        output = adapt(elements, detachable_blocks=True)

        self.assertIn("## Figures", output)
        self.assertIn("### Figure 31. Population chart", output)
        self.assertIn("12", output)
        self.assertIn("10", output)
        self.assertIn("8", output)
        self.assertIn("Intro body paragraph with enough text.", output)
        self.assertIn("Closing body paragraph with enough text.", output)
        self.assertNotIn("Figure 31. Population chart\n\n12", output)

    def test_detachable_blocks_render_sections_by_kind(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "Body paragraph with enough text.", size=10.0),
            Element(
                1,
                "table",
                1,
                (120, 430, 330, 600),
                "",
                None,
                None,
                {
                    "type": "table",
                    "rows": [[{"content": "A"}, {"content": "B"}]],
                },
            ),
            element(2, "paragraph", 2, (80, 360, 260, 390), "Figure 1. Example figure", size=8.0),
        ]

        output = adapt(elements, detachable_blocks=True)

        self.assertIn("## Tables", output)
        self.assertIn("## Figures", output)
        self.assertLess(output.index("## Tables"), output.index("## Figures"))

    def test_detachable_blocks_extract_diagram_fragments(self):
        elements = [
            element(0, "paragraph", 2, (10, 500, 300, 525), "Intro body paragraph with enough text.", size=10.0),
            Element(
                1,
                "table",
                2,
                (120, 430, 330, 600),
                "",
                None,
                None,
                {
                    "type": "table",
                    "rows": [[{"content": "A"}, {"content": "B"}]],
                },
            ),
            element(2, "paragraph", 2, (105, 481, 160, 492), "Population(billions)", size=8.0),
            element(3, "paragraph", 2, (118, 538, 128, 549), "8", size=8.0),
            element(4, "paragraph", 2, (118, 564, 128, 575), "10", size=8.0),
            element(5, "paragraph", 2, (118, 590, 128, 601), "12", size=8.0),
            element(6, "paragraph", 2, (10, 360, 300, 390), "Closing body paragraph with enough text.", size=10.0),
        ]

        output = adapt(elements, detachable_blocks=True)

        self.assertIn("## Diagrams", output)
        self.assertIn("Population(billions)", output)
        self.assertIn("8", output)
        self.assertIn("10", output)
        self.assertIn("12", output)
        self.assertNotIn("Population(billions)\n\nClosing body paragraph", output)

    def test_detachable_blocks_extract_residual_caption_near_table(self):
        elements = [
            element(0, "paragraph", 2, (10, 500, 300, 525), "Intro body paragraph with enough text.", size=10.0),
            Element(
                1,
                "table",
                2,
                (120, 430, 330, 600),
                "",
                None,
                None,
                {
                    "type": "table",
                    "rows": [[{"content": "A"}, {"content": "B"}]],
                },
            ),
            element(2, "paragraph", 2, (124, 396, 310, 415), "Population from 1950 to 2100.", size=8.0),
            element(3, "paragraph", 2, (10, 360, 300, 390), "Closing body paragraph with enough text.", size=10.0),
        ]

        output = adapt(elements, detachable_blocks=True)

        self.assertIn("## Captions", output)
        self.assertIn("Population from 1950 to 2100.", output)
        self.assertNotIn("Population from 1950 to 2100.\n\nClosing body paragraph", output)

    def test_residual_footnote_sweep_catches_late_small_footnote(self):
        elements = [
            element(0, "paragraph", 2, (10, 500, 300, 525), "Body paragraph with enough text and a marker<sup>1</sup>.", size=10.0),
            element(1, "paragraph", 2, (10, 28, 300, 44), "1 late footnote that should still be removed.", size=7.2),
            Element(
                2,
                "table",
                2,
                (120, 430, 330, 600),
                "",
                None,
                None,
                {
                    "type": "table",
                    "rows": [[{"content": "A"}, {"content": "B"}]],
                },
            ),
            element(3, "paragraph", 2, (105, 481, 160, 492), "Population(billions)", size=8.0),
        ]

        output = adapt(elements, footnote_pairing=True, detachable_blocks=True)

        self.assertIn("[^1]", output)
        self.assertIn("[^1]: late footnote that should still be removed.", output)

    def test_plain_marker_does_not_rewrite_decimal_numbers(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "The value was 1.4 million.4", size=10.0),
            element(1, "paragraph", 1, (10, 35, 300, 50), "4 Footnote explains the value.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements, footnote_pairing=True),
            "The value was 1.4 million.[^4]\n\n[^4]: Footnote explains the value.\n",
        )

    def test_pairs_page_bottom_footnote_list(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "First claim.1 Second claim.2", size=10.0),
            Element(
                1,
                "list",
                1,
                (10, 35, 300, 70),
                "1. First note 2. Second note",
                None,
                None,
                {
                    "type": "list",
                    "list items": [
                        {"content": "1. First note", "font size": 7.0},
                        {"content": "2. Second note", "font size": 7.0},
                    ],
                },
            ),
        ]

        self.assertEqual(
            adapt(elements, footnote_pairing=True),
            "First claim.[^1] Second claim.[^2]\n\n[^1]: First note\n[^2]: Second note\n",
        )

    def test_footnote_pairing_is_opt_in(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "A claim<sup>1</sup> continues in the body.", size=10.0),
            element(1, "paragraph", 1, (10, 35, 300, 50), "1 Footnote explains the claim.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements),
            "A claim<sup>1</sup> continues in the body.\n\n1 Footnote explains the claim.\n",
        )

    def test_unmatched_bottom_numbered_text_stays_in_body(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "A body paragraph without a footnote marker.", size=10.0),
            element(1, "paragraph", 1, (10, 35, 300, 50), "1 A bottom numbered list item.", size=7.0),
        ]

        self.assertEqual(
            adapt(elements, footnote_pairing=True),
            "A body paragraph without a footnote marker.\n\n1 A bottom numbered list item.\n",
        )

    def test_footer_elements_load_only_for_footnote_pairing(self):
        raw = """{
          "kids": [
            {"type": "paragraph", "page number": 1, "bounding box": [10, 500, 300, 525], "content": "A claim<sup>1</sup> continues in the body.", "font": "Body", "font size": 10},
            {"type": "footer", "page number": 1, "bounding box": [10, 60, 300, 75], "content": "Chapter footer", "font": "Body", "font size": 7},
            {"type": "footer", "page number": 1, "bounding box": [10, 35, 300, 50], "content": "1 Footnote explains the claim.", "font": "Body", "font size": 7}
          ]
        }"""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_text(raw)

            self.assertEqual(len(load_elements(path)), 1)
            self.assertEqual(len(load_elements(path, include_footnote_candidates=True)), 2)

    def test_image_stays_in_body_not_structured_block(self):
        elements = [
            element(0, "paragraph", 1, (10, 500, 300, 525), "Body text before the picture.", size=10.0),
            Element(
                1,
                "image",
                1,
                (10, 200, 300, 400),
                "![photo](img.png)",
                None,
                None,
                {"type": "image", "content": "", "source": "img.png"},
            ),
            element(2, "paragraph", 1, (10, 150, 300, 180), "Body text after the picture.", size=10.0),
        ]

        output = adapt(elements, detachable_blocks=True)

        self.assertIn("![photo](img.png)", output)
        self.assertNotIn("## Tables", output)
        self.assertNotIn("### Table p1", output)

    def test_load_elements_surfaces_nested_image(self):
        raw = """{
          "kids": [
            {"type": "text block", "page number": 3, "bounding box": [0, 0, 100, 100],
             "kids": [
               {"type": "image", "page number": 3, "bounding box": [0, 0, 100, 100], "source": "photo.png"}
             ]}
          ]
        }"""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested.json"
            path.write_text(raw)

            images = [e for e in load_elements(path) if e.type == "image"]

        self.assertEqual(len(images), 1)
        self.assertIn("![", images[0].content)
        self.assertIn("photo.png", images[0].content)

    def test_bottom_text_on_image_page_is_not_insert(self):
        elements = [
            Element(
                0,
                "image",
                1,
                (10, 300, 300, 700),
                "![p](a.png)",
                None,
                None,
                {"type": "image", "content": "", "source": "a.png"},
            ),
            element(1, "paragraph", 1, (10, 35, 300, 50), "A photo credit line under the picture.", size=7.0),
        ]

        output = adapt(elements, detachable_blocks=True)

        self.assertIn("A photo credit line under the picture.", output)
        self.assertNotIn("## Detached Blocks", output)

    def test_merges_bottom_up_adjacent_lines(self):
        # Scanned books whose page box is rotated carry a text layer that reads
        # bottom-up: each line sits just above the previous one's box.
        elements = [
            element(0, "paragraph", 1, (49, 579.4, 380.7, 605.6), "первая строка абзаца", size=10.0),
            element(1, "paragraph", 1, (49, 553.8, 380.6, 579.9), "вторая строка абзаца.", size=10.0),
        ]

        self.assertEqual(adapt(elements), "первая строка абзаца вторая строка абзаца.\n")

    def test_blank_line_between_fragments_is_not_merged(self):
        # A full line-box gap is a paragraph break, not a continuation.
        elements = [
            element(0, "paragraph", 1, (10, 180, 90, 200), "left top paragraph with enough text"),
            element(1, "paragraph", 1, (10, 140, 90, 160), "left lower paragraph with enough text"),
        ]

        self.assertEqual(
            adapt(elements),
            "left top paragraph with enough text\n\nleft lower paragraph with enough text\n",
        )

    def test_soft_hyphen_closes_word_broken_across_lines(self):
        elements = [
            element(0, "paragraph", 1, (49, 579.4, 380.7, 605.6), "провела на курор\xad", size=10.0),
            element(1, "paragraph", 1, (49, 553.8, 380.6, 579.9), "те Friedrichroda.", size=10.0),
        ]

        self.assertEqual(adapt(elements), "провела на курорте Friedrichroda.\n")

    def test_soft_hyphen_before_a_number_is_not_closed(self):
        # The word tail is gone (page break): closing would glue the stump onto
        # the number that follows.
        self.assertEqual(normalize_text("в сво\xad 12 Ср. дневниковые записи"), "в сво\xad 12 Ср. дневниковые записи")
        self.assertEqual(normalize_text("скла\xad дывалась в общении"), "складывалась в общении")

    def test_no_images_emits_pure_text(self):
        elements = [
            element(0, "image", 1, (0, 0, 488, 623), "![scan](page1.png)"),
            element(1, "paragraph", 1, (49, 500, 380, 520), "Only the text survives."),
        ]

        self.assertIn("![scan](page1.png)", adapt(elements))
        self.assertEqual(adapt(elements, drop_images=True), "Only the text survives.\n")

    def test_word_tail_keeps_no_heading_prefix(self):
        # A fragment the engine tagged as a heading can still be the tail of a
        # word broken across the line; the marker must not land inside the word.
        elements = [
            element(0, "paragraph", 1, (49, 579.4, 380.7, 605.6), "свидетельству\xad", size=10.0),
            element(1, "heading", 1, (49, 553.8, 380.6, 579.9), "ет следующий комментарий.", size=10.0),
        ]

        self.assertEqual(adapt(elements), "свидетельствует следующий комментарий.\n")

    def test_word_tail_drops_list_bullet(self):
        elements = [
            element(0, "paragraph", 1, (49, 579.4, 380.7, 605.6), "свидетельству\xad", size=10.0),
            element(1, "list item", 1, (49, 553.8, 380.6, 579.9), "ет следующий комментарий.", size=10.0),
        ]

        output = adapt(elements)

        self.assertIn("свидетельствует следующий комментарий.", output)
        self.assertNotIn("- ет", output)

    def test_blank_line_between_multi_line_fragments_is_kept(self):
        # The gap allowance is a fraction of a *line* box: two three-line
        # fragments one blank line apart are separate paragraphs.
        elements = [
            element(0, "paragraph", 1, (49, 600.0, 380.7, 678.6), "первый абзац из трех строк с текстом письма", size=10.0),
            element(1, "paragraph", 1, (49, 496.4, 380.7, 575.0), "второй абзац из трех строк и он отдельный.", size=10.0),
        ]

        self.assertEqual(
            adapt(elements),
            "первый абзац из трех строк с текстом письма\n\nвторой абзац из трех строк и он отдельный.\n",
        )

    def test_word_tail_across_pages_requires_same_column(self):
        # Widths are the only usable evidence across a page boundary.
        same_column = [
            element(0, "paragraph", 3, (49, 100, 380, 120), "и это был ультра-", size=10.0),
            element(1, "paragraph", 4, (49, 100, 380, 120), "маленькое слово.", size=10.0),
        ]
        other_column = [
            element(0, "paragraph", 3, (49, 100, 380, 120), "и это был ультра-", size=10.0),
            element(1, "paragraph", 4, (49, 100, 140, 120), "маленькая колонка совсем другой ширины", size=10.0),
        ]

        self.assertIn("ультрамаленькое", adapt(same_column))
        self.assertIn("ультра-\n\nмаленькая колонка", adapt(other_column))

    def test_hyphen_after_digit_is_a_range_mark(self):
        elements = [
            element(0, "paragraph", 1, (49, 600, 380, 620), "Письма 1917-", size=10.0),
            element(1, "paragraph", 1, (49, 580, 380, 600), "1922 годов публикуются здесь.", size=10.0),
        ]

        self.assertEqual(adapt(elements), "Письма 1917-1922 годов публикуются здесь.\n")

    def test_ordinal_hyphen_is_kept(self):
        self.assertEqual(merge_text("было 2-", "го января."), "было 2-го января.")

    def test_digit_hyphen_branch_drops_block_prefix_and_soft_hyphen(self):
        # The heading marker must not survive the join, and a soft hyphen after
        # a digit becomes a real hyphen rather than an invisible one inside the
        # number.
        self.assertEqual(merge_text("###### 1917-", "начало новой эпохи."), "1917-начало новой эпохи.")
        self.assertEqual(merge_text("Письма 1917\xad", "1922 годов."), "Письма 1917-1922 годов.")


if __name__ == "__main__":
    unittest.main()
