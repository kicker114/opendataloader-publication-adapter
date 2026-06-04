import unittest

from publication_adapter import Element, adapt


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


if __name__ == "__main__":
    unittest.main()
