import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from page_furniture import main


def page(number, *nodes):
    return [dict(node, **{"page number": number}) for node in nodes]


def text(content, bbox, kind="paragraph"):
    return {"type": kind, "content": content, "bounding box": list(bbox), "font": "Body", "font size": 10.0}


def scan(bbox=(0.0, 0.0, 488.0, 623.0)):
    return {"type": "image", "source": "page.png", "bounding box": list(bbox)}


def run(kids, *extra):
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "in.json"
        target = Path(tmp) / "out.json"
        source.write_text(json.dumps({"kids": kids}))
        with contextlib.redirect_stdout(io.StringIO()):
            code = main([str(source), "-o", str(target), *extra])
        assert code == 0
        return json.loads(target.read_text())["kids"]


class PageFurnitureTest(unittest.TestCase):
    def test_removes_top_outer_folio(self):
        kids = page(7, text("114", (49.0, 24.0, 90.0, 40.0)), text("Body text of the page.", (49.0, 60.0, 380.0, 300.0)))

        result = run(kids)

        self.assertEqual([node["content"] for node in result], ["Body text of the page."])

    def test_removes_folio_at_either_page_end(self):
        # The text layer may run top-down or bottom-up; the folio is recognised
        # by shape, so both ends are checked.
        for bbox in ((49.0, 24.0, 90.0, 40.0), (49.0, 583.0, 90.0, 599.0)):
            with self.subTest(bbox=bbox):
                kids = page(7, text("114", bbox), text("Body text of the page.", (49.0, 200.0, 380.0, 500.0)))

                result = run(kids)

                self.assertEqual([node["content"] for node in result], ["Body text of the page."])

    def test_keeps_number_that_is_content(self):
        # Same digits, but mid-page and inside the text column: a letter number
        # or index reference, not a folio.
        kids = page(7, text("25", (116.8, 209.0, 140.0, 222.0)), text("Body text of the page.", (49.0, 60.0, 380.0, 200.0)))

        result = run(kids)

        self.assertEqual(sorted(node["content"] for node in result), ["25", "Body text of the page."])

    def test_drops_scan_when_text_layer_covers_the_page(self):
        kids = page(7, scan(), text("Enough body text to stand in for the scan. " * 8, (49.0, 60.0, 380.0, 600.0)))

        result = run(kids)

        self.assertEqual([node["type"] for node in result], ["paragraph"])

    def test_keeps_scan_on_thin_text_page(self):
        kids = page(7, scan(), text("13. Л. Ю. Брик. Рига, 1921.", (49.0, 560.0, 380.0, 580.0)))

        result = run(kids)

        self.assertEqual([node["type"] for node in result], ["image", "paragraph"])

    def test_keeps_scan_on_pinned_page(self):
        kids = page(200, scan(), text("A caption long enough to clear the text threshold on its own. " * 6, (49.0, 560.0, 380.0, 600.0)))

        result = run(kids, "--keep-scan-pages", "193-225")

        self.assertEqual([node["type"] for node in result], ["image", "paragraph"])

    def test_prunes_inside_nested_lists(self):
        kids = page(
            7,
            {
                "type": "list",
                "bounding box": [49.0, 60.0, 380.0, 600.0],
                "list items": [
                    text("196. 197. 198.", (49.0, 62.0, 380.0, 80.0)),
                    text("99", (49.0, 24.0, 90.0, 40.0)),
                ],
            },
        )

        result = run(kids)

        self.assertEqual([item["content"] for item in result[0]["list items"]], ["196. 197. 198."])


if __name__ == "__main__":
    unittest.main()
