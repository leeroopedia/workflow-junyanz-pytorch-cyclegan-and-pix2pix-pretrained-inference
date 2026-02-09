"""HTML gallery generation for visualizing inference results.

Creates an HTML page displaying input images alongside their translated
outputs for easy visual comparison.
"""

import logging
from pathlib import Path

import dominate
from dominate.tags import meta, h3, table, tr, td, p, a, img, br

logger = logging.getLogger(__name__)


class HTMLGallery:
    """Generate an HTML gallery of inference results.

    Args:
        output_dir: Directory to save the HTML file and images.
        title: Page title.
        refresh: Auto-refresh interval in seconds (0 = disabled).
    """

    def __init__(self, output_dir: str | Path, title: str, refresh: int = 0):
        self.output_dir = Path(output_dir)
        self.img_dir = self.output_dir / "images"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.img_dir.mkdir(parents=True, exist_ok=True)

        self.doc = dominate.document(title=title)
        if refresh > 0:
            with self.doc.head:
                meta(http_equiv="refresh", content=str(refresh))

    def get_image_dir(self) -> Path:
        """Return the directory where images are stored."""
        return self.img_dir

    def add_header(self, text: str) -> None:
        """Add a text header to the gallery page."""
        with self.doc:
            h3(text)

    def add_images(
        self,
        image_names: list[str],
        labels: list[str],
        link_names: list[str],
        width: int = 256,
    ) -> None:
        """Add a row of images with labels to the gallery.

        Args:
            image_names: List of image filenames (relative to images/ dir).
            labels: Display labels for each image.
            link_names: Link targets when clicking images.
            width: Display width in pixels.
        """
        t = table(border=1, style="table-layout: fixed;")
        self.doc.add(t)
        with t:
            with tr():
                for im, txt, link in zip(image_names, labels, link_names):
                    with td(
                        style="word-wrap: break-word;",
                        halign="center", valign="top",
                    ):
                        with p():
                            with a(href=str(Path("images") / link)):
                                img(
                                    style=f"width:{width}px",
                                    src=str(Path("images") / im),
                                )
                            br()
                            p(txt)

    def save(self) -> Path:
        """Save the gallery HTML to disk.

        Returns:
            Path to the saved HTML file.
        """
        html_file = self.output_dir / "index.html"
        with open(html_file, "wt") as f:
            f.write(self.doc.render())
        logger.info("Gallery saved: %s", html_file)
        return html_file
