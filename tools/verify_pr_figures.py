"""Check a rendered GitHub results comment against the reviewed local figures.

Pass GitHub's body_html on stdin. Each distinct image must render, at least one
must be visible outside collapsed sections, and the downloads must be public.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
from urllib.request import urlopen


class Figures(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sections = []
        self.images = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "details":
            self.sections.append("open" in attrs)
        elif tag == "img":
            url = attrs.get("data-canonical-src") or attrs.get("src") or ""
            if not (attrs.get("alt") or "").strip():
                raise ValueError("Missing figure description")
            self.images[url] = self.images.get(url, False) or all(self.sections)

    def handle_endtag(self, tag):
        if tag == "details" and self.sections:
            self.sections.pop()


def download(url):
    # Do not forward gh credentials or fetch arbitrary links in comment text.
    if ".." in url.split("/") or not re.fullmatch(
        r"https://(?:raw\.githubusercontent\.com/[\w.-]+/[\w.-]+/[a-f0-9]{40}/[\w./%-]+"
        r"|github\.com/user-attachments/assets/[a-f0-9-]+)", url
    ):
        raise ValueError("Use a commit-pinned raw GitHub image or GitHub attachment")
    with urlopen(url, timeout=30) as response:
        if response.status != 200 or response.headers.get_content_maintype() != "image":
            raise ValueError("Expected a publicly readable image")
        digest = sha256()
        for block in iter(lambda: response.read(65536), b""):
            digest.update(block)
        return digest.digest()


def verify(html, directory):
    files = [p for p in directory.rglob("*") if p.is_file()
             and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}]
    if not files:
        raise ValueError("No expected figures in the supplied directory")
    expected = {sha256(p.read_bytes()).digest(): p for p in files}
    parser = Figures()
    parser.feed(html)
    parser.close()
    if not any(parser.images.values()):
        raise ValueError("Show at least one inline figure outside collapsed sections")
    with ThreadPoolExecutor(max_workers=6) as pool:
        actual = set(pool.map(download, parser.images))
    missing = [str(path.relative_to(directory)) for key, path in expected.items() if key not in actual]
    if missing:
        raise ValueError("Missing or changed figures " + ", ".join(sorted(missing)))
    if actual - expected.keys():
        raise ValueError("Unexpected images in the published comment")
    return len(actual)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Reviewed image exports for this PR only")
    args = cli.parse_args()
    print(f"Verified {verify(sys.stdin.read(), args.directory)} distinct figures")
