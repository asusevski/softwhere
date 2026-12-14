from hashlib import sha256

import pytest

from tools import verify_pr_figures as figures


def test_gallery_checks_hashes_including_nested_sections(tmp_path, monkeypatch):
    (tmp_path / "main.png").write_bytes(b"main")
    (tmp_path / "profile").mkdir()
    (tmp_path / "profile" / "roofline.png").write_bytes(b"roofline")
    (tmp_path / "other.pdf").write_bytes(b"report")
    monkeypatch.setattr(figures, "download", lambda url: sha256(url.encode()).digest())
    html = ('<img src="main" alt="Main result"><details><details>'
            '<img src="proxy" data-canonical-src="roofline" alt="Roofline"></details></details>')
    assert figures.verify(html, tmp_path) == 2
    with pytest.raises(ValueError, match="roofline.png"):
        figures.verify(html.replace("roofline", "old"), tmp_path)
    with pytest.raises(ValueError, match="Unexpected"):
        figures.verify(html + '<img src="stray" alt="Other">', tmp_path)


@pytest.mark.parametrize("html", [
    '<a href="report.png">image</a>',
    '<details><img src="x" alt="plot"></details>',
    '<img src="x" alt="">',
])
def test_links_hidden_only_and_empty_captions_fail(html, tmp_path):
    (tmp_path / "report.png").write_bytes(b"plot")
    with pytest.raises(ValueError):
        figures.verify(html, tmp_path)


@pytest.mark.parametrize("url", [
    "file:///tmp/private.png",
    "https://raw.githubusercontent.com/org/repo/main/plot.png",
    "https://github.com/user-attachments/assets/abc?token=temp",
])
def test_reject_transient_or_non_publication_urls(url):
    with pytest.raises(ValueError, match="commit-pinned"):
        figures.download(url)
