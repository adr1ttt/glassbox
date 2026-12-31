import importlib.util
import io
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "get_tinystories.py"
spec = importlib.util.spec_from_file_location("get_tinystories", SCRIPT)
gts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gts)

STORIES = b"".join(b"Story %d. The cat sat on the mat and was happy.\n<|endoftext|>\n" % i for i in range(3000))


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "remote" / "train.txt"
    src.parent.mkdir()
    src.write_bytes(STORIES)
    return src


def test_full_download(source, tmp_path):
    out = tmp_path / "data" / "tinystories.txt"
    gts.main(["--url", source.as_uri(), "--out", str(out)])
    assert out.read_bytes() == STORIES
    assert not out.with_name(out.name + ".part").exists()


def test_capped_download_keeps_whole_stories(source, tmp_path):
    out = tmp_path / "tinystories.txt"
    gts.main(["--url", source.as_uri(), "--out", str(out), "--max-mb", "0.05"])
    got = out.read_bytes()
    assert 0 < len(got) <= 0.05 * 1024 * 1024
    assert got.endswith(b"<|endoftext|>\n")
    assert STORIES.startswith(got)


def test_existing_output_is_left_alone(source, tmp_path, capsys):
    out = tmp_path / "tinystories.txt"
    out.write_bytes(b"keep me")
    gts.main(["--url", source.as_uri(), "--out", str(out)])
    assert out.read_bytes() == b"keep me"
    assert "already exists" in capsys.readouterr().out


class FakeResponse(io.BytesIO):
    def __init__(self, body, status, length):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(length)}

    def getcode(self):
        return self.status


def test_resume_sends_range_and_appends(tmp_path, monkeypatch):
    out = tmp_path / "tinystories.txt"
    part = out.with_name(out.name + ".part")
    part.write_bytes(STORIES[:1000])
    seen = {}

    def fake_urlopen(req, timeout):
        seen["range"] = req.get_header("Range")
        return FakeResponse(STORIES[1000:], 206, len(STORIES) - 1000)

    monkeypatch.setattr(gts.urllib.request, "urlopen", fake_urlopen)
    gts.download("https://example.invalid/train.txt", out)
    assert seen["range"] == "bytes=1000-"
    assert out.read_bytes() == STORIES


def test_server_ignoring_range_restarts(tmp_path, monkeypatch):
    out = tmp_path / "tinystories.txt"
    out.with_name(out.name + ".part").write_bytes(b"stale bytes")
    monkeypatch.setattr(gts.urllib.request, "urlopen", lambda req, timeout: FakeResponse(STORIES, 200, len(STORIES)))
    gts.download("https://example.invalid/train.txt", out)
    assert out.read_bytes() == STORIES
