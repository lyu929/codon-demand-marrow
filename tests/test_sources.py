"""Download verification.

This guard has already been wrong once in the other direction: an earlier
version compared the downloaded size against a hand-estimated ``expected_mb``
and rejected a complete Tabula Muris archive as truncated. So the tests here
check both failure modes it has to tell apart -- a transfer that really was cut
off, and a complete file whose size nobody guessed correctly -- as well as the
error page a server can return with status 200.

No network: ``urlopen`` is replaced with a fake response, so the byte
accounting is tested rather than the internet.
"""

from __future__ import annotations

import json

import pytest

from codon_demand.io import sources
from codon_demand.io.sources import (
    MIN_PLAUSIBLE_BYTES,
    SOURCES,
    Source,
    download,
    fetch_all,
    read_sizes,
    record_size,
    resolve,
    verify,
)

BIG_ENOUGH = MIN_PLAUSIBLE_BYTES * 3


class FakeResponse:
    """Just enough of an HTTP response for :func:`download`."""

    def __init__(self, body: bytes, content_length: str | None):
        self._body = body
        self._offset = 0
        self.headers = (
            {} if content_length is None else {"Content-Length": content_length}
        )

    # urlopen is used as a context manager.
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def read(self, size: int) -> bytes:
        chunk = self._body[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


def requested_url(request) -> str:
    """The URL behind what download() passes to urlopen (a Request)."""
    return getattr(request, "full_url", request)


def fake_urlopen(body: bytes, content_length: str | None, seen: list | None = None):
    def opener(request, *args, **kwargs):
        if seen is not None:
            seen.append(request)
        return FakeResponse(body, content_length)

    return opener


@pytest.fixture
def source():
    return Source(
        key="test",
        relative_path="test.bin",
        url="https://example.invalid/test.bin",
        description="a test input",
    )


# --------------------------------------------------------------------------
# The source registry
# --------------------------------------------------------------------------


def test_eight_sources_are_declared():
    assert len(SOURCES) == 8


def test_every_source_key_matches_its_entry():
    for key, source in SOURCES.items():
        assert source.key == key


def test_every_source_has_a_url_and_a_description():
    for source in SOURCES.values():
        assert source.url.startswith("https://")
        assert source.description


def test_source_paths_are_distinct():
    paths = [source.relative_path for source in SOURCES.values()]
    assert len(paths) == len(set(paths))


def test_no_source_carries_a_guessed_size():
    """The field that caused the false truncation report is gone for good."""
    for source in SOURCES.values():
        assert not hasattr(source, "expected_mb")


def test_resolve_reports_a_missing_file_usefully(tmp_path):
    with pytest.raises(FileNotFoundError, match="codon-demand fetch"):
        resolve("counts", tmp_path)


# --------------------------------------------------------------------------
# download(): the byte accounting
# --------------------------------------------------------------------------


def test_a_complete_download_succeeds(monkeypatch, tmp_path, source):
    body = b"x" * BIG_ENOUGH
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body)))
    )

    path = tmp_path / source.relative_path
    assert download(source, path) == len(body)
    assert path.read_bytes() == body


def test_a_truncated_download_is_rejected(monkeypatch, tmp_path, source):
    """The server promised more than it sent: a real cut-off transfer."""
    body = b"x" * BIG_ENOUGH
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body) * 4))
    )

    path = tmp_path / source.relative_path
    with pytest.raises(ValueError, match="was cut off"):
        download(source, path)
    assert not path.exists()


def test_a_truncated_download_leaves_no_part_file(monkeypatch, tmp_path, source):
    """A half-file must not survive to look complete to the next run."""
    body = b"x" * BIG_ENOUGH
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body) * 4))
    )
    path = tmp_path / source.relative_path
    with pytest.raises(ValueError):
        download(source, path)
    assert list(tmp_path.glob("*.part")) == []


def test_an_unexpected_size_is_accepted_when_the_server_agrees(
    monkeypatch, tmp_path, source
):
    """The regression this module exists for.

    A file far smaller than anyone guessed is fine as long as the server sent
    exactly that many bytes. Nothing here may second-guess the host.
    """
    body = b"x" * (BIG_ENOUGH + 7)
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body)))
    )

    path = tmp_path / source.relative_path
    assert download(source, path) == len(body)


def test_an_error_page_served_as_success_is_rejected(monkeypatch, tmp_path, source):
    """Status 200 with an HTML body is the failure Content-Length cannot catch."""
    body = b"<html><body>404 not found</body></html>"
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body)))
    )

    path = tmp_path / source.relative_path
    with pytest.raises(ValueError, match="too small"):
        download(source, path)
    assert not path.exists()


def test_a_download_without_content_length_is_accepted(monkeypatch, tmp_path, source):
    """Some hosts send no length; the floor is then the only check available."""
    body = b"x" * BIG_ENOUGH
    monkeypatch.setattr(sources.urllib.request, "urlopen", fake_urlopen(body, None))

    path = tmp_path / source.relative_path
    assert download(source, path) == len(body)


def test_a_nested_destination_is_created(monkeypatch, tmp_path):
    nested = Source(
        key="nested",
        relative_path="gobet/file.xlsx",
        url="https://example.invalid/f",
        description="a nested input",
    )
    body = b"x" * BIG_ENOUGH
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body)))
    )

    path = tmp_path / nested.relative_path
    download(nested, path)
    assert path.exists()


# --------------------------------------------------------------------------
# verify(): what can be checked offline
# --------------------------------------------------------------------------


def test_verify_accepts_a_plausible_file(tmp_path, source):
    path = tmp_path / source.relative_path
    path.write_bytes(b"x" * BIG_ENOUGH)
    verify(source, path)


def test_verify_rejects_a_file_below_the_floor(tmp_path, source):
    path = tmp_path / source.relative_path
    path.write_bytes(b"nope")
    with pytest.raises(ValueError, match="too small"):
        verify(source, path)


def test_verify_notices_a_file_that_changed_since_download(tmp_path, source):
    path = tmp_path / source.relative_path
    path.write_bytes(b"x" * BIG_ENOUGH)
    record_size(tmp_path, source.key, BIG_ENOUGH)

    path.write_bytes(b"x" * (BIG_ENOUGH + 100))
    with pytest.raises(ValueError, match="when it was downloaded"):
        verify(source, path, tmp_path)


def test_verify_accepts_a_file_matching_its_recorded_size(tmp_path, source):
    path = tmp_path / source.relative_path
    path.write_bytes(b"x" * BIG_ENOUGH)
    record_size(tmp_path, source.key, BIG_ENOUGH)
    verify(source, path, tmp_path)


def test_verify_checks_a_recorded_checksum(tmp_path):
    body = b"x" * BIG_ENOUGH
    pinned = Source(
        key="pinned",
        relative_path="pinned.bin",
        url="https://example.invalid/p",
        description="a pinned input",
        sha256="0" * 64,
    )
    path = tmp_path / pinned.relative_path
    path.write_bytes(body)
    with pytest.raises(ValueError, match="sha256"):
        verify(pinned, path)


# --------------------------------------------------------------------------
# Recorded sizes
# --------------------------------------------------------------------------


def test_sizes_round_trip(tmp_path):
    assert read_sizes(tmp_path) == {}
    record_size(tmp_path, "counts", 12345)
    record_size(tmp_path, "cds", 678)
    assert read_sizes(tmp_path) == {"counts": 12345, "cds": 678}


def test_sizes_file_is_readable_json(tmp_path):
    record_size(tmp_path, "counts", 12345)
    written = json.loads((tmp_path / sources.SIZES_FILE).read_text())
    assert written == {"counts": 12345}


def test_unreadable_sizes_file_does_not_crash(tmp_path):
    (tmp_path / sources.SIZES_FILE).write_text("{ not json")
    assert read_sizes(tmp_path) == {}


# --------------------------------------------------------------------------
# fetch_all(): one bad host must not block the rest
# --------------------------------------------------------------------------


def test_one_failure_does_not_stop_the_other_downloads(monkeypatch, tmp_path):
    body = b"x" * BIG_ENOUGH
    failed_for = "Mus_musculus.GRCm39.cds.all.fa.gz"

    def opener(request, *args, **kwargs):
        if failed_for in requested_url(request):
            raise OSError("host unreachable")
        return FakeResponse(body, str(len(body)))

    monkeypatch.setattr(sources.urllib.request, "urlopen", opener)

    with pytest.raises(ValueError, match="1 of 8 inputs"):
        fetch_all(tmp_path)

    # The other seven are on disk, so retrying only costs the one that failed.
    present = [s for s in SOURCES.values() if s.path(tmp_path).exists()]
    assert len(present) == 7


def test_the_failure_message_names_every_broken_input(monkeypatch, tmp_path):
    def opener(request, *args, **kwargs):
        raise OSError("host unreachable")

    monkeypatch.setattr(sources.urllib.request, "urlopen", opener)

    with pytest.raises(ValueError) as failure:
        fetch_all(tmp_path)
    message = str(failure.value)
    assert "8 of 8 inputs" in message
    for key in SOURCES:
        assert key in message


def test_a_clean_fetch_records_every_size(monkeypatch, tmp_path):
    body = b"x" * BIG_ENOUGH
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body)))
    )

    paths = fetch_all(tmp_path)
    assert set(paths) == set(SOURCES)
    assert set(read_sizes(tmp_path)) == set(SOURCES)


def test_a_second_fetch_reuses_what_is_there(monkeypatch, tmp_path):
    body = b"x" * BIG_ENOUGH
    calls: list[str] = []

    def opener(request, *args, **kwargs):
        calls.append(requested_url(request))
        return FakeResponse(body, str(len(body)))

    monkeypatch.setattr(sources.urllib.request, "urlopen", opener)

    fetch_all(tmp_path)
    assert len(calls) == 8
    fetch_all(tmp_path)
    assert len(calls) == 8  # nothing re-downloaded


def test_force_re_downloads_everything(monkeypatch, tmp_path):
    body = b"x" * BIG_ENOUGH
    calls: list[str] = []

    def opener(request, *args, **kwargs):
        calls.append(requested_url(request))
        return FakeResponse(body, str(len(body)))

    monkeypatch.setattr(sources.urllib.request, "urlopen", opener)

    fetch_all(tmp_path)
    fetch_all(tmp_path, force=True)
    assert len(calls) == 16


# --------------------------------------------------------------------------
# Request headers and the manual fallback
# --------------------------------------------------------------------------


def test_a_descriptive_user_agent_is_sent(monkeypatch, tmp_path, source):
    """urllib's default is refused by some hosts; GtRNAdb answers it with 403."""
    body = b"x" * BIG_ENOUGH
    seen: list = []
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", fake_urlopen(body, str(len(body)), seen)
    )

    download(source, tmp_path / source.relative_path)

    assert len(seen) == 1
    sent = seen[0].get_header("User-agent")
    assert sent == sources.USER_AGENT
    assert "Python-urllib" not in sent


def test_the_user_agent_names_the_project_rather_than_a_browser():
    # Identifying the tool is the polite form; pretending to be Chrome is not.
    assert "codon-demand-marrow" in sources.USER_AGENT
    assert "Mozilla" not in sources.USER_AGENT


def test_manual_instructions_name_the_page_and_the_destination(tmp_path):
    trna = SOURCES["trna"]
    instructions = trna.manual_instructions(tmp_path)
    assert trna.page is not None
    assert trna.page in instructions
    assert str(trna.path(tmp_path)) in instructions


def test_manual_instructions_fall_back_to_the_direct_url(tmp_path, source):
    assert source.page is None
    assert source.url in source.manual_instructions(tmp_path)


def test_a_refused_download_is_reported_with_what_to_do(monkeypatch, tmp_path):
    """A 403 must end in instructions, not just a status code."""
    import urllib.error

    body = b"x" * BIG_ENOUGH
    refused = SOURCES["trna"].relative_path

    def opener(request, *args, **kwargs):
        if refused.split("/")[-1] in requested_url(request):
            raise urllib.error.HTTPError(
                requested_url(request), 403, "Forbidden", {}, None
            )
        return FakeResponse(body, str(len(body)))

    monkeypatch.setattr(sources.urllib.request, "urlopen", opener)

    with pytest.raises(ValueError) as failure:
        fetch_all(tmp_path)
    message = str(failure.value)
    assert "403" in message
    assert SOURCES["trna"].page in message
    assert str(SOURCES["trna"].path(tmp_path)) in message
