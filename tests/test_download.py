import hashlib

import pytest

from epic_acquire import (
    DownloadError,
    SourceFile,
    download_file,
    verify_file,
)


class FakeResponse:
    def __init__(self, status_code, content, headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size):
        for offset in range(0, len(self.content), chunk_size):
            yield self.content[offset : offset + chunk_size]


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def get(self, url, **kwargs):
        self.requests.append((url, kwargs))
        return self.responses.pop(0)


def source_for(content, name="artifact.bin"):
    return SourceFile(
        name=name,
        url=f"https://example.test/{name}",
        size=len(content),
        checksum_algorithm="md5",
        checksum=hashlib.md5(content).hexdigest(),
    )


def test_verify_accepts_valid_file(tmp_path):
    source = source_for(b"good")
    path = tmp_path / source.name
    path.write_bytes(b"good")

    result = verify_file(path, source)

    assert result.status == "verified"
    assert result.actual_size == 4
    assert result.actual_checksum == source.checksum


def test_verify_rejects_corrupt_file(tmp_path):
    source = source_for(b"good")
    path = tmp_path / source.name
    path.write_bytes(b"bad!")

    result = verify_file(path, source)

    assert result.status == "corrupt"
    assert result.actual_size == source.size
    assert result.actual_checksum != source.checksum


def test_verify_rejects_wrong_size(tmp_path):
    source = source_for(b"good")
    path = tmp_path / source.name
    path.write_bytes(b"short")

    result = verify_file(path, source)

    assert result.status == "corrupt"
    assert result.actual_size == 5
    assert result.actual_checksum is None


def test_verify_reports_missing_file(tmp_path):
    source = source_for(b"good")

    result = verify_file(tmp_path / source.name, source)

    assert result.status == "missing"
    assert result.actual_size is None
    assert result.actual_checksum is None


def test_download_resumes_matching_partial_response(tmp_path):
    content = b"goodbye"
    source = source_for(content)
    destination = tmp_path / source.name
    partial = destination.with_name(destination.name + ".partial")
    partial.write_bytes(b"good")
    session = FakeSession(
        FakeResponse(206, b"bye", {"Content-Range": "bytes 4-6/7"})
    )

    result = download_file(source, destination, session)

    assert result == destination
    assert destination.read_bytes() == content
    assert not partial.exists()
    assert session.requests[0][1]["headers"] == {"Range": "bytes=4-"}


def test_download_restarts_when_server_ignores_range(tmp_path):
    content = b"good"
    source = source_for(content)
    destination = tmp_path / source.name
    partial = destination.with_name(destination.name + ".partial")
    partial.write_bytes(b"bad")
    session = FakeSession(FakeResponse(200, content))

    download_file(source, destination, session)

    assert destination.read_bytes() == content
    assert session.requests[0][1]["headers"] == {"Range": "bytes=3-"}


def test_download_rejects_mismatched_content_range(tmp_path):
    content = b"goodbye"
    source = source_for(content)
    destination = tmp_path / source.name
    partial = destination.with_name(destination.name + ".partial")
    partial.write_bytes(b"good")
    session = FakeSession(
        FakeResponse(206, b"bye", {"Content-Range": "bytes 3-5/7"})
    )

    with pytest.raises(DownloadError, match="Content-Range"):
        download_file(source, destination, session)

    assert partial.read_bytes() == b"good"
    assert not destination.exists()


def test_download_does_not_replace_existing_file_after_bad_transfer(tmp_path):
    source = source_for(b"good")
    destination = tmp_path / source.name
    destination.write_bytes(b"old!")
    session = FakeSession(FakeResponse(200, b"bad!"))

    with pytest.raises(DownloadError, match="checksum"):
        download_file(source, destination, session)

    assert destination.read_bytes() == b"old!"


def test_download_skips_network_for_verified_destination(tmp_path):
    source = source_for(b"good")
    destination = tmp_path / source.name
    destination.write_bytes(b"good")
    session = FakeSession()

    assert download_file(source, destination, session) == destination
    assert session.requests == []
