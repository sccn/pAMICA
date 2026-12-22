"""Tests for how the native resolver handles ``version="latest"`` (issue #331).

A local HTTP server stands in for github.com: it serves release files from disk
and answers ``releases/latest`` with GitHub's redirect, so the resolver's own
lookup, download, checksum and cache code runs over a real connection. Stopping
the server is the offline case.
"""

import hashlib
import http.server
import io
import logging
import os
import socket
import threading
import urllib.response
from email.message import Message
from pathlib import Path

import pytest

from pamica.native import resolver

ASSET = "amica15-linux-x64"
LOGGER = "pamica.native.resolver"


class GitHubLike:
    """Releases on disk, served at github.com's paths by a local server."""

    def __init__(self, root: Path):
        self.root = root
        self.latest: str | None = None
        self.requests: list[str] = []
        self.stall_downloads = False
        self._stopped = threading.Event()
        site = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args):
                super().__init__(*args, directory=str(root))

            def send_head(self):
                site.requests.append(self.path)
                prefix, _, tail = self.path.partition("/releases/")
                if tail == "latest":
                    # GitHub redirects to the release list when there is none.
                    page = f"/tag/{site.latest}" if site.latest else ""
                    self.send_response(302)
                    self.send_header("Location", f"{prefix}/releases{page}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None
                if site.stall_downloads and tail.startswith("download/"):
                    # Promise a body, then send none of it.
                    self.send_response(200)
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    site._stopped.wait(timeout=30)
                    return None
                return super().send_head()

            def log_message(self, format, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def publish(self, tag: str, content: bytes | None, *, sha: str | None = None):
        """Make ``tag`` the latest release; ``content=None`` attaches no binary."""
        releases = self.root / resolver._REPO / "releases"
        page = releases / "tag" / tag
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(tag)
        if content is not None:
            files = releases / "download" / tag
            files.mkdir(parents=True, exist_ok=True)
            (files / ASSET).write_bytes(content)
            digest = sha or hashlib.sha256(content).hexdigest()
            (files / f"{ASSET}.sha256").write_text(f"{digest}  {ASSET}\n")
        self.latest = tag

    def stop(self):
        self._stopped.set()
        if self._thread.is_alive():
            self._server.shutdown()
            self._server.server_close()
            self._thread.join()


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """An empty cache on a Linux x64 host, with no binary override."""
    monkeypatch.delenv("PAMICA_NATIVE_BINARY", raising=False)
    monkeypatch.setenv("PAMICA_NATIVE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    return tmp_path / "cache"


@pytest.fixture
def github(monkeypatch, tmp_path, cache):
    (tmp_path / "site").mkdir()
    server = GitHubLike(tmp_path / "site")
    monkeypatch.setattr(resolver, "_GITHUB", server.url)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield server
    server.stop()


def _put(cache: Path, name: str, content: bytes = b"cached") -> Path:
    path = cache / name / ASSET
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    return path


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# --------------------------------------------------------------------------
# Tag lookup
# --------------------------------------------------------------------------
def test_resolver_latest_tag_reads_the_redirect(github):
    github.publish("v0.4.0", b"x")
    assert resolver.resolve_latest_tag() == "v0.4.0"


def test_resolver_latest_tag_rejects_the_release_list(github):
    """A repository without a release redirects to its (existing) list page."""
    github.publish("v0.4.0", b"x")
    github.latest = None
    with pytest.raises(OSError, match="names no release tag"):
        resolver.resolve_latest_tag()


@pytest.mark.parametrize("tag", ["", "..", "nested/tag", "../v0.4.0", ".hidden"])
def test_resolver_latest_tag_rejects_an_unusable_tag(tag):
    """The tag names a cache directory, so it must be one plain path segment.

    The response is a successful one that ended at ``url``; over a server these
    pages would be a 404, which raises before the tag is looked at.
    """
    url = f"https://github.com/sccn/pAMICA/releases/tag/{tag}"

    def opener(request, timeout):
        return urllib.response.addinfourl(io.BytesIO(), Message(), url, 200)

    with pytest.raises(OSError, match="names no release tag"):
        resolver.resolve_latest_tag(opener)


def test_resolver_latest_tag_lookup_times_out(monkeypatch):
    """A server that accepts the connection and never answers must not hang."""
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        monkeypatch.setattr(resolver, "_GITHUB", url)
        with pytest.raises(TimeoutError):
            resolver.resolve_latest_tag(timeout=0.2)


# --------------------------------------------------------------------------
# "latest" follows the newest release
# --------------------------------------------------------------------------
def test_resolver_latest_is_cached_under_its_tag_and_follows_new_releases(
    github, cache, caplog
):
    github.publish("v0.3.3", b"old release")
    old = resolver.resolve()
    assert old == cache / "v0.3.3" / ASSET
    assert os.access(old, os.X_OK)

    github.publish("v0.4.0", b"new release")
    new = resolver.resolve()
    assert new == cache / "v0.4.0" / ASSET
    assert new.read_bytes() == b"new release"
    assert old.read_bytes() == b"old release"  # still there for a pinned run
    assert not (cache / "latest").exists()
    assert _warnings(caplog) == []


def test_resolver_ignores_a_stale_latest_directory(github, cache):
    """The reported bug: ``latest/`` from an earlier pamica was served forever."""
    _put(cache, "latest", b"stale")
    github.publish("v0.4.0", b"current")
    assert resolver.resolve().read_bytes() == b"current"


def test_resolver_downloads_the_latest_release_once(github):
    github.publish("v0.4.0", b"x")
    assert resolver.resolve() == resolver.resolve()
    assert sum(path.endswith(f"/{ASSET}") for path in github.requests) == 1


# --------------------------------------------------------------------------
# Fallback to the cache
# --------------------------------------------------------------------------
def test_resolver_offline_uses_the_newest_cached_release(github, cache, caplog):
    # Numeric order: v0.10.0 is newer than v0.9.1. A pre-release, an unparsable
    # name and the old "latest" alias never outrank a release.
    for name in ("v0.9.1", "v0.10.0", "v0.3.3", "v0.11.0rc1", "zzz", "latest"):
        _put(cache, name)
    (cache / "v0.12.0").mkdir()  # left behind by a failed download
    github.stop()

    path = resolver.resolve()
    assert path == cache / "v0.10.0" / ASSET
    (message,) = _warnings(caplog)
    assert "look up the latest release" in message
    assert "v0.10.0" in message and str(path) in message


def test_resolver_offline_uses_the_legacy_latest_directory_last(github, cache, caplog):
    legacy = _put(cache, "latest")
    github.stop()
    assert resolver.resolve() == legacy
    (message,) = _warnings(caplog)
    assert "release unknown" in message and str(legacy) in message


def test_resolver_offline_with_an_empty_cache_raises(github):
    github.stop()
    with pytest.raises(RuntimeError, match="PAMICA_NATIVE_BINARY"):
        resolver.resolve()


def test_resolver_falls_back_when_the_download_stalls(
    github, cache, caplog, monkeypatch
):
    monkeypatch.setattr(resolver, "_STALL_TIMEOUT", 0.2)
    cached = _put(cache, "v0.4.0")
    github.publish("v0.5.0", b"new release")
    github.stall_downloads = True
    assert resolver.resolve() == cached
    (message,) = _warnings(caplog)
    assert "download the latest release v0.5.0" in message and "timed out" in message


def test_resolver_falls_back_when_the_cache_cannot_be_written(github, cache, caplog):
    """Intentional: a read-only cache keeps serving the release it holds."""
    cached = _put(cache, "v0.4.0")
    # A file where the tag directory goes fails the write on every platform;
    # permission bits do not (Windows, or running as root).
    (cache / "v0.5.0").write_bytes(b"")
    github.publish("v0.5.0", b"new release")
    assert resolver.resolve() == cached
    (message,) = _warnings(caplog)
    assert "download the latest release v0.5.0" in message
    assert str(cache / "v0.5.0") in message.partition(";")[0]  # the actual error


def test_resolver_empty_unwritable_cache_error_mentions_the_cache(github, cache):
    cache.write_bytes(b"")
    github.publish("v0.4.0", b"x")
    with pytest.raises(RuntimeError, match="writable") as excinfo:
        resolver.resolve()
    assert "PAMICA_NATIVE_CACHE" in str(excinfo.value)


def test_resolver_falls_back_when_the_release_has_no_binary_yet(github, cache, caplog):
    """A release exists for some minutes before its binaries are attached."""
    cached = _put(cache, "v0.4.0")
    github.publish("v0.5.0", None)
    assert resolver.resolve() == cached
    (message,) = _warnings(caplog)
    assert "download the latest release v0.5.0" in message and "404" in message


def test_resolver_latest_checksum_mismatch_raises_despite_a_cache(github, cache):
    _put(cache, "v0.4.0")
    github.publish("v0.5.0", b"tampered", sha="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolver.resolve()
    assert not (cache / "v0.5.0" / ASSET).exists()


# --------------------------------------------------------------------------
# No network where none is needed
# --------------------------------------------------------------------------
def test_resolver_cached_pin_and_download_false_make_no_request(github, cache, caplog):
    github.publish("v0.5.0", b"x")
    pinned = _put(cache, "v0.3.3")
    newest = _put(cache, "v0.4.0")
    assert resolver.resolve("v0.3.3") == pinned
    assert resolver.resolve("latest", download=False) == newest
    assert github.requests == []
    assert _warnings(caplog) == []


def test_resolver_uncached_pin_never_falls_back(github, cache):
    _put(cache, "v0.4.0")
    github.stop()
    with pytest.raises(OSError):
        resolver.resolve("v0.3.3")


# --------------------------------------------------------------------------
# The binary in use is logged
# --------------------------------------------------------------------------
@pytest.mark.parametrize("version", ["latest", "v0.4.0"])
def test_resolver_logs_the_tag_and_sha256(github, caplog, version):
    github.publish("v0.4.0", b"the binary")
    digest = hashlib.sha256(b"the binary").hexdigest()
    for _ in ("downloaded", "cached"):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=LOGGER):
            resolver.resolve(version)
        (record,) = caplog.records
        assert record.levelno == logging.INFO
        assert "v0.4.0" in record.getMessage() and digest in record.getMessage()


def test_resolver_logs_the_sha256_of_an_override(monkeypatch, tmp_path, caplog):
    local = tmp_path / "amica15"
    local.write_bytes(b"local build")
    monkeypatch.setenv("PAMICA_NATIVE_BINARY", str(local))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        resolver.resolve()
    assert "PAMICA_NATIVE_BINARY" in caplog.text
    assert hashlib.sha256(b"local build").hexdigest() in caplog.text
