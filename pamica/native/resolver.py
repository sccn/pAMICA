"""Resolve the native AMICA binary for the host platform (epic #165, phase 3).

The dependency-free binaries built by ``.github/workflows/release-binaries.yml``
are attached to each GitHub release. This module maps the host to the right asset
and returns a runnable path, downloading and caching (with a SHA-256 check) on
first use. Set ``PAMICA_NATIVE_BINARY`` to a local path to bypass all of this
(used by the tests and for a hand-built binary).

Release assets never change, so a cached binary is keyed by its release tag and
served without a network call. ``"latest"`` is a moving alias: it is resolved to
a concrete tag first and cached under that tag, so a new release is picked up
(issue #331). The tag and SHA-256 in use are logged at INFO level.
"""

from __future__ import annotations

import hashlib
import http.client
import logging
import os
import platform
import re
import stat
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_GITHUB = "https://github.com"
_REPO = os.environ.get("PAMICA_NATIVE_REPO", "sccn/pAMICA")
_ENV_BINARY = "PAMICA_NATIVE_BINARY"
_ENV_CACHE = "PAMICA_NATIVE_CACHE"

# windows-arm64 has no native binary yet (issue #173); Windows 11 ARM runs the
# x64 binary via emulation, so it maps there until a native one exists.
_TAG_ALIAS = {"windows-arm64": "windows-x64"}

_LATEST = "latest"
_LATEST_TIMEOUT = 5.0  # seconds, for the latest-release lookup
_STALL_TIMEOUT = 30.0  # seconds a download may go without receiving any data

# What makes "latest" fall back to a cached release. OSError covers URLError,
# HTTPError and timeouts; HTTPException covers a malformed or truncated response.
# OSError also covers a cache that cannot be written, on purpose: a shared
# read-only cache or a full disk keeps working on the release it already holds,
# with a warning that names the error, when a newer one is published.
_FETCH_ERRORS = (OSError, http.client.HTTPException)


def platform_tag() -> str:
    """The release-asset tag for the host, e.g. ``linux-x64``.

    Raises ``RuntimeError`` for a platform no binary is built for (rather than
    silently returning a tag whose asset does not exist)."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin":
        if machine in ("arm64", "aarch64"):
            return "macos-arm64"
        raise RuntimeError(
            f"No native AMICA binary for macOS/{machine} (only Apple Silicon "
            "macos-arm64 is built). Build one with native/build.sh, or set "
            f"{_ENV_BINARY}."
        )
    if system == "Linux":
        if machine in ("x86_64", "amd64"):
            return "linux-x64"
        if machine in ("aarch64", "arm64"):
            return "linux-arm64"
    if system == "Windows":
        if machine in ("amd64", "x86_64"):
            return "windows-x64"
        if machine in ("arm64", "aarch64"):
            return "windows-arm64"
    raise RuntimeError(
        f"No native AMICA binary for {system}/{machine}. Set {_ENV_BINARY} to a "
        "locally built binary."
    )


def asset_name(tag: str) -> str:
    """Release-asset filename for a platform tag (applying the arm64->x64
    Windows alias and the .exe suffix)."""
    resolved = _TAG_ALIAS.get(tag, tag)
    ext = ".exe" if resolved.startswith("windows") else ""
    return f"amica15-{resolved}{ext}"


def _default_cache() -> Path:
    if env := os.environ.get(_ENV_CACHE):
        return Path(env)
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "pamica" / "bin"
    return Path.home() / ".cache" / "pamica" / "bin"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(binary: Path, sha256_file: Path) -> None:
    """Verify ``binary`` against a ``sha256sum``-format file (``<hex>  <name>``).
    Raises ``ValueError`` on mismatch so a corrupt/tampered download never runs."""
    expected = sha256_file.read_text().split()[0].lower()
    actual = _sha256(binary)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {binary.name}: expected {expected}, got "
            f"{actual}. Refusing to use a binary that does not match its checksum."
        )


def _download(url: str, dest: Path) -> None:
    # The timeout bounds each socket operation, not the transfer: a slow download
    # completes, and a stalled one raises instead of hanging.
    with urllib.request.urlopen(url, timeout=_STALL_TIMEOUT) as r:  # noqa: S310 (fixed github.com host)
        dest.write_bytes(r.read())


def resolve_latest_tag(
    opener: Callable[..., Any] = urllib.request.urlopen,
    *,
    timeout: float = _LATEST_TIMEOUT,
) -> str:
    """The tag of the newest GitHub release, e.g. ``v0.4.0``.

    Reads the redirect target of ``releases/latest``, which unlike the REST API
    has no per-address hourly quota. ``opener`` has the signature of
    ``urllib.request.urlopen``. Raises ``OSError`` or
    ``http.client.HTTPException`` when the lookup fails, including when the
    response does not lead to a release (no release yet, or a captive portal).
    """
    request = urllib.request.Request(
        f"{_GITHUB}/{_REPO}/releases/latest", method="HEAD"
    )
    with opener(request, timeout=timeout) as response:
        target = response.geturl()
    # The tag becomes a cache directory, so accept a plain path segment only.
    match = re.search(r"/releases/tag/(\w[\w.+-]*)$", urlsplit(target).path, re.ASCII)
    if match is None:
        raise OSError(f"{request.full_url} led to {target}, which names no release tag")
    return match[1]


def _release_key(tag: str) -> tuple[int, ...] | None:
    """Sort key of a final release tag (``v0.10.0`` -> ``(0, 10, 0)``), or None
    for anything else. Pre-releases are excluded because GitHub never reports
    one as the latest release."""
    if not re.fullmatch(r"v?\d+(\.\d+)*", tag, re.ASCII):
        return None
    return tuple(int(part) for part in tag.removeprefix("v").split("."))


def _newest_cached(cache: Path, asset: str) -> tuple[str, Path] | None:
    """The newest cached release of ``asset`` as ``(tag, path)``, or None.

    A binary under ``latest/``, where pamica 0.4.0 and earlier cached the alias,
    is used only when no tagged one exists, because its release is unknown.
    """
    tagged = [
        (key, path.parent.name, path)
        for path in cache.glob(f"*/{asset}")
        if (key := _release_key(path.parent.name)) is not None
    ]
    if tagged:
        _, tag, path = max(tagged)
        return tag, path
    legacy = cache / _LATEST / asset
    return (f"{_LATEST} (release unknown)", legacy) if legacy.exists() else None


def _fetch(release: str, asset: str, sha_asset: str, cached: Path) -> None:
    """Download ``asset`` of ``release`` to ``cached``, verifying its SHA-256."""
    base = f"{_GITHUB}/{_REPO}/releases/download/{release}"
    cached.parent.mkdir(parents=True, exist_ok=True)
    # Download to a private staging dir on the SAME filesystem, verify, mark
    # executable, then atomically move into place -- so a file only ever exists at
    # `cached` (the path future calls return unchecked) once it has passed its
    # SHA-256. A failed download/verify never lands there (no cache poisoning, no
    # execute-before-verify on Windows), and the atomic rename makes concurrent
    # cold-cache callers safe.
    with tempfile.TemporaryDirectory(dir=cached.parent) as td:
        staged = Path(td) / asset
        staged_sha = Path(td) / sha_asset
        _download(f"{base}/{asset}", staged)
        _download(f"{base}/{sha_asset}", staged_sha)
        verify_checksum(staged, staged_sha)
        staged.chmod(staged.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(staged, cached)


def _resolve_latest(cache: Path, asset: str, sha_asset: str) -> tuple[str, Path]:
    """``(tag, path)`` of the newest release's binary, downloaded if needed, or
    of the newest cached one, with a warning, when GitHub cannot provide it or
    the cache cannot store it (see ``_FETCH_ERRORS``).

    A checksum mismatch still raises: it is a bad download, not an outage.
    """
    attempted = "look up the latest release"
    try:
        release = resolve_latest_tag()
        cached = cache / release / asset
        if not cached.exists():
            attempted = f"download the latest release {release}"
            _fetch(release, asset, sha_asset, cached)
        return release, cached
    except _FETCH_ERRORS as exc:
        newest = _newest_cached(cache, asset)
        if newest is None:
            raise RuntimeError(
                f"Could not {attempted} ({exc}), and no native binary {asset} is "
                f"cached under {cache}. Check the network connection and that the "
                f"cache directory is writable ({_ENV_CACHE} moves it), or set "
                f"{_ENV_BINARY}."
            ) from exc
        logger.warning(
            "Could not %s (%s); using the newest cached native AMICA binary, %s, "
            "at %s. It may be older than the latest release.",
            attempted,
            exc,
            *newest,
        )
        return newest


def _log_binary(source: str, path: Path) -> None:
    """Log which reference binary is in use, so a parity report can name it."""
    if logger.isEnabledFor(logging.INFO):  # hashing reads the whole binary
        logger.info(
            "Native AMICA binary: %s, SHA-256 %s, at %s", source, _sha256(path), path
        )


def resolve(version: str = _LATEST, *, download: bool = True) -> Path:
    """Return a runnable path to the native AMICA binary for this host.

    Resolution order: ``PAMICA_NATIVE_BINARY`` env override -> cached download ->
    fresh download from the ``version`` release (verified against its ``.sha256``
    asset, then marked executable). ``download=False`` restricts to the override
    and cache (no network), raising if neither is present.

    A tag such as ``"v0.4.0"`` needs the network only until it is cached.
    ``"latest"`` looks up the newest release on every call and uses that tag. If
    the lookup or the download fails, or the cache cannot be written, it warns
    and returns the newest cached release; with ``download=False`` it returns
    that release directly.
    """
    if override := os.environ.get(_ENV_BINARY):
        # resolve() so a relative override still runs under the engine's tempdir cwd.
        path = Path(override).resolve()
        if not path.exists():
            raise FileNotFoundError(f"{_ENV_BINARY}={override} does not exist.")
        _log_binary(f"{_ENV_BINARY} override", path)
        return path

    platform_ = platform_tag()
    asset = asset_name(platform_)
    sha_asset = f"amica15-{_TAG_ALIAS.get(platform_, platform_)}.sha256"
    cache = _default_cache()

    if version != _LATEST:
        release = version
        # `version` is used as a path segment; guard against traversal ("../").
        path = cache / Path(version).name / asset
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"No cached native binary at {path} and download=False. Cut a "
                    f"release with the binary attached, or set {_ENV_BINARY}."
                )
            _fetch(version, asset, sha_asset, path)
    elif download:
        release, path = _resolve_latest(cache, asset, sha_asset)
    elif newest := _newest_cached(cache, asset):
        release, path = newest
    else:
        raise FileNotFoundError(
            f"No cached native binary {asset} under {cache} and download=False. "
            f"Allow the download, or set {_ENV_BINARY}."
        )
    _log_binary(release, path)
    return path
