"""Download and extract benchmark archives, safely when several processes share a data root."""

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import fsspec


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, path: Path, checksum: str) -> None:
    """Download `url` to `path` unless a file with MD5 `checksum` is already there.

    The download goes to a private temporary file, is checked, and is then published with an
    atomic `os.replace`, so concurrent calls never see a partial file.
    """
    if path.exists() and md5(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as f:
        part = Path(f.name)
        with urllib.request.urlopen(url) as r:
            shutil.copyfileobj(r, f)
    if (got := md5(part)) != checksum:
        part.unlink()
        raise OSError(f"MD5 mismatch for {path.name}: expected {checksum}, got {got}")
    os.replace(part, path)


def extract(archive: Path, root: Path) -> None:
    """Extract the files of the zip `archive` into `root`, each published atomically."""
    with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if member.endswith("/"):
                continue
            target = root / member
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(z.extract(member, tmp), target)


def extract_remote(
    url: str, root: Path, select: Callable[[str], bool], strip: str = "", block_size: int = 2**23
) -> None:
    """Extract the members of the remote zip `url` that `select` picks into `root`.

    Reads only the central directory and the picked members, with HTTP range requests, so a
    few files can be taken from a huge archive. `strip` is a prefix removed from member names.
    Members already in `root` at their full size are skipped; the others are checked against
    their CRC (by `zipfile`) and each published atomically.
    """
    fs, path = fsspec.core.url_to_fs(url)
    with fs.open(path, block_size=block_size) as f, zipfile.ZipFile(f) as z:
        for info in z.infolist():
            if info.is_dir() or not select(info.filename):
                continue
            target = root / info.filename.removeprefix(strip)
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=target.parent, suffix=".part", delete=False
            ) as out:
                part = Path(out.name)
                try:
                    with z.open(info) as member:
                        shutil.copyfileobj(member, out)
                except BaseException:
                    part.unlink()
                    raise
            os.replace(part, target)
