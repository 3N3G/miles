"""Opt-in Hub path sharding, without moving an original or deleting old uploads."""

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path

LAYOUT_FILE = "archive-layout.json"


def archive_paths(directory, names):
    manifest = directory / LAYOUT_FILE
    if not manifest.exists():
        return {name: name for name in names}
    layout = json.loads(manifest.read_text())
    if layout["schema_version"] != 1 or layout["scheme"] != "filename_sha256_prefix_2":
        raise ValueError("Unsupported archive layout")
    parents = {Path(name) for name in layout["sharded_directories"]}
    if any(path.is_absolute() or ".." in path.parts for path in parents):
        raise ValueError("Archive layout escaped its run")
    result = {}
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Archive entry escaped its run")
        if relative.parent in parents:
            bucket = hashlib.sha256(relative.name.encode()).hexdigest()[:2]
            parent = relative.parent.with_name(relative.parent.name + "_sharded")
            result[name] = str(parent / bucket / relative.name)
        else:
            result[name] = name
    if len(set(result.values())) != len(result):
        raise ValueError("Archive layout has a path collision")
    return result


def stored_path(name, entry):
    # Old immutable receipts predate layout manifests and retain their original
    # path. New receipts explicitly pin their uploaded relative path.
    result = entry.get("archive_path", name)
    relative = Path(result)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Stored archive path escaped its run")
    return result


@contextlib.contextmanager
def upload_view(directory, entries):
    if entries is None:
        yield directory
        return
    cache = directory / ".cache"
    if cache.is_symlink():
        raise ValueError("Archive staging cache must belong to its run")
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="archive-view-", dir=cache) as temporary:
        view = Path(temporary) / directory.name
        view.mkdir()
        for name, entry in entries.items():
            source = directory / name
            if source.is_symlink() or not source.is_file():
                raise ValueError("Archive source is not an original regular file")
            target = view / stored_path(name, entry)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
        yield view
