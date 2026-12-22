"""The record store's overlay: what ``apply_update`` writes in place of the store itself.

The LMDB record store (``QLMT_LMDB_PATH``) is never written after the full load made it.
``apply_update`` puts the pipeline's incremental updates in a small LMDB of its own beside it,
``<lmdb path>.updates.lmdb`` (a directory, as the store is):

``data``
    the store's keys (the 16 bytes of a record's UUID): a record put by an update, its JSON
    zlib-compressed as the store's are, or `TOMBSTONE` for a record an update deleted.
``meta``
    ``store`` -> the overlay's description, which is also ``apply_update``'s state, written in
    the same transactions as the records: ``{"format": 1, "role": "overlay", "keys": "uuid",
    "baseline": <label or null>, "baseline_from": ..., "applied": [labels], "partial": {label:
    [side]}, "updated": <ISO time>, "records": n, "tombstones": n, "zlib_level": n}``.

A reader looks in the overlay first: a tombstone is a record that is gone, a value is the
record, a miss is the main store's. The overlay belongs to one full load: its ``baseline`` is the
main store's (``baseline`` in the store's own ``meta``, which the pipeline's ``lux export
--format lmdb`` writes); one whose baseline is older than the main store's was made over the
store a newer load replaced, and is stale: never read, and dropped by the next ``apply_update``.

`OverlayWatcher` tells a server process that the overlay changed (written, made, or removed), at
most one ``os.stat`` a second, so ``LmdbCache`` reopens it and ``QLeverClient`` empties its cache
of QLever's answers.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time

#: An update's label, and a full build's (the baseline): its run's time, with ``-2``, ``-3``...
#: when two runs shared a second. Labels sort in time order.
LABEL = r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{6}(?:-[0-9]+)?"

#: The value of a deleted record in the overlay's ``data``: one NUL byte. A zlib stream (every
#: other value) starts with 0x78, so it cannot be one.
TOMBSTONE = b"\x00"

#: How often, at most, the overlay is looked at: one ``os.stat`` a second.
INTERVAL = 1.0


def overlay_path(lmdb_path: str) -> str:
    """The overlay beside the record store at `lmdb_path`."""
    return f"{lmdb_path.rstrip('/')}.updates.lmdb"


def read_description(env) -> dict:
    """An LMDB file's description, its ``meta`` db's ``store`` key; {} when it has none."""
    import lmdb

    with contextlib.suppress(lmdb.Error, ValueError):
        meta = env.open_db(b"meta", create=False)
        with env.begin(db=meta) as txn:
            raw = txn.get(b"store")
        if raw:
            about = json.loads(bytes(raw))
            if isinstance(about, dict):
                return about
    return {}


def label_or_none(value):
    """`value` when it is a label, else None."""
    if isinstance(value, str) and re.fullmatch(LABEL, value):
        return value
    return None


def is_stale(main_baseline, overlay_baseline) -> bool:
    """Whether an overlay made over `overlay_baseline` is out of date for a main store made at
    `main_baseline`: a newer full load replaced the store it was made over. A main store with no
    baseline leaves every overlay as it is."""
    return main_baseline is not None and (overlay_baseline is None or overlay_baseline < main_baseline)


class OverlayWatcher:
    """Whether a file has changed since it was last looked at, looking at most once every
    `interval` seconds. A change is a new modification time, inode or size, or the file
    appearing or going. Watching the overlay's ``data.mdb``: every commit writes it, a new
    overlay is a new inode, and a dropped one is gone."""

    def __init__(self, path: str, interval: float = INTERVAL, clock=None):
        self.path = path
        self.interval = interval
        self.clock = clock or time.monotonic
        self._seen = self._stat()
        self._checked = self.clock()

    def _stat(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_ino, st.st_size)

    def changed(self) -> bool:
        """True once for each change seen; False when it looked less than `interval` ago."""
        now = self.clock()
        if now - self._checked < self.interval:
            return False
        self._checked = now
        seen = self._stat()
        if seen == self._seen:
            return False
        self._seen = seen
        return True


def watched_file(lmdb_path: str) -> str:
    """The file a change to the overlay of the store at `lmdb_path` shows in."""
    return os.path.join(overlay_path(lmdb_path), "data.mdb")


def watcher_for(settings):
    """An `OverlayWatcher` on the record store's overlay, or None when no LMDB record store is
    configured (nothing then patches this deployment's records)."""
    if not (getattr(settings, "use_lmdb_data_cache", False) and getattr(settings, "lmdb_path", "")):
        return None
    return OverlayWatcher(watched_file(settings.lmdb_path))
