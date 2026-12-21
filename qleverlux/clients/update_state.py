"""Noticing that ``apply_update`` has patched the deployment.

``apply_update`` records each update it applies in a state file beside the LMDB record
store, ``<lmdb path>.applied.json``, written by rename. A server process that caches
QLever's answers (``QLeverClient``) watches that file, and empties its cache when the file
changes, so it does not go on serving results from before the update until they are evicted.
"""

from __future__ import annotations

import os
import time

#: How often, at most, the state file is looked at: one ``os.stat`` a second.
INTERVAL = 1.0


def state_path(lmdb_path: str) -> str:
    """The state file ``apply_update`` keeps for the record store at `lmdb_path`."""
    return f"{lmdb_path.rstrip('/')}.applied.json"


class StateWatcher:
    """Whether a file has changed since it was last looked at, looking at most once every
    `interval` seconds. A change is a new modification time, inode or size (the file is
    replaced by rename, so a new inode each time), or the file appearing or going."""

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


def watcher_for(settings):
    """A `StateWatcher` on the record store's state file, or None when no LMDB record
    store is configured (nothing then patches this deployment's records)."""
    if not (getattr(settings, "use_lmdb_data_cache", False) and getattr(settings, "lmdb_path", "")):
        return None
    return StateWatcher(state_path(settings.lmdb_path))
