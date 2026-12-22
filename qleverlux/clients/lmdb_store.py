"""LMDB record cache: zlib-compressed JSON keyed by identifier.

An alternative to the PostgreSQL document cache for single-process or
read-mostly deployments. Written by ``files/load-json-to-postgres.py``, or for
Wikidata by the data pipeline's ``make_wikidata_lmdb.py``.

How an identifier becomes a key is ``QLMT_LMDB_KEY_FORMAT``:

* ``uuid`` - the 16 raw bytes of the UUID (the LUX stores)
* ``text`` - the identifier as UTF-8
* ``qid`` - a Wikidata Q number as a 4 byte big-endian int, then one character
  for the type the record was built as. The same Q-id is cached once per type
  (Q90 is a place, and a concept), so the type is part of the key; it comes
  from the record class in the URL, and the character from the store's own
  ``types`` table, so the writer stays the only owner of the codes.

The store itself is never written after the full load made it: ``apply_update`` (the
pipeline's incremental updates) writes a small overlay beside it,
``<lmdb path>.updates.lmdb`` (``clients/overlay.py``), and a read looks there first. The
store is opened ``readonly=True, lock=False``; the overlay, which a writer changes while
the server reads it, ``lock=True``, so the server's user must be able to write its
``lock.mdb``. Only a ``uuid`` store has an overlay.
"""

from __future__ import annotations

import os
import re
import zlib
from uuid import UUID

import lmdb
import ujson as json

from qleverlux.clients.overlay import (
    TOMBSTONE,
    OverlayWatcher,
    is_stale,
    label_or_none,
    overlay_path,
    read_description,
    watched_file,
)
from qleverlux.enums import CLASS_TO_TYPE

QID = re.compile(r"Q[1-9][0-9]*$")
UINT32_MAX = 2**32 - 1

#: What the overlay's lookup returns for a key it does not hold.
_MISS = object()


def normalise_identifier(key_format, identifier):
    """The identifier in canonical form, or ValueError if it cannot be one."""
    if key_format == "uuid":
        return str(UUID(identifier))
    if key_format == "uuidb":
        return UUID(identifier).bytes
    if key_format == "qid" and not QID.match(identifier):
        raise ValueError(f"Not a Wikidata Q-id: {identifier}")
    return identifier


class LmdbCache:
    """Read-only handle on the LMDB document cache, and on its overlay when there is one."""

    def __init__(self, settings):
        self.settings = settings
        self.env = None
        self.db = None
        #: Linked Art type -> key character, from the store (qid keys only).
        self.type_codes = {}
        #: The full build the store was made from (its meta's ``baseline``), or None.
        self.baseline = None
        #: The overlay ``apply_update`` writes, when there is one that is not stale.
        self.overlay = None
        self.overlay_db = None
        self._overlay_watch = None
        #: What was last said about the overlay, so a reopen that changes nothing is quiet.
        self._overlay_said = None

    @property
    def enabled(self) -> bool:
        return self.settings.use_lmdb_data_cache and self.settings.lmdb_path != ""

    @property
    def overlay_path(self) -> str:
        return overlay_path(self.settings.lmdb_path)

    def connect(self):
        print(f"Connecting to LMDB: {self.settings.lmdb_path}")
        if self.env is None:
            self.env = lmdb.open(
                self.settings.lmdb_path, max_dbs=3, readonly=True, lock=False
            )
        if self.db is None:
            self.db = self.env.open_db(b"data", dupsort=False)
        if self.settings.lmdb_key_format == "qid" and not self.type_codes:
            types_db = self.env.open_db(b"types", dupsort=False)
            with self.env.begin() as txn:
                self.type_codes = {
                    k.decode("utf-8"): v for k, v in txn.cursor(db=types_db)
                }
        if self.settings.lmdb_key_format == "uuid" and self._overlay_watch is None:
            self.baseline = label_or_none(read_description(self.env).get("baseline"))
            self._overlay_watch = OverlayWatcher(watched_file(self.settings.lmdb_path))
            self.open_overlay()
        # And make a new txn for each request

    def open_overlay(self):
        """(Re)open the overlay as it is now: none, stale, or the one to read first."""
        self._close_overlay()
        path = self.overlay_path
        if not os.path.isfile(os.path.join(path, "data.mdb")):
            self._say(None, f"LMDB overlay {path}: none")
            return
        try:
            env = lmdb.open(path, max_dbs=2, readonly=True, lock=True, subdir=True)
        except lmdb.Error as e:
            self._say(("error", str(e)), f"WARNING: the LMDB overlay {path} cannot be opened ({e}): "
                      f"records are served without the updates applied to them. The user the "
                      f"server runs as must be able to write {path}/lock.mdb.")
            return
        try:
            db = env.open_db(b"data", create=False)
        except lmdb.Error:
            env.close()                       # being made: its first commit is not there yet
            self._say(None, f"LMDB overlay {path}: none")
            return
        about = read_description(env)
        baseline = label_or_none(about.get("baseline"))
        if is_stale(self.baseline, baseline):
            env.close()
            self._say(("stale", baseline), f"WARNING: the LMDB overlay {path} is stale (made over "
                      f"baseline {baseline or 'none'}, the store's is {self.baseline}) and is not "
                      f"read: run apply_update")
            return
        self.overlay, self.overlay_db = env, db
        # the updates applied to the records: whole, or the lmdb side alone (--no-qlever)
        partial = about.get("partial") or {}
        applied = sorted(set(about.get("applied") or ())
                         | {label for label, sides in partial.items() if "lmdb" in sides})
        self._say(("open", baseline, tuple(applied)),
                  f"LMDB overlay {path}: baseline {baseline or 'none'}, {len(applied)} update(s) "
                  f"applied{f' (last {applied[-1]})' if applied else ''}, "
                  f"{about.get('records', '?')} record(s), {about.get('tombstones', '?')} tombstone(s)")

    def _say(self, what, message):
        if what != self._overlay_said:
            self._overlay_said = what
            print(message)

    def _close_overlay(self):
        if self.overlay is not None:
            self.overlay.close()
            self.overlay = None
            self.overlay_db = None

    def close(self):
        self._close_overlay()
        self._overlay_watch = None
        self._overlay_said = None
        if self.env is not None:
            self.env.close()
            self.env = None
            self.db = None

    def key(self, identifier, record_class=None) -> bytes:
        """The store's key for a record, or ValueError if it cannot have one."""
        fmt = self.settings.lmdb_key_format
        if fmt == "uuid":
            return UUID(identifier).bytes
        if fmt == "text":
            return identifier.encode("utf-8")
        if not QID.match(identifier):
            raise ValueError(f"Not a Wikidata Q-id: {identifier}")
        n = int(identifier[1:])
        if n > UINT32_MAX:
            raise ValueError(f"Q-id out of range: {identifier}")
        code = self.type_codes.get(CLASS_TO_TYPE.get(record_class))
        if code is None:
            raise ValueError(f"No key character for record class {record_class}")
        return n.to_bytes(4, "big") + code

    def get_bytes(self, identifier, record_class=None):
        """The stored value decompressed and not parsed: the JSON text, or None if absent.
        The overlay first: its tombstone is None even where the store has the record."""
        if self.env is None:
            return None
        try:
            key = self.key(identifier, record_class)
        except ValueError:
            return None
        if self._overlay_watch is not None and self._overlay_watch.changed():
            self.open_overlay()
        if self.overlay is not None:
            try:
                found = self._from_overlay(key)
            except lmdb.MapResizedError:
                # apply_update grew the overlay past what this process mapped
                self.overlay.set_mapsize(0)
                found = self._from_overlay(key)
            if found is not _MISS:
                return found
        with self.env.begin(buffers=True) as txn:
            value = txn.get(key=key, db=self.db)
            if not value:
                return None
            return zlib.decompress(value)

    def _from_overlay(self, key):
        with self.overlay.begin(buffers=True) as txn:
            value = txn.get(key=key, db=self.overlay_db)
            if value is None:
                return _MISS
            if value == TOMBSTONE:
                return None
            return zlib.decompress(value)

    def get(self, identifier, record_class=None):
        """Return the decoded record, or None if absent."""
        raw = self.get_bytes(identifier, record_class)
        if raw is None:
            return None
        js = json.loads(raw.decode())
        if self.settings.lmdb_json_path:
            js = js[self.settings.lmdb_json_path]
        return js
