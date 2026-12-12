"""Which records have a vector: one table of the vector store, read directly.

A "more like this" HAL link exists exactly when the record has a vector. Asking
through QLever meant a ``SERVICE`` call to the sidecar for the record's hundred
nearest neighbours, counted and thrown away: 45-125 ms, over half the time of
building a record's links. And a record with no vector made the sidecar answer
400, which read as a failed probe, so that record's links were never cached.

The store (``qleverlux/vectors/lmdb_vector_store.py``, which the middle tier
must not import: it needs numpy and USearch) keeps ``{scope}.iri_to_id``, IRI ->
row, for each scope. That table is all this reads, with ``lmdb`` alone.
``QLMT_VECTOR_STORE`` is the store's path as *this* process sees it, so it only
works where the middle tier can read the file; left empty, or unreadable, the
links are decided through QLever as before.
"""

from __future__ import annotations

import hashlib

import lmdb

#: As the store's own MAX_DBS: five tables a scope.
MAX_DBS = 64


class VectorIndex:
    """Read-only membership test on the vector store's IRI tables."""

    def __init__(self, settings):
        self.path = settings.vector_store
        self.env = None
        self.tables = {}
        #: Changes when the store is rebuilt, for anything cached from it.
        self.identity = ""

    @property
    def enabled(self) -> bool:
        return bool(self.path)

    def connect(self):
        if not self.enabled or self.env is not None:
            return
        try:
            # lock=False: the store is built offline and only read while serving, and may sit
            # on a mount this process cannot write a lock file to
            env = lmdb.open(self.path, readonly=True, lock=False, max_dbs=MAX_DBS, subdir=True)
            with env.begin() as txn:
                names = [bytes(key).decode() for key, _ in txn.cursor()]
            digest = hashlib.sha256()
            for scope in sorted(name[: -len(".meta")] for name in names if name.endswith(".meta")):
                # a table is opened before the transaction that reads it, never inside one
                self.tables[scope] = env.open_db(f"{scope}.iri_to_id".encode(), create=False)
                meta_table = env.open_db(f"{scope}.meta".encode(), create=False)
                with env.begin() as txn:
                    meta = txn.get(b"meta", db=meta_table)
                digest.update(scope.encode() + b"\0" + bytes(meta or b"") + b"\0")
        except (lmdb.Error, OSError) as e:
            print(f"Vector store {self.path} could not be read ({e}); "
                  "\"more like this\" links are decided through QLever")
            self.tables = {}
            return
        self.env = env
        self.identity = digest.hexdigest()
        print(f"Vector store: {self.path} ({', '.join(self.tables) or 'no scopes'})")

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.tables = {}

    def has(self, scope: str, iri: str):
        """Whether the record has a vector in that scope; None when that cannot be said here
        (no store, or no such scope in it)."""
        table = self.tables.get(scope)
        if self.env is None or table is None:
            return None
        with self.env.begin(db=table) as txn:
            return txn.get(iri.encode("utf-8")) is not None
