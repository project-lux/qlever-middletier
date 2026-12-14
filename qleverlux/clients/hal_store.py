"""Which HAL links each record has, as a bitmap in LMDB.

The disk cache keeps a record's whole ``_links`` block as a JSON file: 1.7 KB of
text taking 4.6 KB on disk, so some 200 GB and 44 million files in one directory
for full LUX, written in place (another worker can read half a file). But every
href follows from the relation's name, the record's URI and the catalogue; what
was learned from QLever is only *which* relations have results. That is a bit a
relation: 14 bytes a record, about 2 GB for all of them.

    meta       b"generation" -> what the bitmaps were computed from
               b"preloaded"  -> JSON, written when qleverlux.preload finishes
    relations  relation name -> u16 big-endian bit number
    links      record key (16 UUID bytes, else UTF-8) -> bitmap, bit n = relation n

A bitmap is only stored for a record whose every probe answered, so a missing
key is "not known" and a present one is a yes or no for every relation. The
generation (the service gives it: the loaded index, the compiled HAL queries,
the vector store) says what the bits mean; on a different one the store is
emptied and the relations renumbered, in one transaction.

Any number of worker processes share it. LMDB lets one writer in at a time, so a
new bitmap is held in memory, where this process still reads it, and committed
with the others every second or every 256, on a thread: the event loop never
waits for the writer lock. A crash loses what was not committed, which is then
computed again. ``metasync=False`` for the same reason: the last commit may be
lost with the machine, the store stays whole. It has to be on a local disk
(LMDB's locks do not work over NFS); hosts that must share links use the
PostgreSQL HAL table.
"""

from __future__ import annotations

import asyncio
import json
from uuid import UUID

import lmdb

#: The most the store may grow to; LMDB only uses what it holds.
MAP_SIZE = 16 << 30
#: A commit is started once this many bitmaps wait, or this long after the first.
BATCH = 256
INTERVAL = 1.0


def record_key(key: str) -> bytes:
    """A UUID as its 16 bytes, anything else (``<id>-<class>``, a Q-id) as text."""
    try:
        return UUID(key).bytes
    except ValueError:
        return key.encode("utf-8")


class HalStore:
    def __init__(self, settings):
        self.path = settings.hal_store
        self.env = None
        self.generation = None
        #: relation name -> bit number, once ``prepare`` has run
        self.bits = {}
        self.width = 0
        self.pending = {}
        self.flushing = {}
        self._lock = asyncio.Lock()
        self._timer = None
        self._tasks = set()

    @property
    def enabled(self) -> bool:
        return bool(self.path)

    @property
    def ready(self) -> bool:
        return self.generation is not None

    def open(self):
        if not self.enabled or self.env is not None:
            return
        self.env = lmdb.open(self.path, max_dbs=3, map_size=MAP_SIZE, metasync=False, subdir=True)
        self._meta = self.env.open_db(b"meta")
        self._relations = self.env.open_db(b"relations")
        self._links = self.env.open_db(b"links")
        print(f"HAL store: {self.path}")

    async def prepare(self, generation: str, relations):
        """Make the store one for this generation, emptying it if it was for another."""
        kept = await asyncio.to_thread(self._prepare, generation.encode("utf-8"), list(relations))
        self.width = (max(self.bits.values(), default=-1) + 8) // 8
        self.generation = generation.encode("utf-8")
        print({"new": "HAL store: new", "emptied": "HAL store: emptied, it was computed from another index, "
               "vector store or HAL configuration"}.get(kept, f"HAL store: {kept} records' links kept"))

    def _prepare(self, generation, relations):
        with self.env.begin(write=True) as txn:
            stored = txn.get(b"generation", db=self._meta)
            kept = "new" if stored is None else "emptied"
            if stored != generation:
                txn.drop(self._links, delete=False)
                txn.drop(self._relations, delete=False)
                txn.delete(b"preloaded", db=self._meta)  # a preload of what is gone says nothing now
                for bit, name in enumerate(relations):
                    txn.put(name.encode("utf-8"), bit.to_bytes(2, "big"), db=self._relations)
                txn.put(b"generation", generation, db=self._meta)
            else:
                kept = txn.stat(self._links)["entries"]
            self.bits = {bytes(name).decode("utf-8"): int.from_bytes(bit, "big")
                         for name, bit in txn.cursor(db=self._relations)}
        return kept

    # -- reading and writing ------------------------------------------------------------

    def get(self, key: str):
        """The relations the record has links for, or None if they are not known."""
        k = record_key(key)
        bitmap = self.pending.get(k) or self.flushing.get(k)
        if bitmap is None:
            with self.env.begin(db=self._links) as txn:
                bitmap = txn.get(k)
            if bitmap is None:
                return None
        return frozenset(name for name, bit in self.bits.items()
                         if bit // 8 < len(bitmap) and bitmap[bit // 8] & (1 << (bit % 8)))

    def put(self, key: str, relations):
        """Remember a record's links; written with the next batch. Call from the event loop."""
        bitmap = bytearray(self.width)
        for name in relations:
            bit = self.bits[name]
            bitmap[bit // 8] |= 1 << (bit % 8)
        self.pending[record_key(key)] = bytes(bitmap)
        loop = asyncio.get_running_loop()
        if len(self.pending) >= BATCH:
            self._start_flush(loop)
        elif self._timer is None:
            self._timer = loop.call_later(INTERVAL, self._start_flush, loop)

    def _start_flush(self, loop):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        task = loop.create_task(self.flush())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def flush(self):
        """Commit what is waiting. A batch that cannot be written is dropped, to be computed again."""
        async with self._lock:
            if not self.pending or self.env is None:
                return
            self.flushing, self.pending = self.pending, {}
            try:
                await asyncio.to_thread(self._commit, self.flushing)
            except Exception as e:
                print(f"HAL store: {len(self.flushing)} records' links not written ({e!r}); they will be computed again")
            finally:
                self.flushing = {}

    def _commit(self, batch):
        with self.env.begin(write=True, db=self._links) as txn:
            # another process emptied the store for a different generation: these bits are not its
            if txn.get(b"generation", db=self._meta) != self.generation:
                raise RuntimeError("the store now belongs to another generation")
            for k in sorted(batch):
                txn.put(k, batch[k])

    def stored(self):
        """(generation, records) as the store holds them, before ``prepare`` has looked; the
        generation as the text ``prepare`` was given, or None for a new store."""
        with self.env.begin() as txn:
            generation = txn.get(b"generation", db=self._meta)
            return (None if generation is None else bytes(generation).decode("utf-8")), txn.stat(self._links)["entries"]

    def mark_preloaded(self, info: dict):
        """Record that ``python -m qleverlux.preload`` finished for this generation."""
        record = dict(info, generation=self.generation.decode("utf-8"))
        with self.env.begin(write=True) as txn:
            txn.put(b"preloaded", json.dumps(record).encode("utf-8"), db=self._meta)

    def preloaded(self):
        """What the last preload of this generation recorded, or None if none has finished since
        the store was last emptied (by a data load, or a change to the HAL configuration)."""
        with self.env.begin() as txn:
            raw = txn.get(b"preloaded", db=self._meta)
        if raw is None:
            return None
        record = json.loads(bytes(raw))
        return record if record.get("generation") == self.generation.decode("utf-8") else None

    def count(self) -> int:
        with self.env.begin() as txn:
            return txn.stat(self._links)["entries"]

    async def aclose(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self.env is None:
            return
        await self.flush()
        self.env.close()
        self.env = None
