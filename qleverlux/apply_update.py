"""Apply the data pipeline's incremental updates to this deployment: records into the overlay
beside the LMDB record store, SPARQL Update to QLever.

    python -m qleverlux.apply_update --updates s3://bucket/prefix/ [--profile NAME]
    python -m qleverlux.apply_update --from DIR
    ... [--list] [--dry-run] [--label L] [--baseline L] [--no-qlever | --no-lmdb] [--workdir DIR]

The pipeline's ``lux update`` writes one set of files an update, named for its label (the
run's time, ``YYYY-MM-DD-HHMMSS``, so labels sort in time order), and uploads them to one S3
prefix with the manifest last, so an update whose manifest is there is complete:

``update_<label>_records.jsonl.gz``
    the records the update built, one JSON record a line: each line goes into the overlay's
    ``data`` db as it is, zlib-compressed, keyed by the 16 bytes of the UUID that ends its
    ``id``.
``update_<label>_deletes.txt``
    the URIs of the records it deleted, one a line: each key gets a tombstone in the overlay.
``update_<label>.ru.gz``
    SPARQL Update for QLever, gzipped (a plain ``.ru``, as the pipeline wrote it before
    2026-12-22, is read too): operations, each with its own PREFIX lines, separated by
    `` ;\\n``. Sent in order, several to a request up to `MAX_REQUEST_BYTES`.
``update_<label>.json``
    the manifest: ``files`` {what: name} and ``sizes`` {what: bytes} for ``records``,
    ``deletes``, ``discovery`` (the ``.ru.gz``), and ``refs`` / ``marklogic``, which are the
    pipeline's own and the MarkLogic load's and are not read here.

The record store the full load made is never written: it is read only, as the server reads it.
Updates go into its overlay, ``<lmdb path>.updates.lmdb`` (``clients/overlay.py``), which the
server reads first: a record put there wins over the store's, a tombstone hides it, a miss
falls through to the store. The overlay's description is the state: its ``baseline``, the
updates ``applied`` (both sides done) and ``partial`` ({label: side}, applied to one side with
``--no-qlever`` or ``--no-lmdb``), and its counts, written in the same transactions as the
records, so state and records never disagree. A run applies every update newer than the
newest applied (or the baseline) that is not done for the sides it applies.

Each update is applied in three steps, in this order: its records into the overlay, the
``.ru`` to QLever, its tombstones into the overlay; then its label is recorded. So a search
never finds a record whose JSON is not there yet, and a deleted record leaves search before
its JSON goes. Every step can be run again: a run that stops part way through an update
starts that update again from its first step. Updates are applied oldest first and a run stops
at the first that fails, since an older update applied after a newer one could put back a
record the newer one deleted.

The baseline comes from the store itself: the pipeline's ``lux export --format lmdb`` writes
``baseline`` (the full build's label) into the description in its ``meta`` db, and a new
overlay takes it. When the store's baseline is newer than the overlay's, a new full load
replaced the store the overlay was made over: the overlay is stale, so the run removes it,
says which updates it held, and starts a new one, applying every update after the new
baseline. ``--baseline LABEL`` by hand (a store without one in its meta) does the same, and is
refused when older than the store's own. Deleting the overlay and running again replays every
update since the baseline: the way to undo a bad patch.

One run at a time: ``<overlay>.lock``, an ``flock`` held for the whole run (``--list`` and
``--dry-run`` take none). The store's ``index`` db (records by class, read by dataset
extraction, never by the middle tier) is left as the full build made it until the next one.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
import zlib

import lmdb
import requests

from qleverlux.clients.overlay import (
    LABEL,
    TOMBSTONE,
    is_stale,
    label_or_none,
    overlay_path,
    read_description,
)

MANIFEST_NAME = re.compile(rf"update_({LABEL})\.json")
#: Any file of an update, to see updates whose manifest has not arrived.
UPDATE_FILE = re.compile(rf"update_({LABEL})[._]")
#: What a manifest may name: a plain file name, nothing that leaves the directory.
SAFE_NAME = re.compile(r"update_[A-Za-z0-9._-]+")
#: The manifest's ``files`` keys this script reads.
PARTS = ("records", "deletes", "discovery")
SIDES = ("lmdb", "qlever")

SEPARATOR = " ;\n"
MAX_REQUEST_BYTES = 8 * 1024 ** 2
BATCH = 10_000
#: The overlay's map: virtual address space, not disk (the file grows as it is written).
MAP_SIZE = 64 * 1024 ** 3
OVERLAY_DBS = 2
FORMAT = 1
ROLE = "overlay"
#: When the store's ``meta`` does not say the level its records were compressed at.
DEFAULT_ZLIB_LEVEL = 9
TOKEN_ENV = "QLEVER_ACCESS_TOKEN"
TIMEOUT = 600
#: Where a baseline was learnt, as the overlay's description and ``--list`` say it.
FROM_STORE = "store meta"
FROM_FLAG = "--baseline"


class UpdateError(Exception):
    """An update could not be fetched or applied; the message says which and why."""


# -- where the updates are ---------------------------------------------------------------


class LocalUpdates:
    """Updates in a directory (``--from``): read in place, nothing downloaded."""

    def __init__(self, directory):
        self.directory = directory
        if not os.path.isdir(directory):
            raise UpdateError(f"{directory} is not a directory")

    def describe(self):
        return self.directory

    def names(self):
        return sorted(os.listdir(self.directory))

    def read_manifest(self, name):
        with open(os.path.join(self.directory, name), "rb") as fh:
            return fh.read()

    def fetch(self, name, workdir):
        path = os.path.join(self.directory, name)
        if not os.path.isfile(path):
            raise UpdateError(f"{name} is not in {self.directory}")
        return path


class S3Updates:
    """Updates at an S3 prefix (``--updates s3://bucket/prefix/``), downloaded to the work
    directory. boto3 is needed only here; credentials come from its usual chain, or the
    ``--profile`` named."""

    def __init__(self, url, profile=None):
        m = re.fullmatch(r"s3://([^/]+)/?(.*)", url)
        if not m:
            raise UpdateError(f"not an S3 URL: {url} (s3://bucket/prefix/)")
        self.bucket, prefix = m.groups()
        self.prefix = prefix if not prefix or prefix.endswith("/") else prefix + "/"
        try:
            import boto3
        except ImportError as e:
            raise UpdateError("--updates s3://... needs boto3: pip install boto3") from e
        session = boto3.Session(profile_name=profile) if profile else boto3.Session()
        self.s3 = session.client("s3")

    def describe(self):
        return f"s3://{self.bucket}/{self.prefix}"

    def names(self):
        out = []
        pages = self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix + "update_", Delimiter="/")
        for page in pages:
            for obj in page.get("Contents") or []:
                out.append(obj["Key"][len(self.prefix):])
        return sorted(out)

    def read_manifest(self, name):
        return self.s3.get_object(Bucket=self.bucket, Key=self.prefix + name)["Body"].read()

    def fetch(self, name, workdir):
        path = os.path.join(workdir, name)
        self.s3.download_file(self.bucket, self.prefix + name, path)
        return path


def open_source(args):
    if args.source_dir:
        return LocalUpdates(args.source_dir)
    return S3Updates(args.updates, args.profile)


def list_updates(source):
    """``({label: manifest name}, {label: names}`` of updates with files but no manifest)."""
    manifests, files = {}, {}
    for name in source.names():
        m = MANIFEST_NAME.fullmatch(name)
        if m:
            manifests[m.group(1)] = name
            continue
        m = UPDATE_FILE.match(name)
        if m:
            files.setdefault(m.group(1), []).append(name)
    incomplete = {label: names for label, names in files.items() if label not in manifests}
    return manifests, incomplete


def read_manifest(source, name):
    try:
        manifest = json.loads(source.read_manifest(name))
    except (ValueError, OSError) as e:
        raise UpdateError(f"{name} cannot be read: {e}") from e
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise UpdateError(f"{name} is not an update's manifest (no files)")
    return manifest


def fetch_parts(source, manifest, label, workdir, parts):
    """{what: local path} of the `parts` the manifest names, each checked against its size."""
    files, sizes = manifest["files"], manifest.get("sizes") or {}
    out = {}
    for what in parts:
        named = files.get(what)
        if not named:
            continue
        name = os.path.basename(str(named))
        if not SAFE_NAME.fullmatch(name) or label not in name:
            raise UpdateError(f"update {label}: its manifest names {what} as {named!r}, "
                              f"not a file of this update")
        try:
            path = source.fetch(name, workdir)
        except UpdateError:
            raise
        except Exception as e:  # boto3's errors, OSError
            raise UpdateError(f"update {label}: {name} could not be fetched: {e}") from e
        want = sizes.get(what)
        got = os.path.getsize(path)
        if want is not None and got != want:
            raise UpdateError(f"update {label}: {name} is {got:,} bytes, its manifest says "
                              f"{want:,}: incomplete, or changed since")
        out[what] = path
    return out


# -- the main store and its overlay ---------------------------------------------------------


def key_of(uri):
    """The store's key for a record URI: the 16 bytes of the UUID its last segment is."""
    try:
        return uuid.UUID(str(uri).rstrip("/").rsplit("/", 1)[-1]).bytes
    except ValueError as e:
        raise UpdateError(f"{uri!r} does not end in a UUID") from e


def read_records(path):
    """``(key, line bytes)`` of each record in the gzipped JSONL file."""
    with gzip.open(path, "rb") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip(b"\r\n")
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as e:
                raise UpdateError(f"{os.path.basename(path)} line {n} is not JSON: {e}") from e
            if not isinstance(record, dict) or "id" not in record:
                raise UpdateError(f"{os.path.basename(path)} line {n} has no id")
            yield key_of(record["id"]), line


def read_deletes(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            uri = line.strip()
            if uri:
                yield key_of(uri)


def batches(items, size=BATCH):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def visible(old, key, main):
    """Whether a reader found the record at `key`: its overlay value `old` (None: the overlay
    has none), else the main store's read transaction `main` (None: no store)."""
    if old is None:
        return main is not None and main.get(key) is not None
    return old != TOMBSTONE


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class MainStore:
    """The record store the full load made: read only (``lock=False``, as the server reads it),
    never written. Its description gives the baseline and the compression level, and its keys
    the counts."""

    def __init__(self, path):
        self.path = path
        self.env = self.data = None
        self.about = {}
        if not os.path.isfile(os.path.join(path, "data.mdb")):
            return
        try:
            self.env = lmdb.open(path, max_dbs=3, readonly=True, lock=False)
            self.data = self.env.open_db(b"data", create=False)
        except lmdb.Error as e:
            self.close()
            raise UpdateError(f"{path} cannot be read as an LMDB record store: {e}") from e
        self.about = read_description(self.env)
        keys = self.about.get("keys")
        if keys not in (None, "uuid"):
            self.close()
            raise UpdateError(f"{path} is keyed by {keys}, not uuid: not a store of the merged records")

    def baseline(self):
        """``(label, problem)``: the full build the store was made from, as its meta says, or
        None and why not."""
        if self.env is None:
            return None, f"{self.path}: no record store there"
        label = self.about.get("baseline")
        if label is None:
            return None, f"{self.path}: its meta has no baseline (made before the pipeline wrote one)"
        if label_or_none(label) is None:
            return None, f"{self.path}: its meta's baseline {label!r} is not an update label; ignored"
        return label, None

    @property
    def zlib_level(self):
        return int(self.about.get("zlib_level", DEFAULT_ZLIB_LEVEL))

    @contextlib.contextmanager
    def reading(self):
        """A read transaction on ``data``, or None when there is no store."""
        if self.env is None:
            yield None
            return
        with self.env.begin(db=self.data, buffers=True) as txn:
            yield txn

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class Meta:
    """The overlay's description (``clients/overlay.py``), which is this deployment's state:
    the baseline, the updates ``applied`` (both sides done), ``partial`` ({label: sides}, an
    update applied to one side with ``--no-qlever`` or ``--no-lmdb``), and its counts."""

    def __init__(self, about=None):
        about = about or {}
        self.baseline = label_or_none(about.get("baseline"))
        self.baseline_from = about.get("baseline_from")
        self.applied = sorted(about.get("applied") or [])
        self.partial = {k: sorted(v) for k, v in (about.get("partial") or {}).items()}
        self.records = int(about.get("records", 0))
        self.tombstones = int(about.get("tombstones", 0))
        self.zlib_level = int(about.get("zlib_level", DEFAULT_ZLIB_LEVEL))
        self.updated = about.get("updated")

    @classmethod
    def fresh(cls, baseline, origin, level):
        return cls({"baseline": baseline, "baseline_from": origin if baseline else None,
                    "zlib_level": level})

    def as_json(self):
        about = {"format": FORMAT, "role": ROLE, "keys": "uuid", "baseline": self.baseline,
                 "baseline_from": self.baseline_from, "applied": self.applied}
        if self.partial:
            about["partial"] = self.partial
        about.update(updated=self.updated, records=self.records, tombstones=self.tombstones,
                     zlib_level=self.zlib_level)
        return about

    @property
    def last(self):
        """The newest update applied, or the baseline: nothing at or before it is pending."""
        known = [label for label in (*self.applied, self.baseline) if label]
        return max(known) if known else None

    def last_for(self, sides):
        """The newest update applied to every one of `sides` (one side's updates count
        when only that side is asked for), or the baseline."""
        known = [label for label in self.labels() if set(sides) <= self.done_sides(label)]
        known.append(self.baseline)
        known = [label for label in known if label]
        return max(known) if known else None

    def labels(self):
        """Every update the overlay holds, whole or one side."""
        return sorted(set(self.applied) | set(self.partial))

    def done_sides(self, label):
        if label in self.applied:
            return set(SIDES)
        return set(self.partial.get(label, ()))

    def status(self, label, sides):
        """``applied``, ``skipped`` (at or before ``last``, never applied: in the full load
        the store was made from) or ``pending`` for the `sides` asked for."""
        if set(sides) <= self.done_sides(label):
            return "applied"
        last = self.last
        if last is not None and label <= last and label not in self.partial:
            return "skipped"
        return "pending"

    def record(self, label, sides):
        done = self.done_sides(label) | set(sides)
        if done >= set(SIDES):
            self.partial.pop(label, None)
            if label not in self.applied:
                self.applied = sorted([*self.applied, label])
        else:
            self.partial[label] = sorted(done)

    def describe(self):
        base = (f"baseline {self.baseline} from {self.baseline_from or 'unknown'}"
                if self.baseline else "no baseline")
        return (f"{base}; last {self.last or 'none'}; {self.records:,} record(s), "
                f"{self.tombstones:,} tombstone(s)")

    def count(self, old, tombstone):
        """Keep the counts as a value replaces `old` (None: nothing there)."""
        if old is not None:
            if old == TOMBSTONE:
                self.tombstones -= 1
            else:
                self.records -= 1
        if tombstone:
            self.tombstones += 1
        else:
            self.records += 1


class Overlay:
    """The overlay opened to write (``lock=True``, a `MAP_SIZE` map: virtual, the file is
    sparse), or read only (``--list``, ``--dry-run``). Every write transaction ends by writing
    the description, so the records and the state are never out of step."""

    def __init__(self, path, write, meta=None):
        """`meta`: make it, its dbs and description in one transaction, so a reader never finds
        one without the other."""
        self.path = path
        self.data = self.meta_db = None
        try:
            if write:
                self.env = lmdb.open(path, max_dbs=OVERLAY_DBS, map_size=MAP_SIZE, lock=True,
                                     subdir=True)
            else:
                self.env = lmdb.open(path, max_dbs=OVERLAY_DBS, readonly=True, lock=True,
                                     subdir=True)
        except lmdb.Error as e:
            raise UpdateError(f"the overlay {path} cannot be opened"
                              f"{' to write' if write else ''}: {e}") from e
        try:
            if write:
                with self.env.begin(write=True) as txn:
                    self.data = self.env.open_db(b"data", txn=txn)
                    self.meta_db = self.env.open_db(b"meta", txn=txn)
                    if meta is not None:
                        self._describe(txn, meta)
            else:
                with contextlib.suppress(lmdb.Error):     # not there yet: an empty overlay
                    self.data = self.env.open_db(b"data", create=False)
            about = read_description(self.env)
            if about and about.get("role") != ROLE:
                raise UpdateError(f"{path} is not an overlay: its meta says role "
                                  f"{about.get('role')!r}")
            if not about and self.data is not None and self.held():
                raise UpdateError(f"{path} holds records but no description: not an overlay "
                                  f"apply_update made; move it away")
        except BaseException:
            self.env.close()
            raise
        #: None: no description yet (made, then stopped before its first commit)
        self.meta = Meta(about) if about else None

    def held(self):
        with self.env.begin(db=self.data) as txn:
            return txn.stat(self.data)["entries"]

    @classmethod
    def create(cls, path, meta):
        os.makedirs(path, exist_ok=True)
        return cls(path, write=True, meta=meta)

    def _describe(self, txn, meta):
        meta.updated = now()
        txn.put(b"store", json.dumps(meta.as_json()).encode(), db=self.meta_db)

    @contextlib.contextmanager
    def transaction(self):
        """A write transaction that writes the description last; the counts kept in memory
        are put back as they were if it fails."""
        before = self.meta.as_json()
        try:
            with self.env.begin(write=True) as txn:
                yield txn
                self._describe(txn, self.meta)
        except BaseException:
            self.meta = Meta(before)
            raise

    @contextlib.contextmanager
    def reading(self):
        """A read transaction on ``data``, or None when it has none yet."""
        if self.data is None:
            yield None
            return
        with self.env.begin(db=self.data, buffers=True) as txn:
            yield txn

    def upsert(self, path, main):
        """``{"put", "new"}``: records written, and how many a reader did not find before."""
        put = new = 0
        try:
            for batch in batches(read_records(path)):
                with main.reading() as seen, self.transaction() as txn:
                    # by key, which LMDB writes fastest; a stable sort, so of two lines for
                    # one record the later still wins
                    for key, line in sorted(batch, key=lambda kl: kl[0]):
                        old = txn.replace(key, zlib.compress(line, self.meta.zlib_level), db=self.data)
                        if not visible(old, key, seen):
                            new += 1
                        self.meta.count(old, tombstone=False)
                        put += 1
        except lmdb.MapFullError as e:
            raise UpdateError(f"the overlay is full: {e}") from e
        return {"put": put, "new": new}

    def bury(self, path, main):
        """``{"written", "hid", "absent"}``: tombstones written, how many hide a record a
        reader found before, and how many keys were already absent."""
        written = hid = 0
        try:
            for batch in batches(read_deletes(path)):
                with main.reading() as seen, self.transaction() as txn:
                    for key in sorted(batch):
                        old = txn.replace(key, TOMBSTONE, db=self.data)
                        if visible(old, key, seen):
                            hid += 1
                        self.meta.count(old, tombstone=True)
                        written += 1
        except lmdb.MapFullError as e:
            raise UpdateError(f"the overlay is full: {e}") from e
        return {"written": written, "hid": hid, "absent": written - hid}

    def record(self, label, sides):
        with self.transaction():
            self.meta.record(label, sides)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


@contextlib.contextmanager
def locked(path):
    """One run at a time against an overlay: ``<overlay>.lock``, beside it, since the overlay
    itself is removed when stale."""
    with open(f"{path}.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise UpdateError(f"another run holds {path}.lock") from e
        yield


class Deployment:
    """The main store and its overlay as this run finds them: a stale overlay dropped, a
    ``--baseline`` taken, and the overlay made when the first update is applied to it."""

    def __init__(self, args, write):
        self.path = args.overlay
        self.write = write
        self.main = MainStore(args.lmdb_path)
        self.overlay = None
        self._meta = None
        try:
            self._prepare(args)
        except BaseException:
            self.close()
            raise

    @property
    def meta(self):
        return self.overlay.meta if self.overlay is not None and self.overlay.meta else self._meta

    def _prepare(self, args):
        base, problem = self.main.baseline()
        if os.path.isfile(os.path.join(self.path, "data.mdb")):
            self.overlay = Overlay(self.path, write=self.write)
            if self.overlay.meta is None:     # its first transaction never committed: as if not there
                self.overlay.close()
                self.overlay = None
                if self.write:
                    shutil.rmtree(self.path)
        meta = self.meta
        if base is None and not args.baseline and not (meta and meta.baseline):
            print(f"WARNING: {problem}: the overlay has no baseline, so every update is applied "
                  f"(--baseline LABEL gives one)", file=sys.stderr)
        elif problem and self.main.about.get("baseline") is not None:
            print(problem, file=sys.stderr)
        if meta is not None and is_stale(base, meta.baseline):
            self.drop(f"stale: made over baseline {meta.baseline or 'none'}, and the store's is "
                      f"{base} (a newer full load)", base)
        if args.baseline:
            if base and args.baseline < base:
                raise UpdateError(f"--baseline {args.baseline} is older than the store's own, "
                                  f"{base} (its meta): the store holds every update up to {base}")
            if self.meta is not None and self.meta.baseline == args.baseline:
                print(f"{self.path}: {args.baseline} is already the baseline "
                      f"(from {self.meta.baseline_from})")
                return
            if self.meta is not None:
                self.drop(f"--baseline {args.baseline}: a full load", args.baseline)
            self._meta = Meta.fresh(args.baseline, FROM_FLAG, self.main.zlib_level)
            self.writable()
            return
        if self.meta is None:
            # made, in memory only, when an update is first applied to it
            self._meta = Meta.fresh(base, FROM_STORE, self.main.zlib_level)

    def drop(self, why, baseline):
        """Remove the overlay (only when writing), saying which updates it held: those after
        the new `baseline` are applied again from the updates' source."""
        labels = self.meta.labels()
        self.overlay.close()
        self.overlay = None
        if self.write:
            shutil.rmtree(self.path)
        print(f"{self.path}: {why}: {'dropped' if self.write else 'would be dropped'}")
        if labels:
            again = [label for label in labels if baseline is None or label > baseline]
            print(f"  it held {len(labels)} update(s): {', '.join(labels)}")
            if again:
                print(f"  {len(again)} of them after {baseline or 'no baseline'} "
                      f"{'are' if self.write else 'would be'} applied again: {', '.join(again)}")
        self._meta = None

    def writable(self):
        """The overlay to write, made (from the description so far) if it is not there."""
        if self.overlay is None:
            self.overlay = Overlay.create(self.path, self._meta)
            meta = self.overlay.meta
            if meta.baseline:
                print(f"{self.path}: new overlay, baseline {meta.baseline} from "
                      f"{meta.baseline_from}: every update up to it is taken as in the store and "
                      f"QLever")
            else:
                print(f"{self.path}: new overlay with no baseline")
        return self.overlay

    def preview(self, records, deletes):
        """What putting `records` and burying `deletes` would do, read only (``--dry-run``)."""
        reading = self.overlay.reading() if self.overlay is not None else contextlib.nullcontext()
        with self.main.reading() as seen, reading as mine:
            def found(key):
                return visible(mine.get(key) if mine is not None else None, key, seen)
            replacing = sum(1 for key in records if found(key))
            hiding = sum(1 for key in deletes if found(key))
        return {"replacing": replacing, "new": len(records) - replacing,
                "hiding": hiding, "absent": len(deletes) - hiding}

    def close(self):
        if self.overlay is not None:
            self.overlay.close()
            self.overlay = None
        self.main.close()


# -- QLever ---------------------------------------------------------------------------------


def read_operations(path):
    """The ``.ru`` file's operations in order, gunzipped when the name ends ``.gz``. Literals
    hold no raw newline, so `SEPARATOR` is only ever between operations."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        text = fh.read()
    return [op.strip() for op in text.split(SEPARATOR) if op.strip()]


def requests_of(operations, max_bytes=MAX_REQUEST_BYTES):
    """The operations joined by `SEPARATOR` into requests of at most `max_bytes` (one larger
    alone is a request of its own), in order."""
    out, current, size = [], [], 0
    for op in operations:
        n = len(op.encode("utf-8"))
        if current and size + len(SEPARATOR) + n > max_bytes:
            out.append(SEPARATOR.join(current))
            current, size = [], 0
        size += n + (len(SEPARATOR) if current else 0)
        current.append(op)
    if current:
        out.append(SEPARATOR.join(current))
    return out


def send_update(endpoint, token, body, timeout=TIMEOUT):
    """POST one SPARQL Update request; raises `UpdateError` unless QLever answers 200."""
    try:
        # the token as QLever's own clients and the pipeline's reference-graph
        # client send it: the access-token URL parameter
        r = requests.post(endpoint, data=body.encode("utf-8"), timeout=timeout,
                          params={"access-token": token} if token else None,
                          headers={"Content-Type": "application/sparql-update",
                                   "Accept": "application/json"})
    except requests.RequestException as e:
        raise UpdateError(f"QLever at {endpoint} is not answering ({type(e).__name__}: {e})") from e
    if r.status_code != 200:
        raise UpdateError(f"QLever at {endpoint} refused an update (HTTP {r.status_code}): "
                          f"{r.text[:300]}")
    return r


def apply_discovery(path, endpoint, token, max_bytes=MAX_REQUEST_BYTES, timeout=TIMEOUT):
    """Send the ``.ru`` file's operations in order, stopping at the first failure."""
    operations = read_operations(path)
    bodies = requests_of(operations, max_bytes)
    for n, body in enumerate(bodies, 1):
        try:
            send_update(endpoint, token, body, timeout)
        except UpdateError as e:
            raise UpdateError(f"request {n} of {len(bodies)}: {e}") from e
    return {"operations": len(operations), "requests": len(bodies)}


# -- one update -----------------------------------------------------------------------------


def apply_one(source, label, manifest_name, args, workdir, deployment):
    """Apply one update to the sides asked for; returns what was done, as text."""
    manifest = read_manifest(source, manifest_name)
    parts = [p for p in PARTS if (p != "discovery" or args.qlever) and (p == "discovery" or args.lmdb)]
    paths = fetch_parts(source, manifest, label, workdir, parts)
    said = []
    if args.dry_run:
        if args.lmdb:
            records = [k for k, _line in read_records(paths["records"])] if "records" in paths else []
            deletes = list(read_deletes(paths["deletes"])) if "deletes" in paths else []
            n = deployment.preview(records, deletes)
            said.append(f"{len(records):,} records to put ({n['replacing']:,} replacing a record, "
                        f"{n['new']:,} new), {len(deletes):,} tombstones to write "
                        f"({n['hiding']:,} hiding a record, {n['absent']:,} already absent)")
        if "discovery" in paths:
            ops = read_operations(paths["discovery"])
            said.append(f"{len(ops):,} update operations in {len(requests_of(ops, args.max_bytes)):,} requests")
        return "; ".join(said) or "nothing in it"

    if args.lmdb and "records" in paths:
        got = deployment.writable().upsert(paths["records"], deployment.main)
        said.append(f"{got['put']:,} records put ({got['new']:,} new)")
    if "discovery" in paths:
        got = apply_discovery(paths["discovery"], args.endpoint, args.token, args.max_bytes,
                              args.timeout)
        said.append(f"{got['operations']:,} update operations in {got['requests']:,} requests")
    if args.lmdb and "deletes" in paths:
        got = deployment.writable().bury(paths["deletes"], deployment.main)
        said.append(f"{got['written']:,} tombstones written ({got['hid']:,} hiding a record, "
                    f"{got['absent']:,} already absent)")
    return "; ".join(said) or "nothing in it"


# -- the command ----------------------------------------------------------------------------


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m qleverlux.apply_update", allow_abbrev=False,
        description="Apply the pipeline's incremental updates: records into the record store's "
                    "overlay, SPARQL Update to QLever.")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--updates", metavar="S3_URL", help="the updates' prefix, s3://bucket/prefix/")
    where.add_argument("--from", dest="source_dir", metavar="DIR",
                       help="a directory holding the same files (a test, or after aws s3 sync)")
    parser.add_argument("--profile", help="the AWS profile to read S3 with")
    parser.add_argument("--lmdb", dest="lmdb_path",
                        help="the record store (default QLMT_LMDB_PATH); its overlay is "
                             "<lmdb path>.updates.lmdb")
    parser.add_argument("--endpoint", help="QLever's SPARQL endpoint (default from the QLMT_QL* settings)")
    parser.add_argument("--label", help="apply this update only (the oldest not yet applied)")
    parser.add_argument("--list", action="store_true", help="list the updates and which are applied")
    parser.add_argument("--dry-run", action="store_true", help="fetch and count; change nothing")
    parser.add_argument("--baseline", metavar="LABEL",
                        help="record that the store and QLever hold every update up to LABEL "
                             "and none after (a full load whose store's meta does not say): a "
                             "new, empty overlay; apply nothing")
    parser.add_argument("--no-qlever", dest="qlever", action="store_false", help="leave QLever alone")
    parser.add_argument("--no-lmdb", dest="lmdb", action="store_false",
                        help="leave the records alone (the overlay still records what was done)")
    parser.add_argument("--workdir", help="where downloads go (default a temporary directory, removed after)")
    parser.add_argument("--max-bytes", type=int, default=MAX_REQUEST_BYTES,
                        help="largest SPARQL Update request, in bytes")
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds to wait for QLever a request")
    return parser.parse_known_args(argv)


def resolve(args, rest):
    """Fill in the defaults from the middle tier's settings; refuse what cannot work."""
    from qleverlux.settings import load_settings

    settings = load_settings(rest)
    if not args.qlever and not args.lmdb:
        raise UpdateError("--no-qlever and --no-lmdb leave nothing to do")
    args.lmdb_path = (args.lmdb_path or settings.lmdb_path or "").rstrip("/")
    args.endpoint = args.endpoint or settings.sparql_endpoint
    if not args.lmdb_path:
        raise UpdateError("no record store: set QLMT_LMDB_PATH or pass --lmdb (its overlay, "
                          "beside it, says what is applied)")
    if args.lmdb:
        if settings.lmdb_key_format != "uuid":
            raise UpdateError(f"the record store is keyed by {settings.lmdb_key_format}; updates "
                              f"are for a store keyed by uuid")
        if settings.lmdb_json_path:
            raise UpdateError("QLMT_LMDB_JSON_PATH is set: the store wraps its records, and an "
                              "update writes them bare")
    args.overlay = overlay_path(args.lmdb_path)
    args.token = os.environ.get(TOKEN_ENV, "")
    if args.qlever and not args.token and not (args.dry_run or args.list or args.baseline):
        raise UpdateError(f"{TOKEN_ENV} is not set: QLever needs its access token for an update")
    for label in (args.label, args.baseline):
        if label and not re.fullmatch(LABEL, label):
            raise UpdateError(f"{label!r} is not an update label (YYYY-MM-DD-HHMMSS)")
    return args


def sides_of(args):
    return [s for s in SIDES if getattr(args, s)]


def show_list(source, deployment, manifests, incomplete, sides):
    meta = deployment.meta
    there = "" if deployment.overlay is not None else ", not made yet"
    print(f"Updates at {source.describe()}; overlay {deployment.path}{there} ({meta.describe()})")
    if meta.applied:
        print(f"  applied: {', '.join(meta.applied)}")
    for label in sorted(set(manifests) | set(incomplete)):
        if label in incomplete:
            print(f"  {label}  incomplete (no manifest yet)")
            continue
        status = meta.status(label, sides)
        partial = meta.partial.get(label)
        note = f" ({' and '.join(partial)} only)" if partial and status != "applied" else ""
        print(f"  {label}  {status}{note}")


def run(args):
    sides = sides_of(args)
    source = open_source(args)
    writing = bool(args.baseline) or not (args.list or args.dry_run)
    with contextlib.ExitStack() as stack:
        if writing:
            os.makedirs(os.path.dirname(os.path.abspath(args.overlay)), exist_ok=True)
            stack.enter_context(locked(args.overlay))
        deployment = Deployment(args, write=writing)
        stack.callback(deployment.close)
        return run_with(args, sides, source, deployment)


def run_with(args, sides, source, deployment):
    if args.baseline:
        return 0
    manifests, incomplete = list_updates(source)
    if args.list:
        show_list(source, deployment, manifests, incomplete, sides)
        return 0
    meta = deployment.meta
    for label in sorted(incomplete):
        if meta.status(label, sides) == "pending":
            print(f"{label}: no manifest yet, left for a later run")
    pending = [label for label in sorted(manifests) if meta.status(label, sides) == "pending"]
    # an update after the baseline that a newer one overtook was never applied: a
    # manifest that arrived late (an upload sent again by hand). Not applied now,
    # since applying it after a newer one could bring back what that one deleted;
    # the failsafe replays them all in order
    missed = [label for label in sorted(manifests)
              if meta.status(label, sides) == "skipped"
              and (meta.baseline is None or label > meta.baseline)]
    if missed:
        print(f"WARNING: {len(missed)} update(s) after the baseline were never applied and are "
              f"older than the last applied ({meta.last}), so they are not applied now: "
              f"{', '.join(missed)}. To take them in: delete the overlay and run again (the "
              f"README's failsafe), which replays every update since the baseline in order.")
    if args.label:
        if args.label not in manifests:
            raise UpdateError(f"no manifest for update {args.label} at {source.describe()}")
        status = meta.status(args.label, sides)
        if status == "applied":
            print(f"{args.label}: already applied")
            return 0
        if status == "skipped":
            raise UpdateError(f"{args.label} is not newer than the last applied, {meta.last}")
        older = [label for label in pending if label < args.label]
        if older:
            raise UpdateError(f"{args.label}: apply {older[0]} first ({len(older)} older "
                              f"update(s) not applied)")
        pending = [args.label]
    if not pending:
        print(f"Nothing to apply from {source.describe()} (last applied {meta.last or 'none'})")
        return 0

    what = "Would apply" if args.dry_run else "Applying"
    print(f"{what} {len(pending)} update(s) from {source.describe()} to "
          f"{' and '.join(sides)}{' (dry run)' if args.dry_run else ''}")
    workdir = args.workdir or tempfile.mkdtemp(prefix="apply-update-")
    os.makedirs(workdir, exist_ok=True)
    applied = []
    try:
        for label in pending:
            todo = [s for s in sides if s not in deployment.meta.done_sides(label)]
            step = argparse.Namespace(**{**vars(args), "lmdb": "lmdb" in todo,
                                         "qlever": "qlever" in todo})
            try:
                said = apply_one(source, label, manifests[label], step, workdir, deployment)
                if not args.dry_run:
                    deployment.writable().record(label, todo)
            except UpdateError as e:
                print(f"{label}: FAILED: {e}", file=sys.stderr)
                print(f"{len(applied)} of {len(pending)} update(s) applied; "
                      f"{label} and any after it are not", file=sys.stderr)
                return 1
            applied.append(label)
            print(f"{label}: {said}")
    finally:
        if not args.workdir:
            shutil.rmtree(workdir, ignore_errors=True)
    done = "checked" if args.dry_run else "applied"
    where = "" if set(sides) >= set(SIDES) else f" to {' and '.join(sides)}"
    print(f"{len(applied)} update(s) {done}; last applied{where} "
          f"{deployment.meta.last_for(sides) or 'none'}")
    return 0


def main(argv=None):
    args, rest = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return run(resolve(args, rest))
    except UpdateError as e:
        print(f"apply_update: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
