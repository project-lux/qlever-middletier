"""Apply the data pipeline's incremental updates to this deployment: records into the LMDB
record store, SPARQL Update to QLever.

    python -m qleverlux.apply_update --updates s3://bucket/prefix/ [--profile NAME]
    python -m qleverlux.apply_update --from DIR
    ... [--list] [--dry-run] [--label L] [--no-qlever | --no-lmdb] [--state FILE] [--workdir DIR]

The pipeline's ``lux update`` writes one set of files an update, named for its label (the
run's time, ``YYYY-MM-DD-HHMMSS``, so labels sort in time order), and uploads them to one S3
prefix with the manifest last, so an update whose manifest is there is complete:

``update_<label>_records.jsonl.gz``
    the records the update built, one JSON record a line: each line goes into the store's
    ``data`` db as it is, zlib-compressed, keyed by the 16 bytes of the UUID that ends its
    ``id``.
``update_<label>_deletes.txt``
    the URIs of the records it deleted, one a line: their keys are removed from ``data``.
``update_<label>.ru``
    SPARQL Update for QLever: operations, each with its own PREFIX lines, separated by
    `` ;\\n``. Sent in order, several to a request up to `MAX_REQUEST_BYTES`.
``update_<label>.json``
    the manifest: ``files`` {what: name} and ``sizes`` {what: bytes} for ``records``,
    ``deletes``, ``discovery`` (the ``.ru``), and ``refs`` / ``marklogic``, which are the
    pipeline's own and the MarkLogic load's and are not read here.

Each update is applied in three steps, in this order: the records into LMDB, the ``.ru`` to
QLever, the deletes from LMDB. So a search never finds a record whose JSON is not there yet,
and a deleted record leaves search before its JSON goes. Every step can be run again: a run
that stops part way through an update starts that update again from its first step. Updates
are applied oldest first and a run stops at the first that fails, since an older update
applied after a newer one could put back a record the newer one deleted.

The state file (``<lmdb path>.applied.json`` unless ``--state``) says what this deployment
holds: ``applied`` (every label with both sides done), ``last`` (the newest of them, or the
baseline: nothing at or before it is applied), ``partial`` ({label: ["lmdb"] or ["qlever"]},
an update applied to one side with ``--no-qlever`` or ``--no-lmdb``), and ``baseline`` /
``baseline_from``, the label of the full build the store and QLever's index were made from and
where it was learnt. A run applies every update newer than ``last`` that is not done for the
sides it applies.

The baseline comes from the store itself: the pipeline's ``lux export --format lmdb`` writes
``baseline`` (the full build's label) into the description in its ``meta`` db. When that is
newer than the state file's baseline, or the state file has none, the run adopts it before
anything else: a new full load, so updates recorded as applied after it were applied to the
store it replaced and are forgotten. ``--baseline LABEL`` by hand (a store without one in its
meta) does the same, and is refused when older than the store's own.

The store is written ``lock=True`` with the reader table the server sizes
(`lmdb_store.max_readers`), so the server can serve it all the while. Every state file write
is a new file (by rename), which is what tells the server's processes to empty their caches
of QLever's answers (``clients/update_state.py``).

Only the store's ``data`` db is written. Its ``index`` db (records by class, read by dataset
extraction, never by the middle tier) is left as the full build made it until the next one.
"""

from __future__ import annotations

import argparse
import contextlib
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

from qleverlux.clients.lmdb_store import max_readers, open_record_store
from qleverlux.clients.update_state import state_path

#: An update's label: its run's time, with ``-2``, ``-3``... when two runs shared a second.
LABEL = r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{6}(?:-[0-9]+)?"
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
HEADROOM = 4 * 1024 ** 3
#: When the store's ``meta`` does not say the level its records were compressed at.
DEFAULT_ZLIB_LEVEL = 9
TOKEN_ENV = "QLEVER_ACCESS_TOKEN"
TIMEOUT = 600
#: Where a baseline was learnt, as the state file and ``--list`` say it.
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


# -- the state file -------------------------------------------------------------------------


class State:
    """What this deployment holds (see the module's docstring), written by rename."""

    def __init__(self, path):
        self.path = path
        self.applied, self.last, self.partial = [], None, {}
        self.baseline_label = self.baseline_from = None
        #: a baseline adopted in memory only (``--list``, ``--dry-run``)
        self.unsaved = False
        if os.path.exists(path):
            with open(path) as fh:
                data = json.load(fh)
            self.applied = list(data.get("applied") or [])
            self.last = data.get("last")
            self.partial = {k: list(v) for k, v in (data.get("partial") or {}).items()}
            self.baseline_label = data.get("baseline")
            self.baseline_from = data.get("baseline_from")

    def done_sides(self, label):
        if label in self.applied:
            return set(SIDES)
        return set(self.partial.get(label, ()))

    def status(self, label, sides):
        """``applied``, ``skipped`` (at or before ``last``, never applied: in the full load
        the store was made from) or ``pending`` for the `sides` asked for."""
        if set(sides) <= self.done_sides(label):
            return "applied"
        if self.last is not None and label <= self.last and label not in self.partial:
            return "skipped"
        return "pending"

    def record(self, label, sides):
        done = self.done_sides(label) | set(sides)
        if done >= set(SIDES):
            self.partial.pop(label, None)
            if label not in self.applied:
                self.applied.append(label)
                self.applied.sort()
            self.last = max(self.last or label, label)
        else:
            self.partial[label] = sorted(done)
        self.save()

    def baseline(self, label, origin=FROM_FLAG, save=True):
        """Take the store and QLever as a full load at `label` made them: every update at
        or before it is in them, and none after (one recorded as applied since was applied
        to what the load replaced). Returns the labels forgotten."""
        forgotten = sorted({k for k in [*self.applied, *self.partial] if k > label})
        self.applied = [k for k in self.applied if k <= label]
        self.partial = {}
        self.last = label
        self.baseline_label, self.baseline_from = label, origin
        if save:
            self.save()
        else:
            self.unsaved = True
        return forgotten

    def describe_baseline(self):
        if not self.baseline_label:
            return "no baseline"
        note = ", not yet recorded" if self.unsaved else ""
        return f"baseline {self.baseline_label} from {self.baseline_from or 'unknown'}{note}"

    def save(self):
        data = {"applied": self.applied, "last": self.last}
        if self.partial:
            data["partial"] = self.partial
        if self.baseline_label:
            data["baseline"] = self.baseline_label
            data["baseline_from"] = self.baseline_from
        self.unsaved = False
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, self.path)


@contextlib.contextmanager
def locked(state_path):
    """One run at a time against a state file."""
    with open(f"{state_path}.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise UpdateError(f"another run holds {state_path}.lock") from e
        yield


# -- LMDB -----------------------------------------------------------------------------------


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


def describe(env):
    """The store's description, its ``meta`` db's ``store`` key; {} when it has none."""
    with contextlib.suppress(lmdb.Error, ValueError):
        meta = env.open_db(b"meta", create=False)
        with env.begin(db=meta) as txn:
            raw = txn.get(b"store")
        if raw:
            about = json.loads(raw)
            if isinstance(about, dict):
                return about
    return {}


def store_baseline(path, readers):
    """The label of the full build the store at `path` was made from, as its ``meta`` says
    (``baseline``), or None: no store there, no meta, or not a label."""
    if not path or not os.path.isfile(os.path.join(path, "data.mdb")):
        return None
    env, _locked = open_record_store(path, readers)
    try:
        label = describe(env).get("baseline")
    finally:
        env.close()
    if label is None:
        return None
    if not isinstance(label, str) or not re.fullmatch(LABEL, label):
        print(f"{path}: its meta's baseline {label!r} is not an update label; ignored",
              file=sys.stderr)
        return None
    return label


class Store:
    """The record store opened to write its ``data`` db, taking part in LMDB's locking with
    the reader table the server sizes (`readers`), so the server can read it all the while."""

    def __init__(self, path, write=True, readers=None):
        data_file = os.path.join(path, "data.mdb")
        if not os.path.isfile(data_file):
            raise UpdateError(f"{path} is not an LMDB record store (no data.mdb)")
        size = os.path.getsize(data_file)
        readers = readers or max_readers(1)
        if write:
            try:
                self.env = lmdb.open(path, max_dbs=3, map_size=max(size + HEADROOM, 2 * size),
                                     lock=True, create=False, max_readers=readers)
            except lmdb.Error as e:
                raise UpdateError(f"{path} cannot be opened to write: {e}") from e
            # reader slots a dead process left would keep the pages it was reading from reuse
            stale = self.env.reader_check()
            if stale:
                print(f"{path}: cleared {stale} reader slot(s) left by processes that are gone")
        else:
            self.env, _locked = open_record_store(path, readers)
        try:
            self.data = self.env.open_db(b"data", create=False)
        except lmdb.Error as e:
            self.env.close()
            raise UpdateError(f"{path} has no data db: {e}") from e
        about = describe(self.env)
        self.level = int(about.get("zlib_level", DEFAULT_ZLIB_LEVEL))
        self.keys = about.get("keys")
        if self.keys not in (None, "uuid"):
            self.env.close()
            raise UpdateError(f"{path} is keyed by {self.keys}, not uuid: not a store of "
                              f"the merged records")

    def close(self):
        self.env.close()

    def upsert(self, path):
        """``{"put", "new"}``: records written, and how many were not there before."""
        put = new = 0
        try:
            for batch in batches(read_records(path)):
                with self.env.begin(write=True, db=self.data) as txn:
                    # by key, which LMDB writes fastest; a stable sort, so of two lines for
                    # one record the later still wins
                    for key, line in sorted(batch, key=lambda kl: kl[0]):
                        if txn.replace(key, zlib.compress(line, self.level)) is None:
                            new += 1
                        put += 1
        except lmdb.MapFullError as e:
            raise UpdateError(f"the store is full: {e}") from e
        return {"put": put, "new": new}

    def delete(self, path):
        """``{"deleted", "absent"}``: keys removed, and keys that were not there."""
        deleted = absent = 0
        for batch in batches(read_deletes(path)):
            with self.env.begin(write=True, db=self.data) as txn:
                for key in sorted(batch):
                    if txn.delete(key):
                        deleted += 1
                    else:
                        absent += 1
        return {"deleted": deleted, "absent": absent}

    def count_present(self, keys):
        """``(present, absent)`` among `keys`, read only (``--dry-run``)."""
        present = absent = 0
        with self.env.begin(db=self.data, buffers=True) as txn:
            for key in keys:
                if txn.get(key) is None:
                    absent += 1
                else:
                    present += 1
        return present, absent


# -- QLever ---------------------------------------------------------------------------------


def read_operations(path):
    """The ``.ru`` file's operations in order. Literals hold no raw newline, so `SEPARATOR`
    is only ever between operations."""
    with open(path, encoding="utf-8") as fh:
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


def apply_one(source, label, manifest_name, args, workdir):
    """Apply one update to the sides asked for; returns what was done, as text."""
    manifest = read_manifest(source, manifest_name)
    parts = [p for p in PARTS if (p != "discovery" or args.qlever) and (p == "discovery" or args.lmdb)]
    paths = fetch_parts(source, manifest, label, workdir, parts)
    said = []
    if args.dry_run:
        records = [k for k, _line in read_records(paths["records"])] if "records" in paths else []
        deletes = list(read_deletes(paths["deletes"])) if "deletes" in paths else []
        if args.lmdb:
            line = f"{len(records):,} records to put, {len(deletes):,} keys to delete"
            if os.path.isfile(os.path.join(args.lmdb_path, "data.mdb")):
                store = Store(args.lmdb_path, write=False, readers=args.max_readers)
                try:
                    present, _ = store.count_present(records)
                    _gone, absent = store.count_present(deletes)
                finally:
                    store.close()
                line += f" ({present:,} replacing a record, {absent:,} not there)"
            said.append(line)
        if "discovery" in paths:
            ops = read_operations(paths["discovery"])
            said.append(f"{len(ops):,} update operations in {len(requests_of(ops, args.max_bytes)):,} requests")
        return "; ".join(said) or "nothing in it"

    store = Store(args.lmdb_path, readers=args.max_readers) if args.lmdb and ("records" in paths or "deletes" in paths) else None
    try:
        if store and "records" in paths:
            got = store.upsert(paths["records"])
            said.append(f"{got['put']:,} records put ({got['new']:,} new)")
        if "discovery" in paths:
            got = apply_discovery(paths["discovery"], args.endpoint, args.token, args.max_bytes,
                                  args.timeout)
            said.append(f"{got['operations']:,} update operations in {got['requests']:,} requests")
        if store and "deletes" in paths:
            got = store.delete(paths["deletes"])
            said.append(f"{got['deleted']:,} keys deleted ({got['absent']:,} not there)")
    finally:
        if store:
            store.close()
    return "; ".join(said) or "nothing in it"


# -- the command ----------------------------------------------------------------------------


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m qleverlux.apply_update", allow_abbrev=False,
        description="Apply the pipeline's incremental updates: records into LMDB, SPARQL Update to QLever.")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--updates", metavar="S3_URL", help="the updates' prefix, s3://bucket/prefix/")
    where.add_argument("--from", dest="source_dir", metavar="DIR",
                       help="a directory holding the same files (a test, or after aws s3 sync)")
    parser.add_argument("--profile", help="the AWS profile to read S3 with")
    parser.add_argument("--lmdb", dest="lmdb_path", help="the record store (default QLMT_LMDB_PATH)")
    parser.add_argument("--endpoint", help="QLever's SPARQL endpoint (default from the QLMT_QL* settings)")
    parser.add_argument("--state", help="the state file (default <lmdb path>.applied.json)")
    parser.add_argument("--label", help="apply this update only (the oldest not yet applied)")
    parser.add_argument("--list", action="store_true", help="list the updates and which are applied")
    parser.add_argument("--dry-run", action="store_true", help="fetch and count; change nothing")
    parser.add_argument("--baseline", metavar="LABEL",
                        help="record that the store and QLever hold every update up to LABEL "
                             "and none after (a full load whose store's meta does not say) "
                             "and apply nothing")
    parser.add_argument("--no-qlever", dest="qlever", action="store_false", help="leave QLever alone")
    parser.add_argument("--no-lmdb", dest="lmdb", action="store_false", help="leave the record store alone")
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
    if args.lmdb:
        if not args.lmdb_path:
            raise UpdateError("no record store: set QLMT_LMDB_PATH or pass --lmdb")
        if settings.lmdb_key_format != "uuid":
            raise UpdateError(f"the record store is keyed by {settings.lmdb_key_format}; updates "
                              f"are for a store keyed by uuid")
        if settings.lmdb_json_path:
            raise UpdateError("QLMT_LMDB_JSON_PATH is set: the store wraps its records, and an "
                              "update writes them bare")
    if not args.state:
        if not args.lmdb_path:
            raise UpdateError("no state file: pass --state (or --lmdb, beside which it goes)")
        args.state = state_path(args.lmdb_path)
    # the server's reader table size: the first to open the store sizes it for everyone
    args.max_readers = max_readers(settings.workers)
    args.token = os.environ.get(TOKEN_ENV, "")
    if args.qlever and not args.token and not (args.dry_run or args.list or args.baseline):
        raise UpdateError(f"{TOKEN_ENV} is not set: QLever needs its access token for an update")
    for label in (args.label, args.baseline):
        if label and not re.fullmatch(LABEL, label):
            raise UpdateError(f"{label!r} is not an update label (YYYY-MM-DD-HHMMSS)")
    return args


def sides_of(args):
    return [s for s in SIDES if getattr(args, s)]


def show_list(source, state, manifests, incomplete, sides):
    print(f"Updates at {source.describe()}; state {state.path} (last {state.last or 'none'}; "
          f"{state.describe_baseline()})")
    for label in sorted(set(manifests) | set(incomplete)):
        if label in incomplete:
            print(f"  {label}  incomplete (no manifest yet)")
            continue
        status = state.status(label, sides)
        partial = state.partial.get(label)
        note = f" ({' and '.join(partial)} only)" if partial and status != "applied" else ""
        print(f"  {label}  {status}{note}")


def adopt_baseline(state, label, origin, save):
    """Take `label` as the baseline (see `State.baseline`) and say so."""
    forgotten = state.baseline(label, origin, save=save)
    what = "would be taken" if not save else "taken"
    print(f"{state.path}: baseline {label} from {origin}: every update up to it {what} as "
          f"in the store and QLever")
    if forgotten:
        print(f"  {len(forgotten)} update(s) after it that were applied to what the full load "
              f"replaced {'would be' if not save else 'are'} applied again: "
              f"{', '.join(forgotten)}")


def check_baseline(state, args):
    """Adopt the store's own baseline when it is newer than the state file's, then a
    ``--baseline`` given by hand, refused when older than the store's."""
    save = not (args.list or args.dry_run)
    meta = store_baseline(args.lmdb_path, args.max_readers)
    if meta and (state.baseline_label is None or meta > state.baseline_label):
        adopt_baseline(state, meta, FROM_STORE, save)
    if args.baseline:
        if meta and args.baseline < meta:
            raise UpdateError(f"--baseline {args.baseline} is older than the store's own, {meta} "
                              f"(its meta): the store holds every update up to {meta}")
        if args.baseline == state.baseline_label:
            print(f"{state.path}: {args.baseline} is already the baseline "
                  f"(from {state.baseline_from})")
        else:
            adopt_baseline(state, args.baseline, FROM_FLAG, save=True)


def run(args):
    sides = sides_of(args)
    source = open_source(args)
    writing = args.baseline or not (args.list or args.dry_run)
    if writing:
        os.makedirs(os.path.dirname(os.path.abspath(args.state)), exist_ok=True)
    with contextlib.ExitStack() as stack:
        if writing:
            stack.enter_context(locked(args.state))
        return run_locked(args, sides, source)


def run_locked(args, sides, source):
    state = State(args.state)
    check_baseline(state, args)
    if args.baseline:
        return 0
    manifests, incomplete = list_updates(source)
    if args.list:
        show_list(source, state, manifests, incomplete, sides)
        return 0
    for label in sorted(incomplete):
        if state.status(label, sides) == "pending":
            print(f"{label}: no manifest yet, left for a later run")
    pending = [label for label in sorted(manifests) if state.status(label, sides) == "pending"]
    if args.label:
        if args.label not in manifests:
            raise UpdateError(f"no manifest for update {args.label} at {source.describe()}")
        status = state.status(args.label, sides)
        if status == "applied":
            print(f"{args.label}: already applied")
            return 0
        if status == "skipped":
            raise UpdateError(f"{args.label} is not newer than the last applied, {state.last}")
        older = [label for label in pending if label < args.label]
        if older:
            raise UpdateError(f"{args.label}: apply {older[0]} first ({len(older)} older "
                              f"update(s) not applied)")
        pending = [args.label]
    if not pending:
        print(f"Nothing to apply from {source.describe()} (last applied {state.last or 'none'})")
        return 0

    what = "Would apply" if args.dry_run else "Applying"
    print(f"{what} {len(pending)} update(s) from {source.describe()} to "
          f"{' and '.join(sides)}{' (dry run)' if args.dry_run else ''}")
    workdir = args.workdir or tempfile.mkdtemp(prefix="apply-update-")
    os.makedirs(workdir, exist_ok=True)
    applied = []
    try:
        for label in pending:
            todo = [s for s in sides if s not in state.done_sides(label)]
            step = argparse.Namespace(**{**vars(args), "lmdb": "lmdb" in todo,
                                         "qlever": "qlever" in todo})
            try:
                said = apply_one(source, label, manifests[label], step, workdir)
            except UpdateError as e:
                print(f"{label}: FAILED: {e}", file=sys.stderr)
                print(f"{len(applied)} of {len(pending)} update(s) applied; "
                      f"{label} and any after it are not", file=sys.stderr)
                return 1
            if not args.dry_run:
                state.record(label, todo)
            applied.append(label)
            print(f"{label}: {said}")
    finally:
        if not args.workdir:
            shutil.rmtree(workdir, ignore_errors=True)
    done = "checked" if args.dry_run else "applied"
    print(f"{len(applied)} update(s) {done}; last applied {state.last or 'none'}")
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
