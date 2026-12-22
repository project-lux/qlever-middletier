"""``python -m qleverlux.apply_update``: the pipeline's incremental updates applied to the overlay
beside the LMDB record store and to QLever, from a directory of made-up update files and a fake
QLever; and the server reading the store through its overlay."""

import gzip
import json
import os
import subprocess
import sys
import uuid
import zlib

import lmdb
import pytest

from qleverlux import apply_update
from qleverlux.apply_update import SEPARATOR, main, requests_of
from qleverlux.clients.overlay import TOMBSTONE

DATA = "https://lux.collections.yale.edu/data/"
PREFIX = "PREFIX lux: <https://lux.collections.yale.edu/ns/>\n"
FIRST, SECOND, THIRD = "2026-12-01-000000", "2026-12-20-120000", "2026-12-21-090000"
#: The main store's records: 1, 2 and 3 are changed or deleted by the updates, 6 never is.
MAIN = {1: "one", 2: "two", 3: "three", 6: "six"}


def uri(n, cls="person"):
    return f"{DATA}{cls}/{uuid.UUID(int=n)}"


def key(n):
    return uuid.UUID(int=n).bytes


def make_store(path, records=None, baseline="2026-11-30-000000"):
    """A store as the pipeline's distribution.py builds one: data, index, meta (with the
    label of the full build it came from, `baseline`, when given)."""
    records = records if records is not None else {n: {"id": uri(n), "v": v} for n, v in MAIN.items()}
    about = {"format": 1, "keys": "uuid", "zlib_level": 1}
    if baseline:
        about["baseline"] = baseline
    env = lmdb.open(str(path), max_dbs=3, map_size=64 * 1024 ** 2)
    data, index, meta = (env.open_db(name) for name in (b"data", b"index", b"meta"))
    with env.begin(write=True) as txn:
        for n, record in records.items():
            txn.put(key(n), zlib.compress(json.dumps(record).encode(), 1), db=data)
        txn.put(b"Person", b"".join(key(n) for n in sorted(records)), db=index)
        txn.put(b"store", json.dumps(about).encode(), db=meta)
    env.close()


def read_lmdb(path):
    """``({key: value}, description)`` of an LMDB with ``data`` and ``meta``; values
    decompressed, a tombstone as it is."""
    env = lmdb.open(str(path), max_dbs=3, readonly=True, lock=False)
    db = env.open_db(b"data", create=False)
    with env.begin(db=db) as txn:
        data = {k: v if v == TOMBSTONE else zlib.decompress(v) for k, v in txn.cursor()}
    meta = env.open_db(b"meta", create=False)
    with env.begin(db=meta) as txn:
        about = json.loads(txn.get(b"store"))
    env.close()
    return data, about


def write_update(directory, label, records=(), deletes=(), operations=(), manifest=True, sizes=None,
                 plain_ru=False):
    """One update's files as ``lux update`` writes them (`plain_ru`: the ``.ru`` not gzipped,
    as it wrote them before 2026-12-22); returns the record lines."""
    stem = directory / f"update_{label}"
    lines = [json.dumps(r, separators=(",", ":")).encode() for r in records]
    files = {}
    with gzip.open(f"{stem}_records.jsonl.gz", "wb") as fh:
        fh.write(b"".join(line + b"\n" for line in lines))
    files["records"] = f"update_{label}_records.jsonl.gz"
    (directory / f"update_{label}_deletes.txt").write_text("".join(u + "\n" for u in deletes))
    files["deletes"] = f"update_{label}_deletes.txt"
    ru = (SEPARATOR.join(PREFIX + op for op in operations) + "\n").encode("utf-8")
    if plain_ru:
        (directory / f"update_{label}.ru").write_bytes(ru)
        files["discovery"] = f"update_{label}.ru"
    else:
        with gzip.open(f"{stem}.ru.gz", "wb") as fh:
            fh.write(ru)
        files["discovery"] = f"update_{label}.ru.gz"
    # the pipeline's own: never read here
    (directory / f"update_{label}_refs.ru.gz").write_text("not for the middle tier")
    files["refs"] = f"update_{label}_refs.ru.gz"
    if manifest:
        real = {what: os.path.getsize(directory / name) for what, name in files.items()}
        (directory / f"update_{label}.json").write_text(json.dumps({
            "label": label, "created": label, "files": files, "sizes": {**real, **(sizes or {})},
            "exported": len(lines), "deleted": len(deletes)}))
    return lines


class FakeQLever:
    def __init__(self, fail_on=None):
        self.bodies = []
        self.headers = []
        self.params = []
        self.fail_on = fail_on

    def __call__(self, url, data=None, headers=None, timeout=None, params=None, **kw):
        body = data.decode()
        self.bodies.append(body)
        self.headers.append(headers)
        self.params.append(params)

        class R:
            status_code = 200
            text = "{}"

        if self.fail_on and self.fail_on in body:
            R.status_code, R.text = 400, '{"exception": "no"}'
        return R()

    def operations(self):
        return [op for body in self.bodies for op in body.split(SEPARATOR)]

    def last_lines(self):
        return [op.split("\n")[-1] for op in self.operations()]

    def clear(self):
        self.bodies.clear()
        self.headers.clear()
        self.params.clear()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)           # no .env of this checkout's
    monkeypatch.setenv("QLEVER_ACCESS_TOKEN", "secret")
    for var in [v for v in os.environ if v.startswith("QLMT_")]:
        monkeypatch.delenv(var)
    qlever = FakeQLever()
    monkeypatch.setattr(apply_update.requests, "post", qlever)
    updates = tmp_path / "updates"
    updates.mkdir()
    store = tmp_path / "records.lmdb"
    make_store(store)
    overlay = tmp_path / "records.lmdb.updates.lmdb"
    return tmp_path, updates, store, overlay, qlever


def run(store, updates, *extra):
    return main(["--from", str(updates), "--lmdb", str(store), "--endpoint", "http://qlever/sparql", *extra])


def two_updates(updates, store, qlever):
    """An update already applied, and two newer ones."""
    write_update(updates, FIRST, records=[{"id": uri(9), "v": "old"}], operations=["INSERT DATA { <a> <b> <c> }"])
    assert run(store, updates, "--label", FIRST) == 0
    qlever.clear()
    first = write_update(updates, SECOND,
                         records=[{"id": uri(1), "v": "one, changed"}, {"id": uri(4), "v": "four"}],
                         deletes=[uri(2), uri(77)],
                         operations=["DELETE WHERE { <x1> ?p ?o }", "INSERT DATA { <x1> <p> \"a ; b\" }"])
    second = write_update(updates, THIRD,
                          records=[{"id": uri(4), "v": "four again"}],
                          deletes=[uri(3)],
                          operations=["DELETE WHERE { <x2> ?p ?o }"])
    return first, second


def lmdb_cache(path, key_format="uuid"):
    from types import SimpleNamespace

    from qleverlux.clients.lmdb_store import LmdbCache

    return LmdbCache(SimpleNamespace(lmdb_path=str(path), use_lmdb_data_cache=True,
                                     lmdb_key_format=key_format, lmdb_json_path=""))


def served(store, *ns):
    """What the server reads for each record, through the overlay: the JSON, or None."""
    cache = lmdb_cache(store)
    cache.connect()
    try:
        return [cache.get_bytes(str(uuid.UUID(int=n))) for n in ns]
    finally:
        cache.close()


def test_applies_newer_updates_in_order(env):
    tmp, updates, store, overlay, qlever = env
    main_before = read_lmdb(store)
    first, second = two_updates(updates, store, qlever)

    assert run(store, updates) == 0

    assert read_lmdb(store) == main_before            # the main store is never written
    data, about = read_lmdb(overlay)
    assert data[key(1)] == first[0]                   # replaced: the line as it is
    assert data[key(4)] == second[0]                  # the later update wins
    assert data[key(2)] == data[key(3)] == data[key(77)] == TOMBSTONE
    assert about["applied"] == [FIRST, SECOND, THIRD]
    assert about["role"] == "overlay" and about["baseline"] == "2026-11-30-000000"
    assert (about["records"], about["tombstones"]) == (3, 3)      # 9, 1, 4; 2, 77, 3
    assert qlever.operations() == [PREFIX + "DELETE WHERE { <x1> ?p ?o }",
                                   PREFIX + 'INSERT DATA { <x1> <p> "a ; b" }',
                                   PREFIX + "DELETE WHERE { <x2> ?p ?o }"]
    assert qlever.params[0] == {"access-token": "secret"}
    assert qlever.headers[0]["Content-Type"] == "application/sparql-update"

    # a second run has nothing to do
    qlever.clear()
    assert run(store, updates) == 0
    assert qlever.bodies == []


def test_the_server_reads_the_overlay_first(env):
    tmp, updates, store, overlay, qlever = env
    first, second = two_updates(updates, store, qlever)
    assert run(store, updates) == 0

    one, two, three, four, six, nine, absent = served(store, 1, 2, 3, 4, 6, 9, 50)
    assert one == first[0]                            # the update's record wins over the store's
    assert two is None and three is None              # tombstones hide the store's records
    assert four == second[0] and nine is not None     # only in the overlay
    assert json.loads(six) == {"id": uri(6), "v": "six"}   # a miss falls through to the store
    assert absent is None


def test_upserted_values_use_the_stores_level(env):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    assert run(store, updates) == 0
    e = lmdb.open(str(overlay), max_dbs=2, readonly=True, lock=False)
    with e.begin(db=e.open_db(b"data", create=False)) as txn:
        value = txn.get(key(4))
    e.close()
    assert value == zlib.compress(zlib.decompress(value), 1)
    assert read_lmdb(overlay)[1]["zlib_level"] == 1


def test_dry_run_changes_nothing(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    before = read_lmdb(overlay)
    capsys.readouterr()

    assert run(store, updates, "--dry-run") == 0

    assert read_lmdb(overlay) == before
    assert qlever.bodies == []
    out = capsys.readouterr().out
    assert ("2 records to put (1 replacing a record, 1 new), 2 tombstones to write "
            "(1 hiding a record, 1 already absent)") in out
    assert ("1 records to put (0 replacing a record, 1 new), 1 tombstones to write "
            "(1 hiding a record, 0 already absent)") in out
    assert "2 update operations in 1 requests" in out


def test_dry_run_without_an_overlay_makes_none(env, capsys):
    tmp, updates, store, overlay, qlever = env
    write_update(updates, SECOND, records=[{"id": uri(9)}, {"id": uri(1)}], deletes=[uri(2)])
    assert run(store, updates, "--dry-run") == 0
    assert not overlay.exists()
    assert ("2 records to put (1 replacing a record, 1 new), 1 tombstones to write "
            "(1 hiding a record, 0 already absent)") in capsys.readouterr().out


def test_qlever_failure_leaves_the_update_unrecorded(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    qlever.fail_on = "<x1>"

    assert run(store, updates) == 1

    data, about = read_lmdb(overlay)
    assert about["applied"] == [FIRST]
    assert key(4) in data                 # step 1 done: records first
    assert key(2) not in data             # step 3 not: the tombstones wait for QLever
    assert all("<x2>" not in body for body in qlever.bodies)   # the next update is not started
    assert "FAILED" in capsys.readouterr().err

    # a rerun once QLever takes it applies both
    qlever.fail_on = None
    assert run(store, updates) == 0
    data, about = read_lmdb(overlay)
    assert about["applied"] == [FIRST, SECOND, THIRD]
    assert data[key(2)] == TOMBSTONE
    assert (about["records"], about["tombstones"]) == (3, 3)   # the records put twice counted once


def test_update_without_manifest_is_skipped(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    write_update(updates, "2026-12-22-000000", records=[{"id": uri(5)}], operations=["INSERT DATA { <y> <p> <q> }"],
                 manifest=False)

    assert run(store, updates) == 0

    data, about = read_lmdb(overlay)
    assert key(5) not in data
    assert "2026-12-22-000000" not in about["applied"]
    assert "2026-12-22-000000: no manifest yet" in capsys.readouterr().out
    assert run(store, updates, "--list") == 0
    assert "2026-12-22-000000  incomplete (no manifest yet)" in capsys.readouterr().out


def test_size_mismatch_is_refused(env, capsys):
    tmp, updates, store, overlay, qlever = env
    write_update(updates, SECOND, records=[{"id": uri(4)}], sizes={"records": 1})
    assert run(store, updates) == 1
    assert "its manifest says" in capsys.readouterr().err
    assert not overlay.exists()           # made only when an update is written to it


def test_label_applies_one_only_in_order(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)

    assert run(store, updates, "--label", THIRD) == 1
    assert f"apply {SECOND} first" in capsys.readouterr().err

    assert run(store, updates, "--label", SECOND) == 0
    data, about = read_lmdb(overlay)
    assert about["applied"] == [FIRST, SECOND]
    assert key(3) not in data             # the third update is not applied


def test_a_plain_ru_from_before_the_gzip_is_read_too(env):
    tmp, updates, store, overlay, qlever = env
    write_update(updates, FIRST, operations=["INSERT DATA { <a> <b> <c> }"], plain_ru=True)
    write_update(updates, SECOND, operations=["INSERT DATA { <d> <e> <f> }"])
    assert run(store, updates) == 0
    assert [b.split("\n")[-1] for b in qlever.bodies] == \
        ["INSERT DATA { <a> <b> <c> }", "INSERT DATA { <d> <e> <f> }"]
    assert read_lmdb(overlay)[1]["applied"] == [FIRST, SECOND]


def test_one_side_at_a_time(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)

    assert run(store, updates, "--no-qlever") == 0
    assert qlever.bodies == []
    # the summary names the newest update this side got, not the newest done on both
    assert f"2 update(s) applied; last applied to lmdb {THIRD}" in capsys.readouterr().out
    data, about = read_lmdb(overlay)
    assert about["applied"] == [FIRST]
    assert about["partial"] == {SECOND: ["lmdb"], THIRD: ["lmdb"]}
    assert data[key(3)] == TOMBSTONE

    # the full run then only sends QLever its part, without fetching the records again
    os.remove(updates / f"update_{SECOND}_records.jsonl.gz")
    assert run(store, updates) == 0
    assert len(qlever.operations()) == 3
    about = read_lmdb(overlay)[1]
    assert about["applied"] == [FIRST, SECOND, THIRD] and "partial" not in about


def test_requests_are_capped_and_keep_order():
    ops = ["a" * 10, "b" * 10, "c" * 30, "d" * 5]
    assert requests_of(ops, max_bytes=25) == ["a" * 10 + SEPARATOR + "b" * 10, "c" * 30, "d" * 5]
    assert requests_of(ops) == [SEPARATOR.join(ops)]


def test_needs_the_token(env, monkeypatch, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    monkeypatch.delenv("QLEVER_ACCESS_TOKEN")
    assert run(store, updates) == 1
    assert "QLEVER_ACCESS_TOKEN" in capsys.readouterr().err
    assert run(store, updates, "--no-qlever") == 0


def test_from_s3(env, monkeypatch):
    """The S3 path, against a stand-in for boto3 serving the same directory."""
    import io
    import shutil
    import types

    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    asked = {}

    class Client:
        def get_paginator(self, name):
            assert name == "list_objects_v2"
            return self

        def paginate(self, Bucket, Prefix, Delimiter):
            asked["list"] = (Bucket, Prefix, Delimiter)
            keys = [f"exports/m/updates/{n}" for n in sorted(os.listdir(updates))]
            return [{"Contents": [{"Key": k} for k in keys if k.startswith(Prefix)]}]

        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO((updates / Key.rsplit("/", 1)[-1]).read_bytes())}

        def download_file(self, bucket, key, path):
            shutil.copy(updates / key.rsplit("/", 1)[-1], path)

    def session(profile_name=None):
        asked["profile"] = profile_name
        return types.SimpleNamespace(client=lambda name: Client())

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(Session=session))
    work = tmp / "work"
    assert main(["--updates", "s3://bucket/exports/m/updates", "--profile", "lux", "--lmdb", str(store),
                 "--endpoint", "http://qlever/sparql", "--workdir", str(work)]) == 0
    assert asked == {"profile": "lux", "list": ("bucket", "exports/m/updates/update_", "/")}
    assert read_lmdb(overlay)[1]["applied"] == [FIRST, SECOND, THIRD]
    assert sorted(os.listdir(work)) == sorted(  # what was fetched: never refs
        f"update_{label}{suffix}" for label in (SECOND, THIRD)
        for suffix in ("_records.jsonl.gz", "_deletes.txt", ".ru.gz"))


# -- the baseline ---------------------------------------------------------------------------


def reload_store(store, baseline):
    """The store replaced by a full load's, made at `baseline`."""
    import shutil

    shutil.rmtree(store)
    make_store(store, baseline=baseline)


def test_list_shows_the_overlays_baseline_and_applied(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    assert run(store, updates, "--label", SECOND) == 0
    capsys.readouterr()

    assert run(store, updates, "--list") == 0

    out = capsys.readouterr().out
    assert (f"overlay {overlay} (baseline 2026-11-30-000000 from store meta; last {SECOND}; "
            f"3 record(s), 2 tombstone(s))") in out
    assert f"  applied: {FIRST}, {SECOND}" in out
    assert f"  {FIRST}  applied" in out and f"  {THIRD}  pending" in out


def test_the_first_run_after_a_full_load_takes_the_baseline_from_the_store(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    import shutil

    shutil.rmtree(overlay)
    reload_store(store, "2026-12-20-235959")
    capsys.readouterr()

    # --list says what it would take, and makes nothing
    assert run(store, updates, "--list") == 0
    out = capsys.readouterr().out
    assert f"overlay {overlay}, not made yet (baseline 2026-12-20-235959 from store meta" in out
    assert f"{FIRST}  skipped" in out and f"{SECOND}  skipped" in out
    assert f"{THIRD}  pending" in out
    assert not overlay.exists()

    assert run(store, updates) == 0             # no flags
    assert "new overlay, baseline 2026-12-20-235959 from store meta" in capsys.readouterr().out
    assert qlever.last_lines() == ["DELETE WHERE { <x2> ?p ?o }"]
    data, about = read_lmdb(overlay)
    assert sorted(data) == [key(3), key(4)]     # older updates not applied, the newer one is
    assert about["baseline"] == "2026-12-20-235959" and about["baseline_from"] == "store meta"
    assert about["applied"] == [THIRD]


def test_a_stale_overlay_is_dropped_and_what_it_held_applied_again(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    assert run(store, updates) == 0
    reload_store(store, "2026-12-20-235959")
    qlever.clear()
    capsys.readouterr()

    # --list and --dry-run say so and leave it
    assert run(store, updates, "--list") == 0
    out = capsys.readouterr().out
    assert "would be dropped" in out and f"{THIRD}  pending" in out
    assert read_lmdb(overlay)[1]["applied"] == [FIRST, SECOND, THIRD]

    # a newer full load: what came before it is in the new store, the update after it was
    # applied only over the old one, so it is applied again
    assert run(store, updates) == 0
    out = capsys.readouterr().out
    assert ("stale: made over baseline 2026-11-30-000000, and the store's is 2026-12-20-235959 "
            "(a newer full load): dropped") in out
    assert f"it held 3 update(s): {FIRST}, {SECOND}, {THIRD}" in out
    assert f"1 of them after 2026-12-20-235959 are applied again: {THIRD}" in out
    assert qlever.last_lines() == ["DELETE WHERE { <x2> ?p ?o }"]
    data, about = read_lmdb(overlay)
    assert sorted(data) == [key(3), key(4)]
    assert about["baseline"] == "2026-12-20-235959" and about["applied"] == [THIRD]


def test_an_overlay_newer_than_the_stores_baseline_is_kept(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    assert run(store, updates, "--baseline", "2026-12-20-235959") == 0
    assert run(store, updates) == 0
    capsys.readouterr()

    assert run(store, updates) == 0

    assert "stale" not in capsys.readouterr().out
    about = read_lmdb(overlay)[1]
    assert about["baseline"] == "2026-12-20-235959" and about["baseline_from"] == "--baseline"
    assert about["applied"] == [THIRD]
    assert qlever.last_lines() == ["DELETE WHERE { <x2> ?p ?o }"]


def test_baseline_by_hand_wins_when_newer_and_is_refused_when_older(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    reload_store(store, "2026-12-10-000000")
    capsys.readouterr()

    assert run(store, updates, "--baseline", "2026-12-05-000000") == 1
    assert "older than the store's own, 2026-12-10-000000" in capsys.readouterr().err

    assert run(store, updates, "--baseline", "2026-12-20-235959") == 0
    assert qlever.bodies == []                   # --baseline applies nothing
    about = read_lmdb(overlay)[1]
    assert about["baseline"] == "2026-12-20-235959" and about["baseline_from"] == "--baseline"
    assert about["applied"] == []
    assert run(store, updates, "--list") == 0
    out = capsys.readouterr().out
    assert "baseline 2026-12-20-235959 from --baseline" in out
    assert f"{SECOND}  skipped" in out and f"{THIRD}  pending" in out


def test_a_meta_baseline_that_is_not_a_label_is_ignored(env, capsys):
    tmp, updates, store, overlay, qlever = env
    reload_store(store, "yesterday")
    write_update(updates, SECOND, records=[{"id": uri(4)}])
    assert run(store, updates) == 0
    assert "baseline 'yesterday' is not an update label" in capsys.readouterr().err
    assert read_lmdb(overlay)[1]["baseline"] is None


def test_no_main_store_applies_everything_with_a_warning(env, capsys):
    import shutil

    tmp, updates, store, overlay, qlever = env
    shutil.rmtree(store)
    write_update(updates, FIRST, records=[{"id": uri(4)}], deletes=[uri(1)])
    assert run(store, updates) == 0
    err = capsys.readouterr().err
    assert "no record store there" in err and "every update is applied" in err
    data, about = read_lmdb(overlay)
    assert about["baseline"] is None and about["applied"] == [FIRST]
    assert data[key(1)] == TOMBSTONE


# -- serving while it is patched -----------------------------------------------------------


def in_another_process(code, *args):
    """`code` run by another Python, as apply_update runs beside the server."""
    subprocess.run([sys.executable, "-c", code, *map(str, args)], check=True)


APPLY = ("import sys\nfrom qleverlux.apply_update import main\n"
         "sys.exit(main(['--from', sys.argv[1], '--lmdb', sys.argv[2], '--no-qlever']))\n")


@pytest.fixture
def clock(monkeypatch):
    """The watchers' clock, moved by hand."""
    from qleverlux.clients import overlay

    now = [1000.0]
    monkeypatch.setattr(overlay.time, "monotonic", lambda: now[0])
    return now


def test_the_store_is_opened_as_before_and_the_overlay_with_locking(env):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    cache = lmdb_cache(store)
    cache.connect()
    try:
        assert cache.env.flags()["lock"] is False
        assert cache.overlay.flags()["lock"] is True and cache.overlay.flags()["readonly"] is True
        assert cache.baseline == "2026-11-30-000000"
    finally:
        cache.close()


def test_a_store_without_an_overlay_is_read_as_it_always_was(env):
    tmp, updates, store, overlay, qlever = env
    cache = lmdb_cache(store)
    cache.connect()
    try:
        assert cache.overlay is None
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=2)))) == {"id": uri(2), "v": "two"}
    finally:
        cache.close()
    assert not overlay.exists()


def test_an_overlay_made_after_the_server_started_is_picked_up(env, clock, capsys):
    tmp, updates, store, overlay, qlever = env
    write_update(updates, SECOND, records=[{"id": uri(1), "v": "one, changed"}], deletes=[uri(2)])
    cache = lmdb_cache(store)
    cache.connect()
    try:
        assert cache.overlay is None
        in_another_process(APPLY, updates, store)
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=1))))["v"] == "one"   # not looked yet
        clock[0] += 1
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=1))))["v"] == "one, changed"
        assert cache.get_bytes(str(uuid.UUID(int=2))) is None
        # --no-qlever: the lmdb side alone counts as applied to the records
        assert (f"LMDB overlay {overlay}: baseline 2026-11-30-000000, 1 update(s) applied "
                f"(last {SECOND}), 1 record(s), 1 tombstone(s)") in capsys.readouterr().out

        # dropped and made again (a stale one replaced): the new one is read
        write_update(updates, THIRD, deletes=[uri(1)])
        import shutil

        shutil.rmtree(overlay)
        clock[0] += 1
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=1))))["v"] == "one"
        in_another_process(APPLY, updates, store)
        clock[0] += 1
        assert cache.get_bytes(str(uuid.UUID(int=1))) is None
    finally:
        cache.close()


def test_a_reader_follows_a_writer_that_grows_the_overlay(env, clock):
    """The writer in another process, as apply_update is: the server's mapping is the overlay as
    it was when opened, and LMDB says MAP_RESIZED once a write grows it past that."""
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    cache = lmdb_cache(store)
    cache.connect()
    try:
        before = cache.overlay.info()["map_size"]
        grow = (
            "import os, sys, uuid, zlib\n"
            "from qleverlux.apply_update import Overlay\n"
            "o = Overlay(sys.argv[1], write=True)\n"
            "with o.env.begin(write=True, db=o.data) as txn:\n"
            "    for n in range(100, 100 + 6000):\n"
            "        txn.put(uuid.UUID(int=n).bytes, zlib.compress(os.urandom(3000)))\n"
            "o.close()\n")
        in_another_process(grow, overlay)
        assert os.path.getsize(overlay / "data.mdb") > before          # grown past the mapping
        # the watcher has not looked again (the clock stands still): the same env, remapped
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=9)))) == {"id": uri(9), "v": "old"}
        assert cache.get_bytes(str(uuid.UUID(int=6099))) is not None
        assert cache.overlay.info()["map_size"] > before
    finally:
        cache.close()


def test_the_server_does_not_read_a_stale_overlay(env, capsys):
    tmp, updates, store, overlay, qlever = env
    two_updates(updates, store, qlever)
    reload_store(store, "2026-12-20-235959")
    cache = lmdb_cache(store)
    cache.connect()
    try:
        assert cache.overlay is None
        assert cache.get_bytes(str(uuid.UUID(int=9))) is None
    finally:
        cache.close()
    assert "is stale" in capsys.readouterr().out


def test_the_watcher_sees_the_overlay_change_at_most_once_a_second(tmp_path):
    from qleverlux.clients.overlay import OverlayWatcher, overlay_path, watched_file

    assert overlay_path(str(tmp_path / "records.lmdb") + "/") == str(tmp_path / "records.lmdb.updates.lmdb")
    path = tmp_path / "records.lmdb.updates.lmdb" / "data.mdb"
    assert watched_file(str(tmp_path / "records.lmdb")) == str(path)
    now = [100.0]
    watcher = OverlayWatcher(str(path), interval=1.0, clock=lambda: now[0])
    now[0] += 5
    assert not watcher.changed()                 # not there, and still not

    path.parent.mkdir()
    path.write_bytes(b"x")
    now[0] += 0.5
    assert not watcher.changed()                 # looked less than a second ago
    now[0] += 0.6
    assert watcher.changed()                     # appeared
    now[0] += 2
    assert not watcher.changed()                 # once for each change

    path.write_bytes(b"xy")                      # a commit
    now[0] += 2
    assert watcher.changed()
    path.unlink()
    now[0] += 2
    assert watcher.changed()                     # gone is a change too


def test_the_qlever_client_clears_its_cache_when_the_overlay_changes(tmp_path, monkeypatch, clock, capsys):
    import asyncio
    from types import SimpleNamespace

    from qleverlux.clients.qlever import QLeverClient
    from qleverlux.settings import load_settings

    monkeypatch.chdir(tmp_path)
    for var in [v for v in os.environ if v.startswith("QLMT_")]:
        monkeypatch.delenv(var)

    class Http:
        def __init__(self):
            self.sent = []

        async def post(self, endpoint, data, headers):
            self.sent.append(data["query"])
            return SimpleNamespace(status_code=200, text='{"head":{"vars":[]},"results":{"bindings":[]}}')

    base = load_settings([])
    assert QLeverClient(base)._updates is None   # no record store: nothing watched

    settings = base.model_copy(update={"lmdb_path": str(tmp_path / "records.lmdb"),
                                       "use_lmdb_data_cache": True})
    data_mdb = tmp_path / "records.lmdb.updates.lmdb" / "data.mdb"

    async def go():
        qlever = QLeverClient(settings)
        qlever.client = http = Http()
        await qlever.query("SELECT 1 {}")
        clock[0] += 5
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 1               # cached
        data_mdb.parent.mkdir()
        data_mdb.write_bytes(b"committed")
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 1               # not looked at again within the second
        clock[0] += 1
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 2               # the update emptied the cache
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 2

    asyncio.run(go())
    assert "QLever answers cache cleared" in capsys.readouterr().out


def test_a_late_manifest_is_warned_about_not_applied(env, capsys):
    """An update's manifest arriving after a newer update was applied: not applied
    (it could bring back what the newer one deleted), but said loudly."""
    tmp, updates, store, overlay, qlever = env
    write_update(updates, THIRD, records=[{"id": uri(5), "v": "five"}],
                 operations=["INSERT DATA { <c> <d> <e> }"])
    assert run(store, updates) == 0
    capsys.readouterr()
    write_update(updates, SECOND, records=[{"id": uri(66), "v": "late"}],
                 operations=["INSERT DATA { <f> <g> <h> }"])
    assert run(store, updates) == 0
    out = capsys.readouterr().out
    assert f"WARNING: 1 update(s) after the baseline were never applied" in out
    assert SECOND in out and "delete the overlay" in out
    assert served(store, 66, 5) == [None, served(store, 5)[0]] and served(store, 5) != [None]
