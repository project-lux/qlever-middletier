"""``python -m qleverlux.apply_update``: the pipeline's incremental updates applied to the LMDB
record store and to QLever, from a directory of made-up update files and a fake QLever."""

import gzip
import json
import os
import uuid
import zlib

import lmdb
import pytest

from qleverlux import apply_update
from qleverlux.apply_update import SEPARATOR, main, requests_of

DATA = "https://lux.collections.yale.edu/data/"
PREFIX = "PREFIX lux: <https://lux.collections.yale.edu/ns/>\n"


def uri(n, cls="person"):
    return f"{DATA}{cls}/{uuid.UUID(int=n)}"


def key(n):
    return uuid.UUID(int=n).bytes


def make_store(path, records, baseline=None):
    """A store as the pipeline's distribution.py builds one: data, index, meta (with the
    label of the full build it came from, `baseline`, when given)."""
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


def read_store(path):
    env = lmdb.open(str(path), max_dbs=3, readonly=True, lock=False)
    db = env.open_db(b"data", create=False)
    with env.begin(db=db) as txn:
        out = {k: zlib.decompress(v) for k, v in txn.cursor()}
    env.close()
    return out


def write_update(directory, label, records=(), deletes=(), operations=(), manifest=True, sizes=None):
    """One update's files as ``lux update`` writes them; returns the record lines."""
    stem = directory / f"update_{label}"
    lines = [json.dumps(r, separators=(",", ":")).encode() for r in records]
    files = {}
    with gzip.open(f"{stem}_records.jsonl.gz", "wb") as fh:
        fh.write(b"".join(line + b"\n" for line in lines))
    files["records"] = f"update_{label}_records.jsonl.gz"
    (directory / f"update_{label}_deletes.txt").write_text("".join(u + "\n" for u in deletes))
    files["deletes"] = f"update_{label}_deletes.txt"
    (directory / f"update_{label}.ru").write_text(SEPARATOR.join(PREFIX + op for op in operations) + "\n")
    files["discovery"] = f"update_{label}.ru"
    # the pipeline's own: never read here
    (directory / f"update_{label}_refs.ru").write_text("not for the middle tier")
    files["refs"] = f"update_{label}_refs.ru"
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
    make_store(store, {1: {"id": uri(1), "v": "one"}, 2: {"id": uri(2), "v": "two"},
                       3: {"id": uri(3), "v": "three"}})
    state = tmp_path / "records.lmdb.applied.json"
    return tmp_path, updates, store, state, qlever


def run(store, updates, *extra):
    return main(["--from", str(updates), "--lmdb", str(store), "--endpoint", "http://qlever/sparql", *extra])


def two_updates(updates, state):
    """An update already applied, and two newer ones."""
    write_update(updates, "2026-12-01-000000", records=[{"id": uri(9), "v": "old"}], operations=["INSERT DATA { <a> <b> <c> }"])
    state.write_text(json.dumps({"applied": ["2026-12-01-000000"], "last": "2026-12-01-000000"}))
    first = write_update(updates, "2026-12-20-120000",
                         records=[{"id": uri(1), "v": "one, changed"}, {"id": uri(4), "v": "four"}],
                         deletes=[uri(2), uri(77)],
                         operations=["DELETE WHERE { <x1> ?p ?o }", "INSERT DATA { <x1> <p> \"a ; b\" }"])
    second = write_update(updates, "2026-12-21-090000",
                          records=[{"id": uri(4), "v": "four again"}],
                          deletes=[uri(3)],
                          operations=["DELETE WHERE { <x2> ?p ?o }"])
    return first, second


def test_applies_newer_updates_in_order(env):
    tmp, updates, store, state, qlever = env
    first, second = two_updates(updates, state)

    assert run(store, updates) == 0

    held = read_store(store)
    assert held[key(1)] == first[0]                   # replaced: the line as it is
    assert held[key(4)] == second[0]                  # the later update wins
    assert key(2) not in held and key(3) not in held  # deleted
    assert key(9) not in held                         # the applied update is not applied again
    assert qlever.operations() == [PREFIX + "DELETE WHERE { <x1> ?p ?o }",
                                   PREFIX + 'INSERT DATA { <x1> <p> "a ; b" }',
                                   PREFIX + "DELETE WHERE { <x2> ?p ?o }"]
    assert qlever.params[0] == {"access-token": "secret"}
    assert qlever.headers[0]["Content-Type"] == "application/sparql-update"
    saved = json.loads(state.read_text())
    assert saved["applied"] == ["2026-12-01-000000", "2026-12-20-120000", "2026-12-21-090000"]
    assert saved["last"] == "2026-12-21-090000"

    # a second run has nothing to do
    qlever.bodies.clear()
    assert run(store, updates) == 0
    assert qlever.bodies == []


def test_upserted_values_use_the_stores_level_and_index_is_left(env):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    assert run(store, updates) == 0
    e = lmdb.open(str(store), max_dbs=3, readonly=True, lock=False)
    data, index_db = e.open_db(b"data", create=False), e.open_db(b"index", create=False)
    with e.begin() as txn:
        value = txn.get(key(4), db=data)
        index = txn.get(b"Person", db=index_db)
    e.close()
    assert value == zlib.compress(zlib.decompress(value), 1)
    assert index == key(1) + key(2) + key(3)          # stale until the next full build


def test_dry_run_changes_nothing(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    before, saved = read_store(store), state.read_text()

    assert run(store, updates, "--dry-run") == 0

    assert read_store(store) == before
    assert state.read_text() == saved
    assert qlever.bodies == []
    out = capsys.readouterr().out
    assert "2 records to put, 2 keys to delete (1 replacing a record, 1 not there)" in out
    assert "2 update operations in 1 requests" in out


def test_qlever_failure_leaves_the_update_unapplied(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    qlever.fail_on = "<x1>"

    assert run(store, updates) == 1

    saved = json.loads(state.read_text())
    assert saved["applied"] == ["2026-12-01-000000"]
    held = read_store(store)
    assert key(4) in held                 # step 1 done: records first
    assert key(2) in held                 # step 3 not: the deletes wait for QLever
    assert all("<x2>" not in body for body in qlever.bodies)   # the next update is not started
    assert "FAILED" in capsys.readouterr().err

    # a rerun once QLever takes it applies both
    qlever.fail_on = None
    assert run(store, updates) == 0
    assert json.loads(state.read_text())["last"] == "2026-12-21-090000"
    assert key(2) not in read_store(store)


def test_update_without_manifest_is_skipped(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    write_update(updates, "2026-12-22-000000", records=[{"id": uri(5)}], operations=["INSERT DATA { <y> <p> <q> }"],
                 manifest=False)

    assert run(store, updates) == 0

    assert key(5) not in read_store(store)
    assert "2026-12-22-000000" not in json.loads(state.read_text())["applied"]
    assert "2026-12-22-000000: no manifest yet" in capsys.readouterr().out
    assert run(store, updates, "--list") == 0
    assert "2026-12-22-000000  incomplete (no manifest yet)" in capsys.readouterr().out


def test_size_mismatch_is_refused(env, capsys):
    tmp, updates, store, state, qlever = env
    write_update(updates, "2026-12-20-120000", records=[{"id": uri(4)}], sizes={"records": 1})
    assert run(store, updates) == 1
    assert "its manifest says" in capsys.readouterr().err
    assert key(4) not in read_store(store)
    assert not state.exists()


def test_label_applies_one_only_in_order(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)

    assert run(store, updates, "--label", "2026-12-21-090000") == 1
    assert "apply 2026-12-20-120000 first" in capsys.readouterr().err

    assert run(store, updates, "--label", "2026-12-20-120000") == 0
    saved = json.loads(state.read_text())
    assert saved["last"] == "2026-12-20-120000"
    assert key(3) in read_store(store)    # the second update is not applied


def test_one_side_at_a_time(env):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)

    assert run(store, updates, "--no-qlever") == 0
    assert qlever.bodies == []
    saved = json.loads(state.read_text())
    assert saved["applied"] == ["2026-12-01-000000"]
    assert saved["partial"] == {"2026-12-20-120000": ["lmdb"], "2026-12-21-090000": ["lmdb"]}
    assert key(3) not in read_store(store)

    # the full run then only sends QLever its part, without fetching the records again
    os.remove(updates / "update_2026-12-20-120000_records.jsonl.gz")
    assert run(store, updates) == 0
    assert len(qlever.operations()) == 3
    saved = json.loads(state.read_text())
    assert saved["last"] == "2026-12-21-090000" and "partial" not in saved


def test_baseline_skips_what_a_full_load_holds(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    state.unlink()

    assert run(store, updates, "--baseline", "2026-12-20-235959") == 0
    assert run(store, updates, "--list") == 0
    out = capsys.readouterr().out
    assert "2026-12-01-000000  skipped" in out and "2026-12-20-120000  skipped" in out
    assert "2026-12-21-090000  pending" in out

    assert run(store, updates) == 0
    assert [op.split("\n")[-1] for op in qlever.operations()] == ["DELETE WHERE { <x2> ?p ?o }"]
    assert key(9) not in read_store(store)


def test_requests_are_capped_and_keep_order():
    ops = ["a" * 10, "b" * 10, "c" * 30, "d" * 5]
    assert requests_of(ops, max_bytes=25) == ["a" * 10 + SEPARATOR + "b" * 10, "c" * 30, "d" * 5]
    assert requests_of(ops) == [SEPARATOR.join(ops)]


def test_needs_the_token(env, monkeypatch, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    monkeypatch.delenv("QLEVER_ACCESS_TOKEN")
    assert run(store, updates) == 1
    assert "QLEVER_ACCESS_TOKEN" in capsys.readouterr().err
    assert run(store, updates, "--no-qlever") == 0


def test_from_s3(env, monkeypatch):
    """The S3 path, against a stand-in for boto3 serving the same directory."""
    import io
    import shutil
    import sys
    import types

    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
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
    assert json.loads(state.read_text())["last"] == "2026-12-21-090000"
    assert sorted(os.listdir(work)) == sorted(  # what was fetched: never refs
        f"update_{label}{suffix}" for label in ("2026-12-20-120000", "2026-12-21-090000")
        for suffix in ("_records.jsonl.gz", "_deletes.txt", ".ru"))


# -- the baseline from the store's meta ---------------------------------------------------


def reload_store(store, baseline):
    """The store replaced by a full load's, made at `baseline`."""
    import shutil

    shutil.rmtree(store)
    make_store(store, {1: {"id": uri(1), "v": "one"}, 2: {"id": uri(2), "v": "two"},
                       3: {"id": uri(3), "v": "three"}}, baseline=baseline)


def test_the_first_run_after_a_full_load_takes_the_baseline_from_the_store(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    state.unlink()
    reload_store(store, "2026-12-20-235959")

    # --list says what it would take, and changes nothing
    assert run(store, updates, "--list") == 0
    out = capsys.readouterr().out
    assert "baseline 2026-12-20-235959 from store meta, not yet recorded" in out
    assert "2026-12-01-000000  skipped" in out and "2026-12-20-120000  skipped" in out
    assert "2026-12-21-090000  pending" in out
    assert not state.exists()

    assert run(store, updates) == 0             # no flags
    assert "baseline 2026-12-20-235959 from store meta" in capsys.readouterr().out
    assert [op.split("\n")[-1] for op in qlever.operations()] == ["DELETE WHERE { <x2> ?p ?o }"]
    held = read_store(store)
    assert key(9) not in held and key(1) in held and key(2) in held   # older updates not applied
    assert key(3) not in held                                          # the newer one is
    saved = json.loads(state.read_text())
    assert saved["baseline"] == "2026-12-20-235959" and saved["baseline_from"] == "store meta"
    assert saved["last"] == "2026-12-21-090000"

    assert run(store, updates, "--list") == 0
    assert "(last 2026-12-21-090000; baseline 2026-12-20-235959 from store meta)" in capsys.readouterr().out


def test_a_newer_full_load_forgets_what_was_applied_to_the_store_it_replaced(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    reload_store(store, "2026-11-30-000000")
    assert run(store, updates) == 0
    assert json.loads(state.read_text())["last"] == "2026-12-21-090000"

    # a full load made at 2026-12-20-235959: what came before it is in the new store, the
    # update after it was applied only to the old one, so it is applied again
    reload_store(store, "2026-12-20-235959")
    qlever.bodies.clear()
    assert run(store, updates) == 0
    out = capsys.readouterr().out
    assert "1 update(s) after it that were applied to what the full load replaced are applied again: 2026-12-21-090000" in out
    assert [op.split("\n")[-1] for op in qlever.operations()] == ["DELETE WHERE { <x2> ?p ?o }"]
    assert key(3) not in read_store(store)
    saved = json.loads(state.read_text())
    assert saved["baseline"] == "2026-12-20-235959" and saved["last"] == "2026-12-21-090000"


def test_a_state_newer_than_the_meta_is_kept(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    reload_store(store, "2026-11-30-000000")
    state.write_text(json.dumps({"applied": [], "last": "2026-12-20-235959",
                                 "baseline": "2026-12-20-235959", "baseline_from": "--baseline"}))

    assert run(store, updates) == 0

    assert "from store meta" not in capsys.readouterr().out
    saved = json.loads(state.read_text())
    assert saved["baseline"] == "2026-12-20-235959" and saved["baseline_from"] == "--baseline"
    assert saved["applied"] == ["2026-12-21-090000"]
    assert [op.split("\n")[-1] for op in qlever.operations()] == ["DELETE WHERE { <x2> ?p ?o }"]


def test_baseline_by_hand_wins_when_newer_and_is_refused_when_older(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    state.unlink()
    reload_store(store, "2026-12-10-000000")

    assert run(store, updates, "--baseline", "2026-12-05-000000") == 1
    assert "older than the store's own, 2026-12-10-000000" in capsys.readouterr().err

    assert run(store, updates, "--baseline", "2026-12-20-235959") == 0
    assert qlever.bodies == []                   # --baseline applies nothing
    saved = json.loads(state.read_text())
    assert saved["baseline"] == "2026-12-20-235959" and saved["baseline_from"] == "--baseline"
    assert run(store, updates, "--list") == 0
    out = capsys.readouterr().out
    assert "baseline 2026-12-20-235959 from --baseline" in out
    assert "2026-12-20-120000  skipped" in out and "2026-12-21-090000  pending" in out


def test_a_meta_baseline_that_is_not_a_label_is_ignored(env, capsys):
    tmp, updates, store, state, qlever = env
    two_updates(updates, state)
    reload_store(store, "yesterday")
    assert run(store, updates) == 0
    assert "baseline 'yesterday' is not an update label" in capsys.readouterr().err
    assert "baseline" not in json.loads(state.read_text())


# -- serving while it is patched -----------------------------------------------------------


def test_the_cache_watcher_sees_the_state_file_change_at_most_once_a_second(tmp_path):
    from qleverlux.clients.update_state import StateWatcher, state_path

    assert state_path(str(tmp_path / "records.lmdb") + "/") == str(tmp_path / "records.lmdb.applied.json")
    path = tmp_path / "records.lmdb.applied.json"
    now = [100.0]
    watcher = StateWatcher(str(path), interval=1.0, clock=lambda: now[0])
    now[0] += 5
    assert not watcher.changed()                 # not there, and still not

    path.write_text("{}")
    now[0] += 0.5
    assert not watcher.changed()                 # looked less than a second ago
    now[0] += 0.6
    assert watcher.changed()                     # appeared
    now[0] += 2
    assert not watcher.changed()                 # once for each change

    tmp = tmp_path / "next"                      # apply_update writes it by rename
    tmp.write_text("{}")
    os.replace(tmp, path)
    now[0] += 2
    assert watcher.changed()
    path.unlink()
    now[0] += 2
    assert watcher.changed()                     # gone is a change too


def test_the_qlever_client_clears_its_cache_when_an_update_is_applied(tmp_path, monkeypatch, capsys):
    import asyncio
    from types import SimpleNamespace

    from qleverlux.clients import update_state
    from qleverlux.clients.qlever import QLeverClient
    from qleverlux.settings import load_settings

    monkeypatch.chdir(tmp_path)
    for var in [v for v in os.environ if v.startswith("QLMT_")]:
        monkeypatch.delenv(var)
    now = [0.0]
    monkeypatch.setattr(update_state.time, "monotonic", lambda: now[0])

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
    state = tmp_path / "records.lmdb.applied.json"

    async def go():
        qlever = QLeverClient(settings)
        qlever.client = http = Http()
        await qlever.query("SELECT 1 {}")
        now[0] += 5
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 1               # cached
        state.write_text('{"applied": ["2026-12-21-090000"]}')
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 1               # not looked at again within the second
        now[0] += 1
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 2               # the update emptied the cache
        await qlever.query("SELECT 1 {}")
        assert len(http.sent) == 2

    asyncio.run(go())
    assert "QLever answers cache cleared" in capsys.readouterr().out


def lmdb_cache(path, workers=4):
    from types import SimpleNamespace

    from qleverlux.clients.lmdb_store import LmdbCache

    return LmdbCache(SimpleNamespace(lmdb_path=str(path), use_lmdb_data_cache=True, workers=workers,
                                     worker_processes=1, lmdb_key_format="uuid", lmdb_json_path=""))


def test_the_server_opens_the_store_taking_part_in_its_locking(env):
    from qleverlux.clients.lmdb_store import max_readers

    tmp, updates, store, state, qlever = env
    assert max_readers(4) == 126 and max_readers(32) == 256
    cache = lmdb_cache(store, workers=32)
    cache.connect()
    try:
        assert cache.locked is True
        assert cache.env.flags()["lock"] is True
        assert cache.env.max_readers() == 256
        assert (store / "lock.mdb").exists()
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=1)))) == {"id": uri(1), "v": "one"}
    finally:
        cache.close()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions to apply")
def test_a_store_that_cannot_be_locked_is_served_without_locking(env, capsys):
    tmp, updates, store, state, qlever = env
    (store / "lock.mdb").unlink(missing_ok=True)
    os.chmod(store, 0o555)                       # a read-only directory and no lock.mdb
    cache = lmdb_cache(store)
    try:
        cache.connect()
        assert cache.locked is False
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=2)))) == {"id": uri(2), "v": "two"}
    finally:
        cache.close()
        os.chmod(store, 0o755)
    out = capsys.readouterr().out
    assert "cannot be opened with locking" in out and "lock.mdb writable" in out


def test_a_reader_follows_a_writer_that_grows_the_store(env):
    """The writer in another process, as apply_update is: the server's mapping is the store as it
    was when opened, and LMDB says MAP_RESIZED once a write grows it past that."""
    import subprocess
    import sys

    tmp, updates, store, state, qlever = env
    cache = lmdb_cache(store)
    cache.connect()
    try:
        before = cache.env.info()["map_size"]
        grow = (
            "import os, sys, uuid, zlib\n"
            "from qleverlux.apply_update import Store\n"
            "from qleverlux.clients.lmdb_store import max_readers\n"
            "s = Store(sys.argv[1], readers=max_readers(4))\n"
            "with s.env.begin(write=True, db=s.data) as txn:\n"
            "    for n in range(100, 100 + 6000):\n"
            "        txn.put(uuid.UUID(int=n).bytes, zlib.compress(os.urandom(3000)))\n"
            "s.close()\n")
        subprocess.run([sys.executable, "-c", grow, str(store)], check=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        assert os.path.getsize(store / "data.mdb") > before          # grown past the mapping
        assert json.loads(cache.get_bytes(str(uuid.UUID(int=3)))) == {"id": uri(3), "v": "three"}
        assert cache.get_bytes(str(uuid.UUID(int=6099))) is not None
        assert cache.env.info()["map_size"] > before
    finally:
        cache.close()
