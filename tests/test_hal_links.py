"""Building a record's HAL links: what is asked of QLever, and what is not.

* A "more like this" link was decided by a similarity search through QLever and the sidecar,
  over half the time of a record's links, when it only depends on the record having a vector.
  And a record without one made the sidecar answer 400, a "failed" probe, so that record's
  links were never cached and were recomputed on every request.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import lmdb
import pytest

from qleverlux.clients.vector_index import VectorIndex
from qleverlux.presentation.uris import UriRewriter
from qleverlux.services.hal import NO_VECTOR, HalService
from qleverlux.settings import load_settings

DATA = "https://lux.collections.yale.edu/"
UUID = "00000000-0000-4000-8000-000000000001"
URI = f"{DATA}data/person/{UUID}"
FOUND = {"results": [["https://lux.collections.yale.edu/data/text/x"]], "total": 1}
NONE = {"results": [], "total": 0}  # HAL queries ask for one row: none is no link
SHED = {"results": [], "total": 0, "error": "Too many open requests", "status": 504}
NO_VECTOR_ERROR = {
    "results": [], "total": 0, "status": 400,
    "error": "Error while executing a SERVICE request to <http://127.0.0.1:8081/sparql>: SERVICE responded with "
             "HTTP status code: 400, Bad Request. First 100 bytes of the response: "
             "'{\"error\":\"no vector in the index for <https://lux.collections.yale.edu/data/person/813cab0f-6e16-481'",
}


@pytest.fixture
def settings():
    return load_settings([])


class ScriptedQLever:
    """Answers a query by the first scripted fragment it contains; NONE otherwise."""

    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    async def query(self, sparql, sheddable=True, fmt=None, priority=None):
        self.asked.append(sparql)
        for fragment, answer in self.answers.items():
            if fragment in sparql:
                return dict(answer)
        return dict(NONE)


class MemoryHalCache:
    def __init__(self):
        self.stored = {}

    def get(self, key):
        return self.stored.get(key)

    async def put(self, key, links):
        self.stored[key] = links


class Vectors:
    def __init__(self, have):
        self.have = have

    def has(self, scope, iri):
        return iri in self.have[scope] if scope in self.have else None


def catalogue():
    return SimpleNamespace(
        sparql_hal_queries={
            "agent": {
                "lux:agentMoreLikeThis": "SELECT similar SERVICE URI-HERE",
                "lux:agentWorkAbout": "SELECT about URI-HERE",
                "lux:agentRelatedPlaces": {"scope": "place", "relatedList": "relatedToAgent",
                                           "template": "related?uri={id}"},
            }
        },
        hal_related_list_tests={"place": {"relatedToAgent": ["ASK probe1 V_TARGET_URI", "ASK probe2 V_TARGET_URI"]}},
        hal_queries={
            "lux:agentMoreLikeThis": {"queryName": "agentsMoreLikeThis", "template": "search/agent?q={q}", "scope": "agent"},
            "lux:agentWorkAbout": {"queryName": "worksAboutAgent", "template": "search/work?q={q}", "scope": "agent"},
        },
        queries={
            "agentsMoreLikeThis": {"_scope": "agent", "similarRecords": {"id": "URI-HERE"}},
            "worksAboutAgent": {"_scope": "work", "aboutAgent": {"id": "URI-HERE"}},
        },
    )


def service(settings, answers, vectors=None, **extra):
    qlever, cache = ScriptedQLever(answers), MemoryHalCache()
    uris = UriRewriter(settings.data_uri, settings.mt_uri, settings.record_path)
    return HalService(settings, catalogue(), qlever, cache, uris, vectors=vectors, **extra), qlever, cache


def links(hal):
    return asyncio.run(hal.links("person", UUID))


# -- more like this ----------------------------------------------------------


def test_only_a_query_that_is_just_similar_records_of_this_record_is_a_vector_link(settings):
    hal, _, _ = service(settings, {})
    assert hal.vector_links == {"lux:agentMoreLikeThis": "agent"}


def test_more_like_this_is_decided_by_the_vector_store_without_asking_qlever(settings):
    hal, qlever, cache = service(settings, {"about": FOUND}, Vectors({"agent": {URI: True}}))
    assert list(links(hal)) == ["lux:agentMoreLikeThis", "lux:agentWorkAbout"]
    assert not [q for q in qlever.asked if "similar" in q]
    assert UUID in cache.stored


def test_a_record_without_a_vector_has_no_such_link_and_its_links_are_cached(settings):
    hal, qlever, cache = service(settings, {"about": FOUND}, Vectors({"agent": {}}))
    assert list(links(hal)) == ["lux:agentWorkAbout"]
    assert not [q for q in qlever.asked if "similar" in q]
    assert UUID in cache.stored


def test_the_link_is_the_one_a_count_through_qlever_gives(settings):
    asked, _, _ = service(settings, {"similar": FOUND, "about": FOUND})
    looked_up, _, _ = service(settings, {"about": FOUND}, Vectors({"agent": {URI: True}}))
    assert links(asked) == links(looked_up)


@pytest.mark.parametrize("why, vectors, changed", [
    ("no store configured", None, {}),
    ("the store has no such scope", Vectors({"place": {}}), {}),
    ("a cosine floor can leave a record with a vector no neighbours", Vectors({"agent": {URI: True}}), {"vector_min_score": 0.6}),
    ("so can a gap from the best hit", Vectors({"agent": {URI: True}}), {"vector_max_gap": 0.1}),
])
def test_qlever_is_still_asked_when_the_store_cannot_say(settings, why, vectors, changed):
    hal, qlever, _ = service(settings.model_copy(update=changed), {"similar": FOUND}, vectors)
    assert "lux:agentMoreLikeThis" in links(hal), why
    assert [q for q in qlever.asked if "similar" in q], why


def test_the_sidecar_refusing_a_seed_with_no_vector_is_an_answer_not_a_failure(settings):
    """Without a store to read: the 400 says nothing is similar, so the links are complete."""
    hal, _, cache = service(settings, {"similar": NO_VECTOR_ERROR, "about": FOUND})
    assert list(links(hal)) == ["lux:agentWorkAbout"]
    assert UUID in cache.stored
    hal, _, cache = service(settings, {"similar": SHED, "about": FOUND})
    assert list(links(hal)) == ["lux:agentWorkAbout"]
    assert cache.stored == {}  # any other failure is still unknown


def test_the_sidecar_still_words_its_refusal_that_way():
    source = (Path(__file__).resolve().parent.parent / "sparql_service" / "app.py").read_text()
    assert f'f"{NO_VECTOR} ' in source


# -- the vector store's IRI table ---------------------------------------------


def vector_store(path, scopes):
    env = lmdb.open(str(path), max_dbs=64, subdir=True)
    for scope, iris in scopes.items():
        meta = env.open_db(f"{scope}.meta".encode())
        table = env.open_db(f"{scope}.iri_to_id".encode())
        with env.begin(write=True) as txn:
            txn.put(b"meta", f'{{"count": {len(iris)}}}'.encode(), db=meta)
            for n, iri in enumerate(iris):
                txn.put(iri.encode(), n.to_bytes(8, "big"), db=table)
    env.close()


def test_the_vector_index_reads_which_records_have_a_vector(tmp_path):
    vector_store(tmp_path / "v.lmdb", {"agent": [URI], "place": []})
    index = VectorIndex(SimpleNamespace(vector_store=str(tmp_path / "v.lmdb")))
    index.connect()
    assert index.has("agent", URI) is True
    assert index.has("agent", URI + "x") is False
    assert index.has("place", URI) is False
    assert index.has("concept", URI) is None  # not a scope the store has: it cannot say
    index.close()
    assert index.has("agent", URI) is None


def test_the_identity_changes_when_the_store_is_rebuilt(tmp_path):
    def identity(name, iris):
        vector_store(tmp_path / name, {"agent": iris})
        index = VectorIndex(SimpleNamespace(vector_store=str(tmp_path / name)))
        index.connect()
        index.close()
        return index.identity

    assert identity("a", [URI]) == identity("b", [URI]) != identity("c", [URI, URI + "2"])


def test_no_store_or_an_unreadable_one_leaves_the_question_to_qlever(tmp_path, capsys):
    for path in ("", str(tmp_path / "missing.lmdb")):
        index = VectorIndex(SimpleNamespace(vector_store=path))
        index.connect()
        assert index.has("agent", URI) is None
    assert "could not be read" in capsys.readouterr().out


# -- the bitmap store ---------------------------------------------------------
#
# A record's links were a JSON file each: 4.6 KB on disk, 44 million of them for full LUX,
# written in place. What QLever was asked is only which relations have results - a bit each.

from qleverlux.clients.hal_store import HalStore, record_key  # noqa: E402

RELATIONS = ["lux:agentMoreLikeThis", "lux:agentRelatedPlaces", "lux:agentWorkAbout"]


def store_at(path):
    store = HalStore(SimpleNamespace(hal_store=str(path)))
    store.open()
    return store


class Index:
    """A QLever that says what index it holds, and may not be up yet."""

    def __init__(self, answers, triples=10, up=True):
        self.scripted = ScriptedQLever(answers)
        self.triples, self.up, self.asked = triples, up, self.scripted.asked

    async def index_identity(self):
        if not self.up:
            raise ConnectionError("QLever is not up")
        return {"git-hash-index": "abc", "num-triples-normal": self.triples}

    async def query(self, sparql, sheddable=True, fmt=None, priority=None):
        return await self.scripted.query(sparql, sheddable, fmt)


def stored_service(settings, path, answers, vectors=None, **index):
    qlever, cache = Index(answers, **index), MemoryHalCache()
    uris = UriRewriter(settings.data_uri, settings.mt_uri, settings.record_path)
    store = store_at(path)
    return HalService(settings, catalogue(), qlever, cache, uris, vectors=vectors, store=store), qlever, cache, store


def test_a_uuid_is_keyed_by_its_bytes_and_anything_else_by_its_text():
    assert record_key(UUID) == bytes.fromhex(UUID.replace("-", "")) and len(record_key(UUID)) == 16
    assert record_key("Q90-place") == b"Q90-place"


def test_links_come_back_from_the_store_as_they_were_computed(settings, tmp_path):
    async def run():
        hal, qlever, cache, store = stored_service(settings, tmp_path / "hal", {"about": FOUND, "probe2": FOUND})
        computed = await hal.links("person", UUID)
        asked = len(qlever.asked)
        pending = await hal.links("person", UUID)      # still waiting to be written
        await store.flush()
        written = await hal.links("person", UUID)      # read from LMDB
        assert len(qlever.asked) == asked and asked > 0
        assert cache.stored == {}                      # the JSON cache is not used beside it
        assert store.count() == 1
        await store.aclose()
        return computed, pending, written

    computed, pending, written = asyncio.run(run())
    assert list(computed) == ["lux:agentWorkAbout", "lux:agentRelatedPlaces"]
    assert computed == pending == written
    assert list(written) == list(computed)  # in the catalogue's order, as computed


def test_a_record_with_no_links_is_known_to_have_none(settings, tmp_path):
    async def run():
        hal, qlever, _, store = stored_service(settings, tmp_path / "hal", {})
        assert await hal.links("person", UUID) == {}
        await store.flush()
        asked = len(qlever.asked)
        assert await hal.links("person", UUID) == {}
        assert len(qlever.asked) == asked
        await store.aclose()

    asyncio.run(run())


def test_links_a_probe_failed_for_are_not_stored(settings, tmp_path):
    async def run():
        hal, _, _, store = stored_service(settings, tmp_path / "hal", {"about": SHED})
        await hal.links("person", UUID)
        await store.flush()
        count = store.count()
        await store.aclose()
        return count

    assert asyncio.run(run()) == 0


def test_the_store_outlives_the_process_and_is_emptied_by_a_different_index(settings, tmp_path, capsys):
    async def run(triples):
        hal, qlever, _, store = stored_service(settings, tmp_path / "hal", {"about": FOUND}, triples=triples)
        await hal.links("person", UUID)
        await store.aclose()                           # closing writes what was waiting
        return len(qlever.asked)

    assert asyncio.run(run(10)) > 0
    assert asyncio.run(run(10)) == 0                   # same index: read back, nothing asked
    assert "1 records' links kept" in capsys.readouterr().out
    assert asyncio.run(run(11)) > 0                    # reloaded data: computed again
    assert "emptied" in capsys.readouterr().out


def test_a_different_vector_store_or_hal_query_is_a_different_generation(settings):
    async def generation(have, change=None):
        uris = UriRewriter(settings.data_uri, settings.mt_uri, settings.record_path)
        vectors = SimpleNamespace(identity=have, has=lambda scope, iri: True)
        hal = HalService(settings, catalogue(), Index({}), MemoryHalCache(), uris, vectors=vectors)
        if change:
            hal.catalogue.sparql_hal_queries["agent"]["lux:agentWorkAbout"] = change
        return await hal._generation()

    same, again, vectors, query = (asyncio.run(generation(*a)) for a in
                                   [("v1",), ("v1",), ("v2",), ("v1", "SELECT other URI-HERE")])
    assert same == again and len({same, vectors, query}) == 3


def test_a_change_of_the_deployments_own_uri_is_the_same_generation(settings):
    # a related list's entry carries its link template, which holds mt_uri; hrefs are built
    # from it when served, so serving at another host, port or scheme keeps the bits
    async def generation(template=None, related_list=None):
        uris = UriRewriter(settings.data_uri, settings.mt_uri, settings.record_path)
        hal = HalService(settings, catalogue(), Index({}), MemoryHalCache(), uris)
        entry = hal.catalogue.sparql_hal_queries["agent"]["lux:agentRelatedPlaces"]
        entry["template"] = template or entry["template"]
        entry["relatedList"] = related_list or entry["relatedList"]
        return await hal._generation()

    same, moved, other_list = (asyncio.run(generation(*a)) for a in
                               [(), ("https://elsewhere:8443/related?uri={id}",), (None, "relatedToPlace")])
    assert same == moved != other_list


def test_nothing_is_read_or_kept_until_qlever_says_what_index_it_holds(settings, tmp_path, monkeypatch):
    """Bits from another index would be wrong links; so would keeping bits whose index is unknown."""
    async def run():
        hal, qlever, cache, store = stored_service(settings, tmp_path / "hal", {"about": FOUND}, up=False)
        first = await hal.links("person", UUID)
        assert not store.ready and store.pending == {} and cache.stored == {}
        qlever.up = True
        assert await hal.ready_store() is None         # not asked again straight away
        monkeypatch.setattr("qleverlux.services.hal.STORE_RETRY_SECONDS", 0)
        assert await hal.links("person", UUID) == first
        assert store.ready and len(store.pending) == 1
        await store.aclose()

    asyncio.run(run())


def test_a_batch_is_written_on_its_own_after_the_interval_or_when_it_is_full(settings, tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr("qleverlux.clients.hal_store.INTERVAL", 0.01)
        monkeypatch.setattr("qleverlux.clients.hal_store.BATCH", 3)
        store = store_at(tmp_path / "hal")
        await store.prepare("g", RELATIONS)
        store.put("a", ["lux:agentWorkAbout"])
        assert store.count() == 0 and store.get("a") == {"lux:agentWorkAbout"}
        await asyncio.sleep(0.2)
        assert store.count() == 1 and store.pending == {}
        for key in ("b", "c", "d"):                    # a full batch does not wait for the timer
            store.put(key, RELATIONS)
        for _ in range(50):
            await asyncio.sleep(0.01)
            if store.count() == 4:
                break
        assert store.count() == 4 and store.get("d") == set(RELATIONS) and store.get("zzz") is None
        await store.aclose()

    asyncio.run(run())


def test_another_process_reads_what_this_one_wrote_and_writes_beside_it(tmp_path):
    """Workers share the store: LMDB's own lock is what lets each of them write."""
    import subprocess
    import sys

    async def run():
        store = store_at(tmp_path / "hal")
        await store.prepare("g", RELATIONS)
        store.put(UUID, ["lux:agentWorkAbout"])
        await store.flush()
        child = (
            "import asyncio, sys\n"
            "from types import SimpleNamespace\n"
            "from qleverlux.clients.hal_store import HalStore\n"
            "async def main():\n"
            "    s = HalStore(SimpleNamespace(hal_store=sys.argv[1])); s.open()\n"
            "    await s.prepare('g', sys.argv[3:])\n"
            "    assert s.get(sys.argv[2]) == {'lux:agentWorkAbout'}, s.get(sys.argv[2])\n"
            "    s.put('from-child', ['lux:agentMoreLikeThis']); await s.aclose()\n"
            "asyncio.run(main())\n"
        )
        done = await asyncio.to_thread(
            subprocess.run, [sys.executable, "-c", child, str(tmp_path / "hal"), UUID, *RELATIONS],
            capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert store.get("from-child") == {"lux:agentMoreLikeThis"}
        await store.aclose()

    asyncio.run(run())


def test_a_batch_for_a_generation_the_store_no_longer_has_is_dropped(tmp_path, capsys):
    async def run():
        store = store_at(tmp_path / "hal")
        await store.prepare("old", RELATIONS)
        store.put("a", RELATIONS)
        with store.env.begin(write=True) as txn:        # as another process with a new index would
            txn.put(b"generation", b"new", db=store._meta)
        await store.flush()
        assert store.count() == 0 and store.pending == {} and store.flushing == {}
        await store.aclose()

    asyncio.run(run())
    assert "not written" in capsys.readouterr().out


def test_without_a_path_there_is_no_store_and_the_json_cache_is_used(settings):
    assert not HalStore(SimpleNamespace(hal_store="")).enabled
    hal, _, cache = service(settings, {"about": FOUND}, store=HalStore(SimpleNamespace(hal_store="")))
    links(hal)
    assert hal.store is None and UUID in cache.stored


# -- several relations at once ------------------------------------------------


class SlowQLever:
    """Each query takes a moment; records how many were in flight together."""

    def __init__(self):
        self.in_flight = self.most = 0
        self.order = []

    async def query(self, sparql, sheddable=True, fmt=None, priority=None):
        self.in_flight += 1
        self.most = max(self.most, self.in_flight)
        self.order.append(sparql.split()[1])
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        return dict(FOUND)


def many_relations(n=12):
    names = [f"lux:rel{i:02}" for i in range(n)]
    return SimpleNamespace(
        sparql_hal_queries={"agent": {name: f"SELECT {name} URI-HERE" for name in names}},
        hal_related_list_tests={},
        hal_queries={name: {"queryName": "q", "template": "search?q={q}", "scope": "agent"} for name in names},
        queries={"q": {"id": "URI-HERE"}},
    ), names


@pytest.mark.parametrize("limit, most", [(1, 1), (4, 4), (50, 12)])
def test_a_records_relations_are_asked_a_few_at_a_time_and_kept_in_order(settings, limit, most):
    cat, names = many_relations()
    qlever = SlowQLever()
    uris = UriRewriter(settings.data_uri, settings.mt_uri, settings.record_path)
    hal = HalService(settings.model_copy(update={"hal_concurrency": limit}), cat, qlever, MemoryHalCache(), uris)
    found = asyncio.run(hal.links("person", UUID))
    assert qlever.most == most
    assert list(found) == names          # whatever order they answered in
    assert sorted(qlever.order) == names  # each asked once
    if limit == 1:
        assert qlever.order == names      # one after another, as before


def test_a_related_lists_probes_are_still_tried_in_order_and_stop_at_the_first_hit(settings):
    hal, qlever, _ = service(settings.model_copy(update={"hal_concurrency": 8}), {"probe1": FOUND})
    assert "lux:agentRelatedPlaces" in links(hal)
    assert [q for q in qlever.asked if "probe" in q] == [f"ASK probe1 {URI}"]


# -- asking for one row, not a count ------------------------------------------


def test_a_hal_query_asks_for_one_row_not_a_count():
    """A COUNT made QLever find every result: 449 ms against 87 ms for "items", a hub."""
    from qleverlux.query.catalogue import QueryCatalogue

    cat = QueryCatalogue(load_settings([]))
    compiled = [q for by_scope in cat.sparql_hal_queries.values() for q in by_scope.values() if isinstance(q, str)]
    assert compiled
    for sparql in compiled:
        assert "COUNT" not in sparql and "GROUP BY" not in sparql, sparql
        assert sparql.rstrip().endswith("LIMIT 1"), sparql[-200:]
        assert "SELECT ?uri" in sparql and "URI-HERE" in sparql


def test_a_row_is_a_link_and_no_row_is_none_whatever_the_row_holds(settings):
    hal, _, _ = service(settings, {"about": {"results": [[None]], "total": 1}})
    assert "lux:agentWorkAbout" in links(hal)
    hal, _, _ = service(settings, {"about": NONE})
    assert "lux:agentWorkAbout" not in links(hal)


def test_a_related_list_missing_from_the_catalogue_is_reported_once_not_per_record(settings, capsys):
    hal, _, _ = service(settings, {})
    hal.catalogue.hal_related_list_tests = {}
    for _ in range(3):
        assert "lux:agentRelatedPlaces" not in links(hal)
    assert capsys.readouterr().out.count("Missing related list for place and relatedToAgent") == 1
