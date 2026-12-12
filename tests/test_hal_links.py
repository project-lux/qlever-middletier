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
FOUND = {"results": [[3]], "total": 1}
NONE = {"results": [[0]], "total": 1}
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

    async def query(self, sparql, sheddable=True, fmt=None):
        self.asked.append(sparql)
        for fragment, answer in self.answers.items():
            if fragment in sparql:
                return dict(answer)
        # a count of nothing, or for a related-list probe no rows at all
        return {"results": [], "total": 0} if "probe" in sparql else dict(NONE)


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
