"""Limits that keep one caller from taking the server down, and an overload from lasting.

* The QLever client's in-flight count once missed cancelled requests (``CancelledError`` is not an
  ``Exception``), creeping up until every sheddable query was shed; and it sent no ``timeout``, so
  QLever ran abandoned queries on to its own, longer, limit.
* HAL generation was exempt from shedding, so every uncached record pushed its 6-25 queries past
  the limit, and a probe that failed was taken for "no link" and cached for good.
* AI translation called a blocking SDK on the event loop: one request for a model that takes a
  minute stopped the process for that minute. Nor was there a cap on concurrency or input size.
* The facets ``page`` was unchecked: 0 became ``OFFSET -60``, reported as a QLever failure.
"""

import asyncio
import os
import threading
from types import SimpleNamespace

import pytest

from qleverlux.clients.qlever import QLeverClient
from qleverlux.presentation.uris import UriRewriter
from qleverlux.services.ai_translate import AiTranslateService
from qleverlux.services.hal import HalService
from qleverlux.settings import load_settings


@pytest.fixture
def settings():
    return load_settings([])


# -- QLever client -----------------------------------------------------------


class CountingHttp:
    """An httpx stand-in that answers at once, counting the queries it was sent."""

    def __init__(self):
        self.sent = []

    async def post(self, endpoint, data, headers):
        self.sent.append(data["query"])
        return SimpleNamespace(status_code=200, text='{"head":{"vars":[]},"results":{"bindings":[]}}')


def test_the_result_cache_is_as_large_as_the_settings_say(settings):
    """It was fixed at 500 by a decorator, when one search and one record's HAL links are over
    400 distinct queries: results were evicted before they could be asked for again."""
    assert settings.qlever_cache_size == 10000
    assert QLeverClient(settings)._fetch.cache_parameters()["maxsize"] == 10000

    async def run(size):
        qlever = QLeverClient(settings.model_copy(update={"qlever_cache_size": size}))
        qlever.client = http = CountingHttp()
        for q in ("SELECT 1 {}", "SELECT 2 {}", "SELECT 3 {}", "SELECT 1 {}"):
            await qlever.query(q)
        return len(http.sent)

    assert asyncio.run(run(3)) == 3  # the first is still held
    assert asyncio.run(run(2)) == 4  # evicted by the third
    assert asyncio.run(run(0)) == 4  # no cache


def test_each_client_has_its_own_cache(settings):
    async def run():
        one, two = QLeverClient(settings), QLeverClient(settings)
        one.client, two.client = CountingHttp(), CountingHttp()
        await one.query("SELECT 1 {}")
        await two.query("SELECT 1 {}")
        return len(one.client.sent), len(two.client.sent)

    assert asyncio.run(run()) == (1, 1)


def test_a_worker_process_takes_its_share_of_the_qlever_limits(settings, monkeypatch):
    """The limits protect one QLever, but each worker applied them in full: four workers sent it
    four times the open requests and connections the settings allowed."""
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)
    alone = QLeverClient(settings)
    assert (alone.max_open, alone.max_connections) == (settings.max_qlever_requests, settings.max_qlever_connections)

    monkeypatch.setenv(WORKER_PROCESSES_ENV, "4")
    worker = QLeverClient(settings)
    assert (worker.max_open, worker.max_connections) == (256 // 4, 20 // 4)

    monkeypatch.setenv(WORKER_PROCESSES_ENV, "100")  # more workers than connections: one each
    assert QLeverClient(settings).max_connections == 1
    monkeypatch.setenv(WORKER_PROCESSES_ENV, "nonsense")
    assert QLeverClient(settings).max_open == settings.max_qlever_requests


class FakeGranian:
    """Records what the server was built with, and the worker count its workers would inherit."""

    seen = {}

    def __init__(self, target, **options):
        from qleverlux.settings import WORKER_PROCESSES_ENV

        FakeGranian.seen = dict(options, target=target, env=os.environ.get(WORKER_PROCESSES_ENV))

    def serve(self):
        pass


@pytest.fixture
def granian(monkeypatch):
    granian = pytest.importorskip("granian")
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.setattr(granian, "Granian", FakeGranian)
    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)
    yield FakeGranian
    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)  # serve set it for good


def test_the_default_server_is_granian_and_tells_its_workers_how_many_they_are(settings, granian):
    from qleverlux import server

    server.serve(settings.model_copy(update={"workers": 3, "read_timeout": 7, "mtproto": "https"}))
    seen = granian.seen
    assert (seen["target"], seen["interface"], seen["workers"], seen["env"]) == ("qleverlux.app:app", "asgi", 3, "3")
    assert seen["http1_settings"].header_read_timeout == 7000
    # TLS by default, with the certificates hypercorn read, and TLS 1.2 clients still let in
    assert str(seen["ssl_cert"]) == f"files/{settings.cert_name}.pem"
    assert seen["ssl_protocol_min"] == "tls1.2"


def test_granian_serves_plain_http_when_the_middle_tier_is_configured_for_it(settings, granian):
    from qleverlux import server

    server.serve(settings.model_copy(update={"mtproto": "http"}))
    assert "ssl_cert" not in granian.seen


def test_workers_on_the_command_line_is_the_count_not_a_mode(settings, granian, monkeypatch):
    from qleverlux import server

    # it once chose hypercorn's workers, and as a setting without its value stopped argparse
    server.main(["--workers", "5"])
    assert granian.seen["workers"] == 5


def test_run_workers_tells_its_workers_how_many_they_are(settings, monkeypatch):
    pytest.importorskip("hypercorn")  # optional now that granian is the default
    import hypercorn.run

    from qleverlux import server
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)
    seen = {}
    monkeypatch.setattr(hypercorn.run, "run", lambda config: seen.update(env=os.environ.get(WORKER_PROCESSES_ENV), workers=config.workers))
    monkeypatch.setattr(server.uvloop, "install", lambda: None)
    server.run_workers(settings.model_copy(update={"workers": 3}))
    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)  # run_workers set it for good
    assert seen == {"env": "3", "workers": 3}


class HangingHttp:
    """An httpx stand-in whose POST waits until released, recording each form sent."""

    def __init__(self):
        self.forms = []
        self.release = asyncio.Event()

    async def post(self, endpoint, data, headers):
        self.forms.append(data)
        await self.release.wait()
        return SimpleNamespace(status_code=200, text='{"head":{"vars":[]},"results":{"bindings":[]}}')


def test_a_cancelled_query_does_not_leave_the_in_flight_count_raised(settings):
    async def run():
        qlever = QLeverClient(settings)
        qlever.client = HangingHttp()
        task = asyncio.ensure_future(qlever.query("SELECT ?cancelled WHERE {}"))
        for _ in range(5):
            await asyncio.sleep(0)
        assert qlever.open_requests == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        return qlever.open_requests

    assert asyncio.run(run()) == 0


def test_a_query_asks_qlever_to_stop_when_the_client_stops_waiting(settings):
    async def run():
        qlever = QLeverClient(settings)
        qlever.client = http = HangingHttp()
        http.release.set()
        res = await qlever.query("SELECT ?answered WHERE {}")
        return res, http.forms, qlever.open_requests

    res, forms, open_requests = asyncio.run(run())
    assert "error" not in res
    assert forms[0]["timeout"] == f"{settings.qlever_timeout}s"
    assert open_requests == 0


def test_results_are_asked_for_uncompressed_in_the_format_wanted(settings):
    """httpx asks for gzip/deflate/br by default and QLever obliges: it compressed every result
    and we decompressed it, on a local link, for results capped at ``send`` rows. The request
    goes through a real httpx client here, so its default header is what is being overridden.
    SPARQL JSON by default (it carries the total); TSV when asked (related lists)."""
    import httpx

    from qleverlux.clients.qlever import TSV

    seen = []

    def answer(request):
        seen.append(request.headers)
        if request.headers["accept"] == "text/tab-separated-values":
            return httpx.Response(200, text="?uri\t?n\n<http://example.org/a>\t3\n")
        return httpx.Response(200, json={"head": {"vars": ["n"]}, "results": {"bindings": [
            {"n": {"type": "literal", "datatype": "http://www.w3.org/2001/XMLSchema#int", "value": "7"}}]},
            "meta": {"query-time-ms": 2, "result-size-total": 1234}})

    async def run():
        qlever = QLeverClient(settings)
        qlever.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        try:
            return await qlever.query("SELECT ?n WHERE {}"), await qlever.query("SELECT ?uri ?n WHERE {}", fmt=TSV)
        finally:
            await qlever.client.aclose()

    as_json, as_tsv = asyncio.run(run())
    assert [h["accept-encoding"] for h in seen] == ["identity", "identity"]
    assert [h["accept"] for h in seen] == ["application/sparql-results+json", "text/tab-separated-values"]
    assert as_json == {"results": [[7]], "total": 1234, "time": "2ms", "variables": ["?n"]}
    assert as_tsv["results"] == [["http://example.org/a", 3]] and as_tsv["variables"] == ["?uri", "?n"]


def test_an_error_reported_as_json_is_an_error_in_either_format(settings):
    """QLever answers a bad query with a JSON ``exception`` and HTTP 400 even when TSV was asked for."""
    import httpx

    from qleverlux.clients.qlever import TSV

    def answer(request):
        return httpx.Response(400, json={"exception": "Invalid SPARQL query", "status": "ERROR"})

    async def run():
        qlever = QLeverClient(settings)
        qlever.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        try:
            return await qlever.query("SELECT ?bad"), await qlever.query("SELECT ?bad", fmt=TSV)
        finally:
            await qlever.client.aclose()

    for res in asyncio.run(run()):
        assert res["error"] == "Invalid SPARQL query" and res["results"] == []


def test_a_plain_text_refusal_from_qlever_reaches_the_log_and_the_count_recovers(settings, capsys):
    refusal = "User submitted timeout was higher than what is currently allowed by this instance (60s)."

    class RefusingHttp:
        async def post(self, endpoint, data, headers):
            def not_json():
                raise ValueError("Expecting value: line 1 column 1 (char 0)")

            return SimpleNamespace(json=not_json, text=refusal, status_code=400)

    async def run():
        qlever = QLeverClient(settings)
        qlever.client = RefusingHttp()
        return await qlever.query("SELECT ?refused WHERE {}"), qlever.open_requests

    res, open_requests = asyncio.run(run())
    assert refusal in res["error"]
    assert res["status"] == 400
    assert open_requests == 0


def queue_client(settings, connections=1, open_=100, wait=10):
    qlever = QLeverClient(settings.model_copy(update={
        "max_qlever_connections": connections, "max_qlever_requests": open_, "qlever_queue_timeout": wait}))
    qlever.client = HangingHttp()
    return qlever


async def settle():
    for _ in range(10):
        await asyncio.sleep(0)


def test_queries_beyond_the_connections_wait_in_line_rather_than_being_shed(settings, monkeypatch):
    """The burst one results page makes (search, seven estimates, a dozen facets) passed 16 a
    process and its search came back "server is busy" at once, on a cold cache."""
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=2)
        tasks = [asyncio.ensure_future(qlever.query(f"SELECT ?q{i} WHERE {{}}")) for i in range(6)]
        await settle()
        sent_while_held = len(qlever.client.forms)
        queued = qlever.open_requests
        qlever.client.release.set()
        results = await asyncio.gather(*tasks)
        return sent_while_held, queued, [r["results"] for r in results], qlever.open_requests

    sent_while_held, queued, results, open_after = asyncio.run(run())
    assert sent_while_held == 2  # one per connection; the rest wait
    assert queued == 6
    assert results == [[]] * 6  # all answered, none shed
    assert open_after == 0


def test_a_query_is_shed_when_the_queue_is_full_and_a_cached_one_is_still_answered(settings, monkeypatch):
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=1, open_=2)
        qlever.client.release.set()
        await qlever.query("SELECT ?cached WHERE {}")
        qlever.client.release.clear()
        held = [asyncio.ensure_future(qlever.query(f"SELECT ?q{i} WHERE {{}}")) for i in range(2)]
        await settle()
        shed = await qlever.query("SELECT ?one_too_many WHERE {}")
        cached = await qlever.query("SELECT ?cached WHERE {}")
        qlever.client.release.set()
        await asyncio.gather(*held)
        again = await qlever.query("SELECT ?one_too_many WHERE {}")  # the shed was not cached
        return shed, cached, again, qlever.open_requests

    shed, cached, again, open_after = asyncio.run(run())
    assert shed["status"] == 504 and shed["error"] == "Too many open requests"
    assert "error" not in cached
    assert "error" not in again
    assert open_after == 0


def test_a_query_waiting_too_long_for_a_connection_is_shed_and_leaves_no_trace(settings, monkeypatch):
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=1, wait=0.05)
        held = asyncio.ensure_future(qlever.query("SELECT ?running WHERE {}"))
        await settle()
        waited = await qlever.query("SELECT ?waiting WHERE {}")
        during = qlever.open_requests
        qlever.client.release.set()
        await held
        return waited, during, qlever.open_requests, qlever._connections.free != 1

    waited, during, open_after, locked = asyncio.run(run())
    assert waited["status"] == 504
    assert during == 1  # only the running query
    assert open_after == 0 and not locked


def test_a_query_that_may_not_be_shed_waits_for_as_long_as_it_takes(settings, monkeypatch):
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=1, open_=1, wait=0.01)
        held = asyncio.ensure_future(qlever.query("SELECT ?running WHERE {}"))
        await settle()
        patient = asyncio.ensure_future(qlever.query("SELECT ?patient WHERE {}", sheddable=False))
        await asyncio.sleep(0.05)
        qlever.client.release.set()
        return await patient, await held

    patient, _ = asyncio.run(run())
    assert "error" not in patient


def test_a_query_cancelled_while_queued_gives_back_its_place(settings, monkeypatch):
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=1)
        held = asyncio.ensure_future(qlever.query("SELECT ?running WHERE {}"))
        queued = asyncio.ensure_future(qlever.query("SELECT ?queued WHERE {}"))
        await settle()
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        await settle()
        during = qlever.open_requests
        qlever.client.release.set()
        await held
        return during, qlever.open_requests, qlever._connections.free != 1, len(qlever.client.forms)

    during, open_after, locked, sent = asyncio.run(run())
    assert during == 1 and open_after == 0 and not locked
    assert sent == 1


class SteppingHttp:
    """An httpx stand-in that answers one query each time it is stepped, recording the order."""

    def __init__(self):
        self.sent = []
        self.step = asyncio.Semaphore(0)

    async def post(self, endpoint, data, headers):
        self.sent.append(data["query"])
        await self.step.acquire()
        return SimpleNamespace(status_code=200, text='{"head":{"vars":[]},"results":{"bindings":[]}}')


def test_a_search_goes_ahead_of_the_facets_queued_before_it(settings, monkeypatch):
    """A results page asks for its search and a dozen facets at once; the facets filled in before
    the reader saw any results."""
    from qleverlux.clients.qlever import HIGH, LOW
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=1)
        qlever.client = http = SteppingHttp()
        running = asyncio.ensure_future(qlever.query("SELECT ?running WHERE {}"))
        await settle()
        facets = [asyncio.ensure_future(qlever.query(f"SELECT ?facet{i} WHERE {{}}", priority=LOW)) for i in range(3)]
        await settle()
        other = asyncio.ensure_future(qlever.query("SELECT ?record WHERE {}"))
        await settle()
        search = [asyncio.ensure_future(qlever.query(f"SELECT ?search{i} WHERE {{}}", priority=HIGH)) for i in range(2)]
        await settle()
        everything = [running, *facets, other, *search]
        while not all(t.done() for t in everything):
            http.step.release()
            await settle()
        return [q.split("?")[1].split(" ")[0] for q in http.sent]

    assert asyncio.run(run()) == ["running", "search0", "search1", "record", "facet0", "facet1", "facet2"]


def test_a_full_queue_sheds_its_latest_facet_to_make_room_for_a_search(settings, monkeypatch):
    from qleverlux.clients.qlever import HIGH, LOW
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=1, open_=3)
        running = asyncio.ensure_future(qlever.query("SELECT ?running WHERE {}"))
        await settle()
        facets = [asyncio.ensure_future(qlever.query(f"SELECT ?facet{i} WHERE {{}}", priority=LOW)) for i in range(2)]
        await settle()
        search = asyncio.ensure_future(qlever.query("SELECT ?search WHERE {}", priority=HIGH))
        await settle()
        shed_facet = facets[1].result() if facets[1].done() else None
        another_facet = await qlever.query("SELECT ?facet2 WHERE {}", priority=LOW)  # nothing less urgent
        qlever.client.release.set()
        results = await asyncio.gather(running, facets[0], search)
        return shed_facet, another_facet, results, qlever.open_requests, qlever._connections.free

    shed_facet, another_facet, results, open_after, free = asyncio.run(run())
    assert shed_facet is not None and shed_facet["status"] == 504
    assert another_facet["status"] == 504
    assert all("error" not in r for r in results)
    assert open_after == 0 and free == 1


def test_a_query_that_may_not_be_shed_is_not_made_room_of(settings, monkeypatch):
    from qleverlux.clients.qlever import HIGH, LOW
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)

    async def run():
        qlever = queue_client(settings, connections=1, open_=2)
        running = asyncio.ensure_future(qlever.query("SELECT ?running WHERE {}"))
        await settle()
        patient = asyncio.ensure_future(qlever.query("SELECT ?patient WHERE {}", sheddable=False, priority=LOW))
        await settle()
        search = await qlever.query("SELECT ?search WHERE {}", priority=HIGH)
        qlever.client.release.set()
        return search, await patient, await running

    search, patient, _ = asyncio.run(run())
    assert search["status"] == 504
    assert "error" not in patient


# -- HAL ---------------------------------------------------------------------

UUID = "00000000-0000-0000-0000-000000000007"


class ScriptedQLever:
    """Answers each query by the first marker it contains; records how it was asked."""

    def __init__(self, answers):
        self.answers = answers
        self.sheddable = []

    async def query(self, sparql, sheddable=True):
        self.sheddable.append(sheddable)
        for marker, answer in self.answers.items():
            if marker in sparql:
                return answer
        return {"results": [], "total": 0}


class MemoryHalCache:
    def __init__(self):
        self.stored = {}

    def get(self, key):
        return self.stored.get(key)

    async def put(self, key, links):
        self.stored[key] = links


FOUND = {"results": [[3]], "total": 1}
FAILED = {"results": [], "total": 0, "error": "Too many open requests", "status": 504}


def hal_service(settings, answers):
    catalogue = SimpleNamespace(
        sparql_hal_queries={
            "item": {
                "lux:countA": "SELECT countA URI-HERE",
                "lux:countB": "SELECT countB URI-HERE",
                "lux:listC": {
                    "scope": "item", "relatedList": "listC", "template": "related?uri={id}",
                },
            }
        },
        hal_related_list_tests={"item": {"listC": ["ASK probe1 V_TARGET_URI", "ASK probe2 V_TARGET_URI"]}},
        hal_queries={
            "lux:countA": {"queryName": "qA", "template": "search?q={q}"},
            "lux:countB": {"queryName": "qB", "template": "search?q={q}"},
        },
        queries={"qA": {"id": "URI-HERE"}, "qB": {"id": "URI-HERE"}},
    )
    uris = UriRewriter(settings.data_uri, settings.mt_uri, settings.record_path)
    qlever = ScriptedQLever(answers)
    cache = MemoryHalCache()
    return HalService(settings, catalogue, qlever, cache, uris), qlever, cache


def test_hal_links_with_every_query_answered_are_cached(settings):
    hal, qlever, cache = hal_service(settings, {"countA": FOUND, "probe2": FOUND})
    links = asyncio.run(hal.links("object", UUID))
    assert set(links) == {"lux:countA", "lux:listC"}
    assert cache.stored[UUID] == links


def test_hal_links_are_served_but_not_cached_when_a_query_failed(settings, capsys):
    hal, _, cache = hal_service(settings, {"countA": FOUND, "countB": FAILED})
    links = asyncio.run(hal.links("object", UUID))
    assert set(links) == {"lux:countA"}
    assert cache.stored == {}
    # the log says which relation failed and why, not just that one did
    assert "1 of 3 relations failed (lux:countB: Too many open requests)" in capsys.readouterr().out


def test_a_related_list_miss_after_a_failed_probe_is_not_cached(settings):
    hal, _, cache = hal_service(settings, {"probe1": FAILED})
    asyncio.run(hal.links("object", UUID))
    assert cache.stored == {}


def test_a_related_list_hit_after_a_failed_probe_is_conclusive(settings):
    hal, _, cache = hal_service(settings, {"probe1": FAILED, "probe2": FOUND})
    links = asyncio.run(hal.links("object", UUID))
    assert "lux:listC" in links
    assert cache.stored[UUID] == links


class SlowHttp:
    """An httpx stand-in that answers every query after a short wait, finding nothing."""

    async def post(self, endpoint, data, headers):
        await asyncio.sleep(0.002)
        return SimpleNamespace(status_code=200, text='{"head":{"vars":[]},"results":{"bindings":[]}}')


def test_many_records_computing_links_at_once_do_not_shed_each_other(settings, monkeypatch):
    """A results page fetches every set its objects belong to, in full (90 for one page), all
    on one worker: at 4 queries a record that was 360 queries against a queue of 64, and every
    record's links came back incomplete with "Too many open requests"."""
    from qleverlux.settings import WORKER_PROCESSES_ENV

    monkeypatch.delenv(WORKER_PROCESSES_ENV, raising=False)
    hal, _, cache = hal_service(settings, {})
    qlever = QLeverClient(settings.model_copy(update={
        "max_qlever_connections": 2, "max_qlever_requests": 8, "qlever_queue_timeout": 0}))
    qlever.client = SlowHttp()
    hal = HalService(settings, hal.catalogue, qlever, cache, hal.uris)
    ids = [f"00000000-0000-0000-0000-{i:012d}" for i in range(30)]

    async def run():
        await asyncio.gather(*(hal.links("object", i) for i in ids))
        return qlever.shed, qlever.open_requests

    shed, open_after = asyncio.run(run())
    assert shed == 0
    assert set(cache.stored) == set(ids)  # every record's links complete, so cached
    assert open_after == 0


def test_hal_queries_are_sheddable(settings):
    hal, qlever, _ = hal_service(settings, {})
    asyncio.run(hal.links("object", UUID))
    assert qlever.sheddable and all(qlever.sheddable)


# -- AI translation ----------------------------------------------------------

ANSWER = {"options": [{"scope": "item", "natural": "paintings", "query": {"f": "text", "v": "paintings"}}]}


class BlockingBackend:
    """A backend whose generate() blocks its thread until released, as the real SDKs do."""

    enabled = True

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = 0

    def generate(self, prompt, which, deadline=None):
        self.calls += 1
        self.started.set()
        assert self.release.wait(5), "never released"
        return ANSWER


def ai_service(settings, backend, **overrides):
    for name, value in overrides.items():
        setattr(settings, name, value)
    return AiTranslateService(settings, catalogue=None, backend=backend)


async def _wait_started(backend):
    while not backend.started.is_set():
        await asyncio.sleep(0.005)


def test_a_translation_does_not_block_the_event_loop(settings):
    backend = BlockingBackend()
    ai = ai_service(settings, backend)

    async def run():
        task = asyncio.ensure_future(ai.translate("paintings"))
        await _wait_started(backend)
        # the loop is still free while the model "thinks"
        ticks = 0
        for _ in range(3):
            await asyncio.sleep(0.01)
            ticks += 1
        backend.release.set()
        return ticks, await task

    ticks, response = asyncio.run(run())
    assert ticks == 3
    assert response.status_code == 200


def test_translations_past_the_limit_are_a_503(settings):
    backend = BlockingBackend()
    ai = ai_service(settings, backend, ai_translate_max_concurrent=1)

    async def run():
        first = asyncio.ensure_future(ai.translate("paintings"))
        await _wait_started(backend)
        second = await ai.translate("sculpture")
        backend.release.set()
        return second, await first

    second, first = asyncio.run(run())
    assert second.status_code == 503
    assert first.status_code == 200
    assert backend.calls == 1


def test_a_slot_is_held_until_an_abandoned_translation_finishes(settings):
    backend = BlockingBackend()
    ai = ai_service(settings, backend, ai_translate_max_concurrent=1)

    async def run():
        first = asyncio.ensure_future(ai.translate("paintings"))
        await _wait_started(backend)
        first.cancel()  # the client went away; the thread carries on
        await asyncio.sleep(0.01)
        while_running = (await ai.translate("sculpture")).status_code
        backend.release.set()
        for _ in range(100):  # let the thread finish and its callback release the slot
            if not ai._slots.locked():
                break
            await asyncio.sleep(0.01)
        backend.started.clear()
        after = (await ai.translate("sculpture")).status_code
        return while_running, after

    assert asyncio.run(run()) == (503, 200)


@pytest.mark.parametrize("q, prev", [("x" * 1001, ""), ("paintings", "{" + " " * 20000 + "}")], ids=["q", "prevQuery"])
def test_overlong_input_is_a_400_and_never_reaches_the_model(settings, q, prev):
    backend = BlockingBackend()
    ai = ai_service(settings, backend)
    response = asyncio.run(ai.translate(q, prev))
    assert response.status_code == 400
    assert backend.calls == 0


# -- facets ------------------------------------------------------------------


@pytest.mark.parametrize("page", [0, -1])
def test_a_facet_page_below_one_is_rejected(page):
    from fastapi.testclient import TestClient

    from qleverlux.app import create_app

    async def nothing():
        pass

    mt = SimpleNamespace(facets=None, start=nothing, aclose=nothing)
    with TestClient(create_app(middletier=mt)) as client:
        response = client.get(f"/api/facets/item?name=itemTypeId&q=%7B%7D&page={page}")
    assert response.status_code == 422


# -- stdout on the request path -----------------------------------------------


def test_a_search_prints_nothing_unless_asked_for_its_sparql(settings, capsys):
    """Every search printed its whole SPARQL and then each result row: blocking writes on the
    event loop, a few thousand characters a request."""
    from qleverlux.enums import scopeEnum
    from qleverlux.query.catalogue import QueryCatalogue
    from qleverlux.services.search import SearchService

    class Rows:
        async def query(self, sparql, sheddable=True, fmt=None, priority=None):
            if "COUNT" in sparql.split("WHERE")[0]:
                return {"results": [[1]], "total": 1, "time": "1ms", "variables": ["?n"]}
            row = ["https://lux.collections.yale.edu/data/person/x", "https://linked.art/ns/terms/Person"]
            return {"results": [row], "total": 1, "time": "1ms", "variables": ["?uri", "?type"]}

    def search(settings):
        catalogue = QueryCatalogue(settings)
        capsys.readouterr()  # what building the catalogue says is startup, not a request
        service = SearchService(settings, catalogue, Rows(), UriRewriter(settings.data_uri, settings.mt_uri))
        response = asyncio.run(service.search(scopeEnum.AGENT, '{"name": "rembrandt"}'))
        assert b"data/person/x" in response.body
        return capsys.readouterr().out

    assert search(settings) == ""
    assert "ql:has-word" in search(settings.model_copy(update={"log_queries": True}))
