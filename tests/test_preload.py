"""``python -m qleverlux.preload``: the most linked-to records' HAL links, computed into the store.

A hub (a concept like "Books", a place like "United States") costs several times what a random
record does to work out its links, and the bitmap store keeps them once known. The preload
ranks records by incoming links and computes the top ones, running flat out since it runs alone.
"""

import asyncio
from types import SimpleNamespace

import pytest

from qleverlux.presentation.uris import UriRewriter
from qleverlux.preload import RollingStop, flat_out, preload, ranked_records
from qleverlux.settings import load_settings

DATA = "https://lux.collections.yale.edu/"
BOOKS = "b41876ec-ce02-46d6-abaf-966e56ff0ee0"
USA = "e1d8a6a5-0000-4000-8000-000000000002"


@pytest.fixture
def settings(tmp_path):
    return load_settings([]).model_copy(update={"hal_store": str(tmp_path / "hal"), "vector_store": "", "lmdb_path": ""})


def test_only_records_are_ranked_in_order_and_no_more_than_asked(settings):
    uris = UriRewriter(DATA, "http://localhost:5051/")
    rows = [
        [0.0, 87398260],                                        # a literal: the TSV gives it as a number
        ['"Books"@en', 5000],                                   # a literal string
        [f"{DATA}data/concept/{BOOKS}", 27222124],
        ["http://vocab.getty.edu/aat/300028051", 900000],       # not one of ours
        [f"{DATA}ns/Item", 800000],                             # vocabulary, not a record
        [f"{DATA}data/nosuchclass/x", 700000],                  # no HAL links for that class
        [f"{DATA}data/place/{USA}", 2527640],
        [f"{DATA}data/person/x", 10],
    ]
    assert ranked_records(rows, uris, 5) == [("concept", BOOKS, 27222124), ("place", USA, 2527640), ("person", "x", 10)]
    assert ranked_records(rows, uris, 1) == [("concept", BOOKS, 27222124)]


def test_the_rolling_stop_waits_for_a_full_window_and_never_stops_at_zero():
    stop = RollingStop(0.1, window=3)
    assert [stop.add(t) for t in (0.5, 0.05, 0.05)] == [False, False, True]  # median of the last 3
    stop = RollingStop(0.1, window=3)
    assert [stop.add(t) for t in (0.05, 0.05)] == [False, False]              # window not full yet
    assert not any(RollingStop(0).add(0.0) for _ in range(100))


def test_the_clients_own_limits_are_raised_to_what_the_run_puts_in_flight(settings):
    """A probe shed by our own limit would leave that record's links incomplete."""
    raised = flat_out(settings.model_copy(update={"max_qlever_connections": 20, "max_qlever_requests": 64,
                                                  "hal_concurrency": 4}), 32)
    assert (raised.max_qlever_connections, raised.max_qlever_requests) == (128, 256)
    kept = flat_out(settings.model_copy(update={"max_qlever_connections": 500, "max_qlever_requests": 900}), 1)
    assert (kept.max_qlever_connections, kept.max_qlever_requests) == (500, 900)


class FakeQLever:
    """Says what index it holds, ranks two records, and finds a link for neither."""

    def __init__(self, triples=10):
        self.triples = triples
        self.asked = []

    def connect(self):
        pass

    async def aclose(self):
        pass

    async def index_identity(self):
        return {"git-hash-index": "abc", "num-triples-normal": self.triples}

    async def query(self, sparql, sheddable=True, fmt=None, priority=None):
        self.asked.append(sparql)
        if "ORDER BY DESC(?n)" in sparql:
            return {"results": [[f"{DATA}data/concept/{BOOKS}", 9], [f"{DATA}data/place/{USA}", 8]], "total": 2}
        return {"results": [], "total": 0}


def run_preload(settings, qlever, **options):
    from qleverlux.app import MiddleTier

    async def go():
        mt = MiddleTier(settings)
        mt.qlever = qlever
        mt.hal.qlever = qlever
        try:
            code = await preload(mt, options.get("top", 10), 2, 0, options.get("replace", False))
            return code, (mt.hal_store.get(BOOKS), mt.hal_store.get(USA)) if mt.hal_store.ready else None
        finally:
            await mt.aclose()

    return asyncio.run(go())


def test_the_top_records_links_are_computed_into_the_store(settings):
    code, known = run_preload(settings, FakeQLever())
    assert code == 0
    assert known == (frozenset(), frozenset())  # known to have none, rather than unknown
    qlever = FakeQLever()
    assert run_preload(settings, qlever)[0] == 0
    assert len(qlever.asked) == 1                # a second run only ranks: both are stored


def test_a_store_computed_from_another_index_is_not_emptied_without_replace(settings, capsys):
    """A preload configured unlike the server would otherwise wipe the server's links."""
    assert run_preload(settings, FakeQLever(triples=10))[0] == 0
    other = FakeQLever(triples=11)
    assert run_preload(settings, other)[0] == 3
    assert "--replace" in capsys.readouterr().out
    assert not [q for q in other.asked if "LIMIT 1" in q]
    assert run_preload(settings, FakeQLever(triples=10))[1] == (frozenset(), frozenset())  # still there
    assert run_preload(settings, other, replace=True)[0] == 0


def test_without_a_store_there_is_nothing_to_preload_into(settings, capsys):
    assert run_preload(settings.model_copy(update={"hal_store": ""}), FakeQLever())[0] == 2
    assert "QLMT_HAL_STORE" in capsys.readouterr().out


# -- startup says whether the preload has run ---------------------------------


def started(settings, qlever, capsys):
    """What MiddleTier prints at startup, from the end of the catalogue's own output."""
    from qleverlux.app import MiddleTier

    async def go():
        mt = MiddleTier(settings)
        mt.qlever = mt.hal.qlever = qlever
        capsys.readouterr()
        await mt.start()
        await mt.aclose()

    asyncio.run(go())
    return capsys.readouterr().out


def test_startup_warns_until_the_preload_has_run_for_this_index(settings, capsys):
    assert "WARNING: preload.py has not run" in started(settings, FakeQLever(), capsys)
    assert run_preload(settings, FakeQLever())[0] == 0
    out = started(settings, FakeQLever(), capsys)
    assert "WARNING" not in out and "HAL preload: top 10 records" in out
    # a data load empties the store, and the preload has to run again
    out = started(settings, FakeQLever(triples=11), capsys)
    assert "emptied" in out and "WARNING: preload.py has not run" in out


def test_the_warning_is_the_last_thing_startup_says(settings, capsys):
    out = started(settings, FakeQLever(), capsys).strip()
    assert out.splitlines()[-1].startswith(" *** WARNING: preload.py has not run")


def test_startup_cannot_tell_when_qlever_does_not_answer(settings, capsys):
    class Down(FakeQLever):
        async def index_identity(self):
            raise ConnectionError("refused")

    out = started(settings, Down(), capsys)
    assert "cannot tell whether preload.py has run" in out and "WARNING" not in out


def test_nothing_is_said_without_a_hal_store(settings, capsys):
    out = started(settings.model_copy(update={"hal_store": ""}), FakeQLever(), capsys)
    assert "preload" not in out
