"""Golden responses (files/golden_responses.py): a running middle tier against a recorded one.

The replay needs a middle tier on real data, so it is skipped unless both are named:

    QLMT_GOLDEN_URL=http://localhost:5051 QLMT_GOLDEN_FILE=.../responses.jsonl.gz \
        python -m pytest tests/test_golden_responses.py -q

``QLMT_GOLDEN_CONCURRENCY`` (default 1) replays that many requests at once. The tests of the
comparison itself always run.
"""

import importlib.util
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "golden_responses", Path(__file__).resolve().parent.parent / "files" / "golden_responses.py"
)
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

URL = os.environ.get("QLMT_GOLDEN_URL")
FILE = os.environ.get("QLMT_GOLDEN_FILE")


# -- the comparison -------------------------------------------------------------------------


def test_the_deployment_uri_round_trips_in_every_form_it_appears():
    base = "http://localhost:5051"
    text = ('{"id":"http://localhost:5051/data/person/x",'
            '"a":"q=http%3A//localhost%3A5051/data","b":"http%3A%2F%2Flocalhost%3A5051"}')
    held = golden.to_placeholder(text, base)
    assert "localhost" not in held
    assert golden.from_placeholder(held, base) == text
    assert golden.from_placeholder(held, "https://lux.example.org/") .startswith('{"id":"https://lux.example.org/data/person/x"')


def test_key_order_and_timing_do_not_count_but_values_and_order_in_lists_do():
    def entry(body):
        return {"status": 200, "headers": {"content-type": "application/json"}, "json": golden.scrub(body)}

    was = entry({"id": "a", "orderedItems": [{"id": 1}, {"id": 2}], "_timing": "81ms"})
    assert golden.differences(was, entry({"_timing": "3ms", "orderedItems": [{"id": 1}, {"id": 2}], "id": "a"})) == []
    assert golden.differences(was, entry({"id": "a", "orderedItems": [{"id": 2}, {"id": 1}]})) == [
        "body $.orderedItems[0].id: 1 became 2"
    ]
    assert golden.differences(was, entry({"id": "a", "orderedItems": [{"id": 1}]})) == [
        "body $.orderedItems: 2 entries became 1"
    ]
    assert golden.differences(was, entry({"id": "a", "orderedItems": [{"id": 1}, {"id": 2}], "next": "x"})) == [
        "body $.next: added"
    ]
    assert golden.differences(was, entry({"id": "a", "orderedItems": [{"id": 1}, {"id": "2"}]})) == [
        "body $.orderedItems[1].id: int became str"
    ]


def test_status_and_caching_headers_count():
    was = {"status": 200, "headers": {"content-type": "application/json"}, "json": {}}
    now = {"status": 504, "headers": {"content-type": "application/json", "cache-control": "max-age=60"}, "json": {}}
    assert golden.differences(was, now) == [
        "status 200 became 504",
        "header cache-control: None became 'max-age=60'",
    ]
    assert golden.differences(was, now, headers=False) == ["status 200 became 504"]
    assert golden.differences(was, {"path": "/x", "status": -1, "error": "TimeoutError"}) == ["no response: TimeoutError"]


def test_the_fixed_requests_never_ask_for_an_ai_translation():
    requests = golden.fixed_requests()
    assert len(requests) == len(set(requests))
    assert not [r for r in requests if "ai-translate" in r]


def test_a_golden_file_reads_back_as_written(tmp_path):
    entries = [{"path": "/data/person/é", "status": 200, "headers": {}, "sha256": "0", "json": {"a": ["é", 1.5, None]}}]
    golden.write_golden(tmp_path / "g.jsonl.gz", {"recorded": "now"}, entries)
    assert golden.read_golden(tmp_path / "g.jsonl.gz") == ({"recorded": "now"}, entries)


def test_timings_are_grouped_by_what_was_asked():
    entries = [{"path": "/data/person/x"}, {"path": "/data/person/x", "repeat": True},
               {"path": "/data/person/x?profile=results"}, {"path": "/api/search/item?q=x"},
               {"path": "/api/search-estimate/item?q=x"}, {"path": "/api/related-list/agent?name=a"}]
    fresh = [{"seconds": s} for s in (0.3, 0.01, 0.02, 0.1, 0.05, 0.04)]
    timed = golden.timings(entries, fresh)
    assert list(timed) == ["record, full, again", "record, full, first", "record, results profile",
                           "related-list", "search", "search-estimate"]
    assert timed["record, full, first"] == {"n": 1, "median": 0.3, "p90": 0.3, "max": 0.3, "total": 0.3}


# -- the replay -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def replay():
    if not (URL and FILE):
        pytest.skip("set QLMT_GOLDEN_URL and QLMT_GOLDEN_FILE to replay the golden responses")
    _, entries = golden.read_golden(FILE)
    results, same_bytes, skipped, timings = golden.run_check(
        URL, entries, concurrency=int(os.environ.get("QLMT_GOLDEN_CONCURRENCY", "1"))
    )
    return results


@pytest.mark.parametrize("route", ["/data/", "/api/search/", "/api/search-estimate/", "/api/facets/",
                                   "/api/related-list/", "/api/translate/", "/api/stats",
                                   "/api/advanced-search-config", "/jsonapi/"])
def test_every_recorded_response_is_unchanged(replay, route):
    mine = [(e, d) for e, d in replay if e["path"].startswith(route)]
    assert mine, f"the golden file has no {route} requests"
    different = [f"{e['path'][:200]}: {'; '.join(d)}" for e, d in mine if d]
    assert not different, f"{len(different)} of {len(mine)} differ:\n" + "\n".join(different[:25])


def test_no_recorded_route_is_left_out(replay):
    routes = ("/data/", "/api/search/", "/api/search-estimate/", "/api/facets/", "/api/related-list/",
              "/api/translate/", "/api/stats", "/api/advanced-search-config", "/jsonapi/")
    other = [f"{e['path'][:200]}: {'; '.join(d)}" for e, d in replay if d and not e["path"].startswith(routes)]
    assert not other, "\n".join(other[:25])
