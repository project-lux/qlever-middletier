"""A search in one scope joins each result's Linked Art class (``?type``) on only for its window of rows.

Joining ``?uri a ?type`` on the whole result set cost about 1.4 s each time, and the relevance query did
it twice: a search took 3.3 s where its facets, which never had the join, took 0.2 s. The window is
chosen with no class in sight, then the class is joined on outside it and the order repeated.
"""

import re

import pytest

pytest.importorskip("luxql")

TYPE_JOIN = "?uri a ?type"


@pytest.fixture(scope="module")
def catalogue():
    from qleverlux.query.catalogue import QueryCatalogue
    from qleverlux.settings import load_settings

    return QueryCatalogue(load_settings(["--vector-service", "http://127.0.0.1:8081/sparql"]))


def search(catalogue, query, scope, **kwargs):
    parsed = catalogue.json_reader.read(query, scope)
    return catalogue.translator.translate_search(parsed, scope=scope, limit=100, **kwargs).get_text()


def window_and_outside(text):
    """(the window subselect, what follows it): the window opens the outer WHERE and ends at its LIMIT."""
    inner, _, outer = text.split("WHERE {", 1)[1].rpartition("LIMIT 100")
    return inner, outer


@pytest.mark.parametrize("sort, order, ordered_by", [
    ("relevance", "DESC", "ORDER BY DESC(?sscore)"),
    ("similarity", "DESC", "ORDER BY DESC(?sscore) DESC(?ts)"),
    ("lux:itemSortName", "ASC", "ORDER BY ASC(?sort)"),
])
def test_the_class_is_joined_on_after_the_window(catalogue, sort, order, ordered_by):
    query = {"AND": [{"name": "print"}, {"similar": "flowers"}]}
    text = search(catalogue, query, "item", sort=sort, order=order)
    inner, outer = window_and_outside(text)
    assert TYPE_JOIN not in inner and "?type" not in inner, text
    assert TYPE_JOIN in outer, text
    assert "?type = la:HumanMadeObject || ?type = la:DigitalObject" in outer, text
    assert text.startswith("PREFIX") and text.count("PREFIX la:") == 1, text
    # the window's order holds outside it too, since a join does not keep it
    assert outer.strip().endswith(ordered_by), text
    assert re.search(r"^SELECT \?uri \?type \?(sscore|sort)$", text, re.M), text


def test_the_total_has_no_class_join_in_a_scope(catalogue):
    parsed = catalogue.json_reader.read({"name": "print"}, "item")
    text = catalogue.translator.translate_search_total(parsed, scope="item").get_text()
    assert TYPE_JOIN not in text and "GROUP BY ?uri " in text, text


def test_a_multi_search_joins_the_classes_of_every_branch(catalogue):
    from qleverlux.query.catalogue import read_multi_branches

    multi = {"_scope": "multi", "OR": [{"_scope": "concept", "text": "exhibition"},
                                       {"_scope": "event", "text": "exhibition"}]}
    branches = read_multi_branches(catalogue.json_reader, multi)
    text = catalogue.translator.translate_multi_search(branches, limit=100).get_text()
    inner, outer = window_and_outside(text)
    assert TYPE_JOIN not in inner and TYPE_JOIN in outer, text
    assert "?type = la:Type" in outer and "?type = la:Period" in outer, text


def test_with_no_scope_the_class_still_restricts_the_pattern(catalogue):
    """Without ``?uri a lux:<Scope>``, the class filter is what makes ``?uri`` a record at all."""
    translator = catalogue.translator
    assert translator._deferred_classes([None]) is None
    assert translator._deferred_classes(["any"]) is None
    assert translator._deferred_classes(["item", "any"]) is None
    assert translator._deferred_classes(["concept", "event"])[-1] == "Period"
