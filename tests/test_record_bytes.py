"""The record route serving stored JSON text without parsing it.

A full record was decompressed, parsed, serialized, URI-rewritten as text, parsed again and
serialized again, all on the event loop. Where the rewrite is a prefix swap and the record is one
LMDB value, the ``_links`` are now written into the stored text and the swap done on it. These
check that the body is the same JSON as the parsed path gives, and that text which cannot safely
be edited is still parsed. tests/test_golden_responses.py is the same check on real records.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from qleverlux.enums import classEnum, profileEnum
from qleverlux.presentation.uris import UriRewriter
from qleverlux.services.records import RecordService, spliceable

DATA = "https://lux.collections.yale.edu/"
MT = "http://localhost:5051/"
ID = "2107305b-7a4c-4af8-9d02-7a75bb1b2a4e"
RECORD = {
    "id": f"{DATA}data/person/{ID}",
    "type": "Person",
    "_label": 'Rembrandt "van Rijn" — рембрандт',
    "identified_by": [
        {"type": "Name", "content": "Rembrandt",
         "classified_as": [{"id": f"{DATA}data/concept/p", "equivalent": [{"id": "http://vocab.getty.edu/aat/300404670"}]}],
         "language": [{"id": f"{DATA}data/concept/en", "equivalent": [{"id": "http://vocab.getty.edu/aat/300388277"}]}]},
        {"type": "Identifier", "content": "500011051"},
    ],
    "classified_as": [{"id": f"{DATA}data/concept/c", "type": "Type"}],
    "equivalent": [{"id": "http://vocab.getty.edu/ulan/500011051"}],
    "dimension": [{"value": 1.5}, {"value": 2}, {"value": 1e-07}, {"value": 12345678901234567890}],
    "note": f"not a record: {DATA}ns/ and {DATA}view/x",
}
HAL = {"lux:agentWorkAbout": {"href": f"{MT}api/search/work?q=%7B%22id%22%3A%22https%3A//lux.collections.yale.edu/data/person/{ID}%22%7D",
                              "_estimate": 1},
       "lux:agentRelatedPlaces": {"href": f"{MT}api/related-list/place?&name=relatedToAgent&uri={DATA}data/person/{ID}",
                                  "_estimate": 1}}


class Cache:
    """A record cache holding one value, as text (``serves_bytes``) or parsed."""

    def __init__(self, raw, serves_bytes=True):
        self.raw = raw
        self.serves_bytes = serves_bytes
        self.parsed = 0

    def fetch_bytes(self, identifier, record_class=None):
        return self.raw

    async def fetch(self, identifier, record_class=None):
        self.parsed += 1
        return [json.loads(self.raw), None] if self.raw is not None else [None, None]


class Hal:
    async def links(self, scope, identifier):
        return dict(HAL)


def service(raw, serves_bytes=True):
    settings = SimpleNamespace(mt_uri=MT, lmdb_key_format="uuid", debug_errors=False)
    return RecordService(settings, Cache(raw, serves_bytes), Hal(), UriRewriter(DATA, MT))


def get(svc, profile=None):
    response = asyncio.run(svc.get_record(classEnum.PERSON, ID, profile))
    return response.status_code, response.media_type, json.loads(response.body)


def text(record, **kw):
    return json.dumps(record, **kw).encode("utf-8")


STORED = {
    "as json.dumps writes it": text(RECORD),
    "compact, not ASCII-escaped": text(RECORD, separators=(",", ":"), ensure_ascii=False),
    "indented, with space around it": b"\n " + text(RECORD, indent=2) + b" \n",
}


@pytest.mark.parametrize("stored", STORED)
@pytest.mark.parametrize("profile", [None, profileEnum.NAME, profileEnum.RESULTS])
def test_the_stored_text_gives_the_same_json_as_the_parsed_record(stored, profile):
    from_text = get(service(STORED[stored]), profile)
    parsed = get(service(STORED[stored], serves_bytes=False), profile)
    assert from_text == parsed
    assert from_text[:2] == (200, "application/json")


def test_the_full_record_is_what_the_old_path_built():
    """Not just the two paths agreeing: the links at the end, record URIs rewritten wherever
    they are (the related-list link's ``uri=`` too), and nothing else touched."""
    status, _, body = get(service(STORED["as json.dumps writes it"]))
    expected = json.loads(json.dumps(RECORD).replace(f"{DATA}data/", f"{MT}data/"))
    expected["_links"] = {
        "curies": [{"name": "lux", "href": f"{MT}api/rels/{{rel}}", "templated": True},
                   {"name": "la", "href": "https://linked.art/api/1.0/rels/{rel}", "templated": True}],
        "self": {"href": f"{MT}data/person/{ID}"},
        **json.loads(json.dumps(HAL).replace(f"{DATA}data/", f"{MT}data/")),
    }
    assert body == expected
    assert list(body)[-1] == "_links"
    assert body["note"] == RECORD["note"]
    assert "https%3A//lux.collections.yale.edu/data/person" in body["_links"]["lux:agentWorkAbout"]["href"]


def test_a_full_record_is_served_without_parsing_it():
    svc = service(b'{"id": "' + f"{DATA}data/person/{ID}".encode() + b'", "broken": [1, 2}')
    response = asyncio.run(svc.get_record(classEnum.PERSON, ID, None))
    assert response.body.startswith(b'{"id": "http://localhost:5051/data/person/')  # not valid JSON, and not read


@pytest.mark.parametrize("raw, why", [
    (b"{}", "empty: nothing to put a comma after"),
    (b"{ }", "empty"),
    (b"[1]", "not an object"),
    (b"null", "not an object"),
    (b'{"id":"x","_links":{"self":{}}}', "has _links for ours to replace"),
    (b'{"id":"https:\\/\\/lux.collections.yale.edu\\/data\\/person\\/x"}', "escaped slashes hide the URI"),
])
def test_text_that_cannot_be_edited_safely_is_parsed(raw, why):
    assert not spliceable(raw), why


def test_escaped_slashes_and_existing_links_still_come_out_right():
    escaped = text(RECORD).replace(b"/", b"\\/")
    assert get(service(escaped)) == get(service(text(RECORD)))
    with_links = text({**RECORD, "_links": {"stale": {"href": "x"}}})
    status, _, body = get(service(with_links))
    assert "stale" not in body["_links"] and body["_links"]["self"] == {"href": f"{MT}data/person/{ID}"}


def test_an_empty_or_missing_record_is_still_a_404():
    assert get(service(None))[0] == 404
    assert get(service(b"{}"))[0] == 404
    assert get(service(b"null"))[0] == 404


def test_a_store_that_does_not_hold_plain_records_is_read_as_before():
    """PostgreSQL in front, or a wrapped LMDB value: the record is not the stored bytes."""
    svc = service(text(RECORD), serves_bytes=False)
    assert get(svc)[0] == 200 and svc.cache.parsed == 1
    svc = service(text(RECORD))
    assert get(svc)[0] == 200 and svc.cache.parsed == 0
