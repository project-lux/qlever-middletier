"""Individual record retrieval.

The record JSON comes from the document cache, not from QLever. What this adds
is the ``_links`` block (for the full record) or a cut-down projection (for the
``name`` and ``results`` profiles), and the rewrite from data URIs to this
deployment's.
"""

from __future__ import annotations

import ujson as json
from fastapi.responses import JSONResponse, Response

from qleverlux.clients.lmdb_store import normalise_identifier
from qleverlux.errors import error_content

#: AAT terms used to pick a record's primary name.
AAT_ENGLISH = "http://vocab.getty.edu/aat/300388277"
AAT_PRIMARY = "http://vocab.getty.edu/aat/300404670"

#: Fields kept by the "results" profile, on top of the name and type.
RESULTS_FIELDS = [
    "produced_by",
    "created_by",
    "encountered_by",
    "classified_as",
    "member_of",
    "language",
    "referred_to_by",
    "representation",
    "part_of",
    "broader",
    "defined_by",
    "took_place_at",
    "timespan",
    "carried_out_by",
]


def spliceable(raw: bytes) -> bool:
    """Whether stored JSON text can be served by editing the text: one object with something in
    it, no ``_links`` of its own for ours to replace (anywhere - a parse would be needed to say
    where), and no ``\\/``, which would hide a URI from the rewrite. Anything else is parsed."""
    body = raw.strip()
    return (
        body.startswith(b"{")
        and body.endswith(b"}")
        and bool(body[1:-1].strip())
        and b'"_links"' not in body
        and b"\\/" not in body
    )


def get_primary_name(names):
    """The English primary name if there is one, else the best primary name."""
    candidates = []
    for name in names:
        if name["type"] == "Name":
            langs = [
                x.get("equivalent", [{"id": None}])[0]["id"]
                for x in name.get("language", [])
            ]
            cxns = [
                x.get("equivalent", [{"id": None}])[0]["id"]
                for x in name.get("classified_as", [])
            ]
            if AAT_ENGLISH in langs and AAT_PRIMARY in cxns:
                return name
            elif AAT_PRIMARY in cxns:
                candidates.append(name)
    candidates.sort(key=lambda x: len(x.get("language", [])), reverse=True)
    return candidates[0] if candidates else None


class RecordService:
    def __init__(self, settings, cache, hal_service, uris):
        self.settings = settings
        self.cache = cache
        self.hal = hal_service
        self.uris = uris

    def _curies(self):
        mt = self.settings.mt_uri
        return [
            {"name": "lux", "href": f"{mt}api/rels/{{rel}}", "templated": True},
            {
                "name": "la",
                "href": "https://linked.art/api/1.0/rels/{rel}",
                "templated": True,
            },
        ]

    def fix_broken_record(self, js):
        try:
            js["identified_by"].remove(None)
        except:
            pass
        for x in js["identified_by"]:
            if "classified_as" in x:
                for y in x["classified_as"]:
                    y["equivalent"] = [{"id": y["id"]}]
        return js

    def project(self, js, profile):
        """The cut-down record returned for the name / results profiles."""
        js2 = {
            "id": js["id"],
            "type": js["type"],
            "identified_by": [get_primary_name(js["identified_by"])],
        }
        if profile == "results":
            for fld in RESULTS_FIELDS:
                if fld in js:
                    js2[fld] = js[fld]
            for nm in js["identified_by"]:
                if nm["type"] == "Identifier":
                    js2["identified_by"].append(nm)
        return js2

    async def get_record(self, scope, identifier, profile=None):
        scope = str(scope.value)
        if profile is not None:
            profile = profile.value
        try:
            identifier = normalise_identifier(self.settings.lmdb_key_format, identifier)
        except ValueError as e:
            return JSONResponse(content={"error": str(e)}, status_code=422)

        cache_links = {}
        js = None
        text = None  # the record as stored, when it can be served without parsing it
        try:
            if self.uris.classed and self.cache.serves_bytes:
                raw = self.cache.fetch_bytes(identifier, scope)
                if raw is not None and not profile and spliceable(raw):
                    text = raw
                elif raw is not None:
                    js = json.loads(raw)
            else:
                res = await self.cache.fetch(identifier, scope)
                if res:
                    js = res[0]
                    if len(res) > 1:
                        cache_links = res[1]
        except Exception as e:  # a cache failure: its text can name paths and hosts
            print(f"Record cache failed for {scope}/{identifier}: {e!r}")
            return JSONResponse(content=error_content(self.settings, "The record could not be read.", repr(e)),
                                status_code=500)

        if text is not None:
            return await self._full_record_from_bytes(text, scope, identifier)

        if not js:
            return JSONResponse(
                content={"error": f"couldn't find {repr(identifier)} in lmdb"},
                status_code=404,
            )

        # js = self.fix_broken_record(js)

        if not profile:
            js["_links"] = await self._links(scope, identifier, cache_links)
        else:
            js = self.project(js, profile)

        return Response(content=self.uris.outbound_json_bytes(js), media_type="application/json")

    async def _links(self, scope, identifier, cache_links=None):
        """The ``_links`` block: ours, then the HAL links that came with the record or, failing
        that, from the HAL service."""
        links = {
            "curies": self._curies(),
            "self": {"href": self.uris.mt_record(scope, identifier)},
        }
        links.update(cache_links or await self.hal.links(scope, identifier))
        return links

    async def _full_record_from_bytes(self, raw, scope, identifier):
        """The full record without parsing it: the links are written into the stored text and
        the URIs rewritten in it. Parsed, the same record was read, written, read and written
        again on the event loop, which for a large record was most of the request."""
        links = await self._links(scope, identifier)
        links = json.dumps(links, escape_forward_slashes=False, ensure_ascii=False).encode("utf-8")
        body = b"".join((raw.rstrip()[:-1].rstrip(), b',"_links":', links, b"}"))
        return Response(content=self.uris.outbound_bytes(body), media_type="application/json")
