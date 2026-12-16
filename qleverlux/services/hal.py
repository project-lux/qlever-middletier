"""HAL link generation.

A record's ``_links`` block says which related searches actually have results.
Deciding that means one query per candidate relation, so this is the expensive
part of serving a record and the reason the HAL cache exists.

Two kinds of candidate:

* an ordinary HAL relation, whose precompiled count query is run and kept if
  the count is non-zero;
* a related list, which has no single query - instead the catalogue's ordered
  cheap probes are tried in turn and the first hit wins.

A block is only cached when every query it needed answered. A probe that
fails - a timeout, a QLever error, a request shed under load - says nothing
about whether the link exists, so the block built around it is served but not
kept, and the next request for the record tries again. Caching it made a
moment of overload permanent: those records lost their links for good.

That is also why the probes are sheddable like any other query. They were
once exempt, so that a block could not be dropped halfway through, which let
every uncached record request add some 6-25 queries past the load limit.
"""

from __future__ import annotations

import asyncio
import hashlib
import json as stdlib_json
import time
import urllib.parse

import ujson as json

from qleverlux.enums import scope_for_class


#: How the sidecar (sparql_service/app.py) refuses a similarRecords seed it has no vector for.
#: QLever passes on the first 100 bytes of its answer, which is enough to hold this.
NO_VECTOR = "no vector in the index for"


#: How often QLever is asked again what index it holds, while the bitmap store waits to know.
STORE_RETRY_SECONDS = 5


def _short(error, limit=120):
    """An error on one line, cut short: QLever's messages can quote the whole query."""
    text = " ".join(str(error).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class HalService:
    def __init__(self, settings, catalogue, qlever, hal_cache, uris, vectors=None, store=None):
        self.settings = settings
        self.catalogue = catalogue
        self.qlever = qlever
        self.hal_cache = hal_cache
        self.uris = uris
        self.vectors = vectors
        #: The bitmap store, used instead of ``hal_cache`` when it is configured.
        self.store = store if store is not None and store.enabled else None
        self._store_lock = asyncio.Lock()
        self._store_tried = 0.0
        #: HAL queries in flight across every record this process is computing links for. Each
        #: record asks ``hal_concurrency`` at a time, but a results page fetches every set its
        #: objects belong to (90 for one page), all on the browser's one connection and so one
        #: worker: 360 queries against a queue of 64, and HAL shed itself, 10 of 10 relations
        #: at a time. Half the process's queue, so the rest is left for searches and facets;
        #: past it HAL waits here rather than being shed.
        max_open = getattr(qlever, "max_open", None)
        self._in_flight = asyncio.Semaphore(max(settings.hal_concurrency, max_open // 2)) if max_open else None
        self._href_templates = {}
        self._missing_lists = set()
        #: HAL relation -> scope, for the relations that only ask for records similar to this
        #: one: they have results exactly when the record has a vector in that scope.
        self.vector_links = {}
        for hal, info in getattr(catalogue, "hal_queries", {}).items():
            query = getattr(catalogue, "queries", {}).get(info.get("queryName"))
            if isinstance(query, dict) and {k: v for k, v in query.items() if k != "_scope"} == {
                "similarRecords": {"id": "URI-HERE"}
            }:
                self.vector_links[hal] = query.get("_scope") or info.get("scope")

    def _has_vector(self, hal, uri):
        """Whether a "more like this" relation has results, from the vector store alone; None
        when it has to be asked of QLever: not that kind of relation, no store to read, or a
        cosine cutoff set, which can leave a record that has a vector with no neighbours."""
        scope = self.vector_links.get(hal)
        if scope is None or self.vectors is None:
            return None
        if getattr(self.settings, "vector_min_score", 0) or getattr(self.settings, "vector_max_gap", 0):
            return None
        return self.vectors.has(scope, uri)

    async def _probe(self, qt):
        """Run one candidate query. A failure comes back as a result with no
        rows and an ``error``, which the caller must not take for "none"."""
        try:
            if self._in_flight is None:
                return await self.qlever.query(qt)
            async with self._in_flight:
                return await self.qlever.query(qt)
        except Exception as e:
            return {"results": [], "error": str(e), "status": 504}

    async def _related_list_hit(self, entry, uri):
        """(hit, error): whether any of a related list's probes finds something, and why the
        answer cannot be trusted (None when it can). A hit is conclusive whatever failed before
        it; a miss is only if no probe failed."""
        try:
            probes = self.catalogue.hal_related_list_tests[entry["scope"]][
                entry["relatedList"]
            ]
        except KeyError:
            # a gap in hal_links.json, the same for every record: said once, not per request
            missing = (entry["scope"], entry["relatedList"])
            if missing not in self._missing_lists:
                self._missing_lists.add(missing)
                print(f"Missing related list for {missing[0]} and {missing[1]}: that HAL link is never emitted")
            return False, None
        error = None
        for qt in probes:
            res = await self._probe(qt.replace("V_TARGET_URI", uri))
            if res["results"]:
                return True, None
            if "error" in res:
                error = error or res["error"]
        return False, error

    async def _exists(self, qt, uri):
        """(hit, error): whether a HAL relation's query has any row, and its error when it
        failed (None when it answered)."""
        res = await self._probe(qt.replace("URI-HERE", uri))
        if "error" in res:
            # the sidecar refusing a seed it has no vector for is an answer: nothing is similar
            return False, None if NO_VECTOR in str(res["error"]) else res["error"]
        return bool(res["results"]), None

    def _search_href(self, hal, uri):
        """The search URL a HAL relation points at, with the record filled in. The query is
        serialized and quoted once a relation: quoting works a character at a time, so the
        placeholder survives it and the quoted URI can be put in its place."""
        template = self._href_templates.get(hal)
        if template is None:
            info = self.catalogue.hal_queries[hal]
            jq = self.catalogue.queries[info["queryName"]]
            jqs = json.dumps(jq, separators=(",", ":"))
            template = self._href_templates[hal] = info["template"].replace("{q}", urllib.parse.quote(jqs))
        return template.replace("URI-HERE", urllib.parse.quote(uri))

    def _link(self, hal, qt, uri):
        href = qt["template"].replace("{id}", uri) if type(qt) is dict else self._search_href(hal, uri)
        return {"href": href, "_estimate": 1}

    # -- the bitmap store -----------------------------------------------------------------

    async def _generation(self):
        """What the store's bits were computed from: the loaded index, every query and probe a
        link is decided by, and the vector store where that decides some. Any of them changing
        makes the stored links stale.

        Not the link templates a related list's entry carries: they hold the deployment's own
        URI, and an href is built from them when served, so a change of host, port or scheme
        once emptied the store for nothing."""
        queries = {
            scope: {
                hal: {k: v for k, v in q.items() if k != "template"} if isinstance(q, dict) else q
                for hal, q in by_hal.items()
            }
            for scope, by_hal in self.catalogue.sparql_hal_queries.items()
        }
        parts = {
            "format": 1,
            "index": await self.qlever.index_identity(),
            "queries": queries,
            "probes": self.catalogue.hal_related_list_tests,
            "vectors": self.vectors.identity if self.vector_links and self.vectors is not None else "",
        }
        return hashlib.sha256(stdlib_json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()

    async def ready_store(self):
        """The bitmap store once it is known to be for this index and configuration, else None:
        not configured, or QLever cannot be asked yet what it holds, in which case nothing is
        read or kept (it is asked again, at most every few seconds)."""
        store = self.store
        if store is None or store.ready:
            return store
        async with self._store_lock:
            if store.ready:
                return store
            if time.monotonic() - self._store_tried < STORE_RETRY_SECONDS:
                return None
            self._store_tried = time.monotonic()
            try:
                relations = sorted(hal for by_scope in self.catalogue.sparql_hal_queries.values() for hal in by_scope)
                await store.prepare(await self._generation(), relations)
            except Exception as e:
                print(f"HAL store not usable yet ({e!r}); links are computed and not kept")
                return None
        return store

    async def _decide(self, hal, qt, uri, limit):
        """(hit, error) for one relation, taking one of the record's ``limit`` turns at QLever.
        A related list keeps its turn for all its probes: they are tried in order, cheapest
        guess first, so that the first hit ends them."""
        if type(qt) is dict:
            async with limit:
                return await self._related_list_hit(qt, uri)
        has_vector = self._has_vector(hal, uri)
        if has_vector is not None:
            return has_vector, None
        async with limit:
            return await self._exists(qt, uri)

    async def links(self, scope, identifier):
        """The ``_links`` block for one record, from cache or freshly computed."""
        # Where the data URI has no class, one identifier is several records
        # (Wikidata's Q2 is a place, a group and a concept), each with links
        # of its own
        key = identifier if self.uris.classed else f"{identifier}-{scope}"
        uri = self.uris.data_record(scope, identifier)
        hscope = scope_for_class(scope)
        relations = self.catalogue.sparql_hal_queries[hscope]

        store = await self.ready_store()
        if store is not None:
            known = store.get(key)
            if known is not None:
                return {hal: self._link(hal, qt, uri) for hal, qt in relations.items() if hal in known}
        elif self.store is None:
            cached = self.hal_cache.get(key)
            if cached is not None:
                return cached

        # The relations are independent, so a few are asked at once; the links are still put
        # together in the catalogue's order.
        limit = asyncio.Semaphore(max(1, self.settings.hal_concurrency))
        decided = await asyncio.gather(*(self._decide(hal, qt, uri, limit) for hal, qt in relations.items()))
        links = {}
        failed = {}
        for (hal, qt), (hit, error) in zip(relations.items(), decided):
            if error is not None:
                failed[hal] = error
            if hit:
                links[hal] = self._link(hal, qt, uri)

        if failed:
            # which relation and why: the shed or QLever exception line behind it can be far
            # away in the log, or (sheds are summarised every few seconds) not there at all
            why = "; ".join(f"{hal}: {_short(error)}" for hal, error in failed.items())
            print(f"HAL links for {key} incomplete, served, not cached: {len(failed)} of "
                  f"{len(relations)} relations failed ({why})")
        elif store is not None:
            store.put(key, links)
        elif self.store is None:  # a store that is configured but not ready keeps nothing anywhere
            await self.hal_cache.put(key, links)
        return links
