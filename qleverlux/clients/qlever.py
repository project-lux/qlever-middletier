"""The QLever SPARQL client.

One class wrapping both HTTP backends. httpx (HTTP/2) is the default; aiohttp
is kept because it was the original and is useful for comparison. Callers only
see ``await client.query(text)`` and never learn which one is in use.

Two behaviours worth knowing about:

* Every successful query is memoized with ``alru_cache`` keyed on the query
  text (and the result format asked for), QLMT_QLEVER_CACHE_SIZE of them per process. This is why pagination is issued at offsets rounded down to a multiple
  of 60 - nearby pages then share a cache entry and the exact page is sliced
  out in Python. Failures (timeouts, QLever errors, shed requests) are never
  cached: one slow first attempt must not fail that query until it is evicted.
  The cache is emptied when ``apply_update`` patches the deployment: with an LMDB
  record store, the client watches the overlay ``apply_update`` writes beside it
  (``clients/overlay.py``, at most one ``os.stat`` a second) and clears the cache
  when it changes, so a process does not serve answers from before an update.
* A query that has to go to QLever waits for one of ``max_qlever_connections``;
  cached results never wait. Waiters are served by priority (search before
  records and related lists before facets, ``HIGH``/``NORMAL``/``LOW``), in
  arrival order within one. A query is shed (a 504-ish stub) when it has waited
  ``qlever_queue_timeout`` seconds, or when ``max_qlever_requests`` are already
  running or waiting and none of those waiting is less urgent; if one is, the
  latest such is shed in its place. Both limits are for the whole
  deployment: a worker process takes its share. Shedding was once the only
  limit, at 16 a process, and checked before the cache: the burst of queries
  one results page makes lost its search on a cold cache. ``sheddable=False``
  waits however long it takes; only the preload ranking query uses it (HAL
  generation once did, and so bypassed the limit for every uncached record).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import heapq
import itertools
import json
import time

import aiohttp
import httpx
from async_lru import alru_cache

from qleverlux.clients.overlay import watcher_for


#: Result formats a caller can ask for. JSON (``application/sparql-results+json``) is the default:
#: it carries the total size (QLever's ``meta``), which facets and HAL counts read, and honours
#: ``send``. TSV is for related lists: on a QLever cache miss their queries cost 17-65 ms as TSV
#: and 360-900 ms as either JSON format (the two that report the total size), with identical rows,
#: and they need neither the total nor ``send`` (they carry their own LIMIT). TSV only suits
#: results without literals: QLever writes a tab inside a literal as a space. Measured with
#: files/qlever_serialization_eval.py.
JSON = "json"
TSV = "tsv"
ACCEPT = {JSON: "application/sparql-results+json", TSV: "text/tab-separated-values"}


def headers_for(fmt: str) -> dict:
    """``identity`` because both HTTP clients otherwise ask for gzip, and QLever obliges: it
    compressed every result and we decompressed it, CPU on both sides on what is almost always a
    local link, for results capped at ``send`` rows."""
    return {"Accept": ACCEPT[fmt], "Accept-Encoding": "identity"}


def _coerce(value: str, datatype: str):
    """A typed literal: int and decimal become numbers, any other type its bare lexical form."""
    if datatype.endswith("int"):
        return int(value)
    if datatype.endswith("decimal"):
        return float(value)
    return value


_warned_no_total = False


def process_sparql_json(ret: dict) -> dict:
    """Unwrap ``application/sparql-results+json`` into the plain result dict: IRIs bare, int and
    decimal literals as numbers, other typed literals as their lexical form, plain literals kept
    quoted (with any ``@lang``), unbound as None - exactly what ``process_qlever_results`` gave.
    ``total`` and ``time`` come from QLever's ``meta``, which needs its runtime setting
    ``sparql-results-json-with-time`` (on by default)."""
    global _warned_no_total
    if "exception" in ret:
        return {"results": [], "total": 0, "time": "unknown", "variables": [], "error": ret["exception"]}
    names = ret["head"]["vars"]
    rows = []
    for binding in ret["results"]["bindings"]:
        row = []
        for name in names:
            term = binding.get(name)
            if term is None:
                row.append(None)
            elif term["type"] == "uri":
                row.append(term["value"])
            elif term["type"] == "bnode":
                row.append("_:" + term["value"])
            elif "datatype" in term:
                row.append(_coerce(term["value"], term["datatype"]))
            else:
                lang = term.get("xml:lang")
                row.append(f'"{term["value"]}"' + (f"@{lang}" if lang else ""))
        rows.append(row)
    meta = ret.get("meta", {})
    total = meta.get("result-size-total")
    if total is None:
        if not _warned_no_total:
            print("QLever sent no result-size-total: is sparql-results-json-with-time off? "
                  "Totals fall back to the rows sent, so facet totals stop at send.")
            _warned_no_total = True
        total = len(rows)
    time = f"{meta['query-time-ms']}ms" if "query-time-ms" in meta else "unknown"
    return {"results": rows, "total": total, "time": time, "variables": ["?" + n for n in names]}


def _tsv_term(cell: str):
    if cell == "":
        return None
    if cell[0] == "<" and cell[-1] == ">":
        return cell[1:-1]
    if cell[0] == '"':
        if cell[-1] == ">" and '"^^<' in cell:
            lexical, datatype = cell[:-1].rsplit('"^^<', 1)
            return _coerce(lexical[1:], datatype)
        return cell
    if cell.startswith("_:"):
        return cell
    try:  # QLever writes numbers bare in TSV
        return int(cell)
    except ValueError:
        pass
    try:
        return float(cell)
    except ValueError:
        return cell


def process_tsv(text: str) -> dict:
    """Unwrap ``text/tab-separated-values`` into the same dict. TSV carries no total, so ``total``
    is the rows received."""
    lines = text.split("\n")
    names = lines[0].split("\t") if lines and lines[0] else []
    rows = [[_tsv_term(cell) for cell in line.split("\t")] for line in lines[1:] if line]
    return {"results": rows, "total": len(rows), "time": "unknown", "variables": names}


def process_results(status: int, text: str, fmt: str) -> dict:
    """A response body as the plain result dict. QLever reports an error as JSON with an
    ``exception`` whatever format was asked for; a body that is not JSON either raises."""
    if fmt == TSV and status == 200:
        return process_tsv(text)
    return process_sparql_json(json.loads(text))


def process_qlever_results(ret):
    """Unwrap ``application/qlever-results+json`` into a plain result dict.

    No longer requested: its query-plan tree made related-list and HAL responses 24-30 times the
    size of SPARQL JSON. Kept as the reference files/qlever_serialization_eval.py checks the other
    formats against.
    """
    results = {"results": []}
    results["total"] = ret.get("resultSizeTotal", 0)
    results["time"] = ret.get("time", {}).get("total", "unknown")
    results["variables"] = ret.get("selected", [])
    if ret["status"] == "ERROR":
        results["error"] = ret["exception"]
    for r in ret.get("res", []):
        r2 = []
        for i in r:
            if i is None:
                r2.append(None)
            elif i[0] == "<" and i[-1] == ">":
                r2.append(i[1:-1])
            elif "^^<" in i and i[-1] == ">":
                val, dt = i[:-1].rsplit("^^<", 1)
                val = val[1:-1]
                if dt.endswith("int"):
                    r2.append(int(val))
                elif dt.endswith("decimal"):
                    r2.append(float(val))
                else:
                    r2.append(val)
            else:
                r2.append(i)
        results["results"].append(r2)
    return results


#: Returned instead of querying when too many requests are already in flight.
SHED_RESPONSE = {
    "total": -1,
    "results": [],
    "error": "Too many open requests",
    "status": 504,
}


class _QueryFailed(Exception):
    """Carries a failure result out of the cached call, so it is not cached."""

    def __init__(self, result):
        super().__init__(result.get("error"))
        self.result = result


#: Priorities for the connection queue, most urgent first. A results page asks for its search,
#: seven tab estimates, a dozen facets and then each result's record at once; the search is what
#: the reader is waiting for and the facets fill in beside it.
HIGH = 0  # search results and their counts (search-estimate shares the count query)
NORMAL = 1  # records' HAL links, related lists, everything not marked otherwise
LOW = 2  # facets

#: The priority a query is queued at. A contextvar rather than an argument to the cached call,
#: so it is not part of the cache key: async-lru starts each call as a task, which copies the
#: context it was started in. A query already running or queued keeps the priority it began with.
_priority = contextvars.ContextVar("qlever_priority", default=NORMAL)


class _Evicted(Exception):
    """A queued query given up to make room for a more urgent one."""


class PriorityGate:
    """A semaphore whose waiters are served most urgent first, and in arrival order within one
    priority. A released slot goes straight to the next waiter, so none can jump the queue."""

    def __init__(self, slots: int):
        self.free = slots
        self._waiting = []  # heap of [priority, arrival, future, evictable]
        self._arrivals = itertools.count()

    async def acquire(self, priority: int, evictable: bool = True):
        if self.free and not self._waiting:
            self.free -= 1
            return
        entry = [priority, next(self._arrivals), asyncio.get_running_loop().create_future(), evictable]
        heapq.heappush(self._waiting, entry)
        try:
            await entry[2]
        except BaseException:
            fut = entry[2]
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                self.release()  # granted a slot just as it was cancelled: pass it on
            elif entry in self._waiting:
                self._waiting.remove(entry)
                heapq.heapify(self._waiting)
            raise

    def release(self):
        while self._waiting:
            fut = heapq.heappop(self._waiting)[2]
            if not fut.done():
                fut.set_result(None)
                return
        self.free += 1

    def evict(self, priority: int) -> bool:
        """Shed the latest arrival among the waiters less urgent than ``priority``, if any."""
        less_urgent = [e for e in self._waiting if e[0] > priority and e[3] and not e[2].done()]
        if not less_urgent:
            return False
        victim = max(less_urgent, key=lambda e: (e[0], e[1]))
        self._waiting.remove(victim)
        heapq.heapify(self._waiting)
        victim[2].set_exception(_Evicted())
        return True


class QLeverClient:
    """Talks SPARQL to QLever over httpx or aiohttp."""

    def __init__(self, settings):
        self.settings = settings
        self.endpoint = settings.sparql_endpoint
        self.use_httpx = settings.use_httpx
        # the limits are the deployment's; this process's share of them under several workers
        self.max_open = settings.per_process(settings.max_qlever_requests)
        self.max_connections = settings.per_process(settings.max_qlever_connections)
        self.queue_timeout = settings.qlever_queue_timeout or None
        #: queries to QLever running or waiting for a connection; ``max_open`` of them at most
        self.open_requests = 0
        # as many as the httpx pool holds, so a query never waits in the pool as well
        self._connections = PriorityGate(self.max_connections)
        self.shed = 0
        self._shed_logged = (0.0, 0)
        self.client = None
        # One cache per client, sized from the settings: as a decorator on the methods it was
        # fixed at 500 entries when the class was defined.
        fetch = self._query_httpx if self.use_httpx else self._query_aiohttp
        self._fetch = alru_cache(maxsize=settings.qlever_cache_size)(fetch)
        #: the record store's overlay, whose change means apply_update has patched QLever too
        self._updates = watcher_for(settings)

    def connect(self):
        """Open the connection pool. Must run inside the event loop."""
        if self.client is not None:
            return
        settings = self.settings
        wait = f"{self.queue_timeout:g}s" if self.queue_timeout else "unlimited"
        print(f"Connecting to QLever: {self.endpoint} (this process: {self.max_connections} connections, "
              f"queueing up to {self.max_open} requests, {wait} wait)")
        if self.use_httpx:
            limits = httpx.Limits(max_connections=self.max_connections)
            timeout = httpx.Timeout(
                settings.qlever_timeout,
                connect=2,
                read=settings.qlever_timeout - 1,
            )
            self.client = httpx.AsyncClient(
                http2=True, verify=False, timeout=timeout, limits=limits
            )
        else:
            timeout = aiohttp.ClientTimeout(
                connect=2,
                total=settings.qlever_timeout,
                sock_read=settings.qlever_timeout - 1,
            )
            self.client = aiohttp.ClientSession(timeout=timeout)

    async def aclose(self):
        if self.client is None:
            return
        if self.use_httpx:
            await self.client.aclose()
        else:
            await self.client.close()
        self.client = None

    async def index_identity(self) -> dict:
        """What tells one loaded index from another: QLever's counts of what it holds and the
        code that built it. Raises if QLever does not say; for caches computed from the index."""
        if self.client is None:
            self.connect()
        if self.use_httpx:
            stats = (await self.client.get(self.endpoint, params={"cmd": "stats"})).json()
        else:
            async with self.client.get(self.endpoint, params={"cmd": "stats"}) as response:
                stats = json.loads(await response.text())
        identity = {k: stats[k] for k in sorted(stats) if k == "git-hash-index" or k.startswith("num-")}
        if "num-triples-normal" not in identity:
            raise ValueError(f"QLever's stats do not describe an index: {str(stats)[:200]}")
        return identity

    def query(self, q, sheddable=True, fmt=JSON, priority=NORMAL):
        """Run a SPARQL query. Returns a coroutine; successful results are cached (per format).

        ``fmt`` is :data:`JSON` unless the caller knows :data:`TSV` suits its query (see there).
        ``priority`` (:data:`HIGH`, :data:`NORMAL`, :data:`LOW`) is its place in the queue for a
        connection, if it has to wait for one."""
        if self.client is None:
            self.connect()
        return self._query(q, sheddable, fmt, priority)

    def _forget_if_updated(self):
        """Empty the cache when ``apply_update`` has applied an update since it was filled."""
        if self._updates is not None and self._updates.changed():
            self._fetch.cache_clear()
            print(f"QLever answers cache cleared: {self._updates.path} changed (an update is being applied)")

    async def _query(self, q, sheddable, fmt, priority):
        self._forget_if_updated()
        token = _priority.set(priority)
        try:
            return await self._fetch(q, fmt, sheddable)
        except _QueryFailed as failed:
            return failed.result
        finally:
            _priority.reset(token)

    @contextlib.asynccontextmanager
    async def _connection(self, sheddable):
        """Hold one of this process's QLever connections, waiting in line for it, most urgent
        first. Inside the cached call, so a cached result never queues or is shed, and a shed
        query (raised as ``_QueryFailed``) is not cached: it must not keep answering "Too many
        open requests". A full queue makes room for a query by shedding a less urgent one."""
        priority = _priority.get()
        if sheddable and self.open_requests >= self.max_open and not self._connections.evict(priority):
            raise self._shed("queue full")
        # decremented in ``finally``, as the in-flight count below has to be
        self.open_requests += 1
        try:
            try:
                async with asyncio.timeout(self.queue_timeout if sheddable else None):
                    await self._connections.acquire(priority, evictable=sheddable)
            except TimeoutError:
                raise self._shed(f"waited {self.queue_timeout:g}s") from None
            except _Evicted:
                raise self._shed("made room for a more urgent query") from None
            try:
                yield
            finally:
                self._connections.release()
        finally:
            self.open_requests -= 1

    def _shed(self, why):
        """A shed query, logged at most every ten seconds: one line per query floods under load,
        and none hid that searches were being shed at all."""
        self.shed += 1
        now = time.monotonic()
        last, count = self._shed_logged
        if now - last >= 10:
            print(f"QLever queue: shed {self.shed - count} queries ({why}; "
                  f"{self.open_requests} running or queued, {self.max_connections} connections)")
            self._shed_logged = (now, self.shed)
        return _QueryFailed(dict(SHED_RESPONSE))

    def _failure(self, q, e, response=None):
        print("--- Qlever Exception ---")
        print(q)
        # httpx timeouts carry no message, which used to surface as "error": ""
        message = str(e) or f"{type(e).__name__} after {self.settings.qlever_timeout}s"
        # QLever answers some refusals in plain text, e.g. a timeout above its own TIMEOUT;
        # the JSON decode error alone would hide why (httpx only: aiohttp's text is a coroutine)
        body = getattr(response, "text", None)
        if isinstance(body, str) and body.strip():
            message = f"{message}: {body.strip()[:500]}"
        print(message)
        status = response.status_code if response is not None else 0
        return _QueryFailed({"total": 0, "results": [], "error": message, "status": status})

    @staticmethod
    def _checked(results):
        """QLever answered, but with an error (bad query, a SERVICE that failed): not cached either."""
        if "error" in results:
            raise _QueryFailed(results)
        return results

    def _form(self, q):
        """The POST body. ``timeout`` makes QLever itself stop when we stop waiting: without it a
        query we have given up on runs on to the server's own TIMEOUT, and a retry runs beside it.
        QLever refuses a timeout above its configured TIMEOUT unless given the access token, so
        QLMT_QLEVER_TIMEOUT must not exceed the Qleverfile's."""
        return {"query": q, "send": 60, "timeout": f"{self.settings.qlever_timeout}s"}

    # open_requests is decremented in ``finally`` (``_connection``): a request cancelled
    # mid-flight (async-lru cancels a shared call once every caller has gone; a client
    # disconnect can cancel the handler) raises CancelledError, which ``except Exception`` does
    # not see. Missed, each one left the count a step higher until every sheddable query was shed.

    async def _query_aiohttp(self, q, fmt=JSON, sheddable=True):
        response = None
        async with self._connection(sheddable):
            try:
                async with self.client.post(
                    self.endpoint,
                    data=self._form(q),
                    headers=headers_for(fmt),
                ) as response:
                    results = process_results(response.status, await response.text(), fmt)
            except Exception as e:
                raise self._failure(q, e, response) from e
        return self._checked(results)

    async def _query_httpx(self, q, fmt=JSON, sheddable=True):
        response = None
        async with self._connection(sheddable):
            try:
                response = await self.client.post(
                    self.endpoint,
                    data=self._form(q),
                    headers=headers_for(fmt),
                )
                results = process_results(response.status_code, response.text, fmt)
            except Exception as e:
                raise self._failure(q, e, response) from e
        return self._checked(results)
