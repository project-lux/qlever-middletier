#!/usr/bin/env python
"""Golden responses: record what a running middle tier answers, check a later one against it.

For a change that must not alter any response (a faster record path, a different cache), where
the unit tests say nothing because the request path has none.

    python files/golden_responses.py record http://localhost:5051 golden.jsonl.gz --lmdb <record lmdb>
    python files/golden_responses.py check  http://localhost:5051 golden.jsonl.gz [--concurrency 8]

``record`` starts from a fixed spread of requests over every route (never /api/ai-translate: it
is not deterministic, and a hosted model bills for it), then follows the real data: the records
its searches return and a random sample of the record LMDB, each as the full record (twice, so
the HAL links are both computed and read from cache) and as both profiles, and then a sample of
the search, facet and related-list links those records carry in ``_links`` - the requests a
front end makes. The file holds the requests in order with each answer.

``check`` replays the file and reports every request whose status, body or caching headers
differ. Bodies are compared as parsed JSON, so key order, whitespace and escaping may change and
nothing else; how many were also byte-identical is reported for interest. The deployment's own
URI is replaced by a placeholder on the way in and out, so the check may run on another port.
``_timing`` is ignored. Requests that timed out while recording are skipped. ``--timings FILE``
also saves how long each kind of request took, to compare one version with another: restart
the middle tier and clear QLever's cache (``?cmd=clear-cache``) before each, or the later run
is answered from what the earlier one left.

Record with an empty HAL cache directory, and check both with an empty one (links computed) and
a filled one (links read): the answers must not depend on it. With ``--concurrency`` the same
answers are required under parallel load, where a shed request shows up as a difference.

Standard library only, plus ``lmdb`` for ``--lmdb``. tests/test_golden_responses.py runs the
check under pytest.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

#: Keys left out of the comparison wherever they appear: they change from run to run.
VOLATILE = {"_timing"}
#: Response headers compared: the ones a client or an HTTP cache in front acts on.
HEADERS = ("content-type", "cache-control", "etag", "expires", "last-modified", "vary", "content-encoding")

SCOPES = ("item", "work", "agent", "place", "concept", "set", "event")
UUID = "00000000-0000-4000-8000-000000000000"


# -- the deployment's URI <-> a placeholder ------------------------------------------------


def _forms(base):
    """The base URI as it appears in a response: plain, and URL-quoted inside a query."""
    base = base.rstrip("/")
    forms = [(base, "{MT}"), (urllib.parse.quote(base, safe="/"), "{MT_Q}"),
             (urllib.parse.quote(base, safe=""), "{MT_QQ}")]
    return [f for i, f in enumerate(forms) if f[0] not in [g[0] for g in forms[:i]]]


def to_placeholder(text, base):
    for form, placeholder in _forms(base):
        text = text.replace(form, placeholder)
    return text


def from_placeholder(text, base):
    for form, placeholder in _forms(base):
        text = text.replace(placeholder, form)
    return text


def scrub(obj):
    """The parsed body without the volatile keys."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    return obj


# -- one request ----------------------------------------------------------------------------


def _ascii(url):
    """Percent-encode what urllib refuses in a URL (spaces, quotes, non-ASCII), nothing else."""
    return re.sub(r"[^\x21-\x7e]|\"", lambda m: urllib.parse.quote(m.group()), url)


def fetch(base, path, timeout=180):
    """One GET as a golden entry. ``path`` is server-relative and uses the placeholders."""
    base = base.rstrip("/")
    url = _ascii(base + from_placeholder(path, base))
    started = time.monotonic()
    try:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                status, headers, raw = response.status, response.headers, response.read()
        except urllib.error.HTTPError as e:
            status, headers, raw = e.code, e.headers, e.read()
    except Exception as e:  # refused, reset, timed out: nothing to compare
        return {"path": path, "status": -1, "error": type(e).__name__, "seconds": round(time.monotonic() - started, 3)}
    text = to_placeholder(raw.decode("utf-8", "replace"), base)
    entry = {
        "path": path,
        "status": status,
        "headers": {h: headers[h] for h in HEADERS if headers.get(h)},
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "seconds": round(time.monotonic() - started, 3),
    }
    try:
        entry["json"] = scrub(json.loads(text))
    except ValueError:
        entry["text"] = text
    return entry


# -- comparing ------------------------------------------------------------------------------


def first_difference(a, b, where="$"):
    """Where two parsed bodies first differ, as a short description, or None."""
    if type(a) is not type(b):
        return f"{where}: {type(a).__name__} became {type(b).__name__}"
    if isinstance(a, dict):
        for k in a.keys() - b.keys():
            return f"{where}.{k}: missing"
        for k in b.keys() - a.keys():
            return f"{where}.{k}: added"
        for k in a:
            found = first_difference(a[k], b[k], f"{where}.{k}")
            if found:
                return found
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{where}: {len(a)} entries became {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f"{where}[{i}]")
            if found:
                return found
        return None
    if a != b:
        return f"{where}: {a!r:.120} became {b!r:.120}"
    return None


def differences(golden, now, headers=True):
    """Every way ``now`` differs from the ``golden`` entry for the same request."""
    out = []
    if now["status"] == -1:
        return [f"no response: {now.get('error')}"]
    if golden["status"] != now["status"]:
        out.append(f"status {golden['status']} became {now['status']}")
    if headers and golden["headers"] != now["headers"]:
        for h in sorted(golden["headers"].keys() | now["headers"].keys()):
            if golden["headers"].get(h) != now["headers"].get(h):
                out.append(f"header {h}: {golden['headers'].get(h)!r} became {now['headers'].get(h)!r}")
    if ("json" in golden) != ("json" in now):
        out.append("body: JSON became text" if "json" in golden else "body: text became JSON")
    elif "json" in golden:
        found = first_difference(golden["json"], now["json"])
        if found:
            out.append(f"body {found}")
    elif golden["text"] != now["text"]:
        out.append("body: text differs")
    return out


# -- the golden file ------------------------------------------------------------------------


def write_golden(path, meta, entries):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_golden(path):
    """(meta, entries)."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        meta = json.loads(fh.readline())["meta"]
        return meta, [json.loads(line) for line in fh if line.strip()]


# -- what to ask ----------------------------------------------------------------------------


def _url(route, **params):
    return f"{route}?{urllib.parse.urlencode(params)}" if params else route


def _q(query):
    return json.dumps(query, separators=(",", ":"), ensure_ascii=False)


#: (scope, query) pairs: free text, names, phrases, booleans, relationships, dates and numbers.
SEARCHES = [
    ("item", {"text": "painting"}),
    ("item", {"name": "landscape"}),
    ("item", {"text": '"still life"'}),
    ("item", {"AND": [{"text": "bronze"}, {"hasDigitalImage": 1}]}),
    ("item", {"producedBy": {"name": "rembrandt"}}),
    ("item", {"AND": [{"classification": {"name": "paintings"}}, {"producedDate": "1650-01-01T00:00:00", "_comp": ">="}]}),
    ("item", {"OR": [{"material": {"name": "silver"}}, {"material": {"name": "gold"}}]}),
    ("item", {"AND": [{"text": "portrait"}, {"NOT": [{"text": "woman"}]}]}),
    ("item", {"height": 100, "_comp": ">"}),
    ("item", {"memberOf": {"name": "collection"}}),
    ("work", {"text": "shakespeare"}),
    ("work", {"name": "hamlet"}),
    ("work", {"createdBy": {"name": "austen"}}),
    ("work", {"aboutConcept": {"name": "architecture"}}),
    ("work", {"AND": [{"text": "children's"}, {"language": {"name": "french"}}]}),
    ("work", {"aboutPlace": {"partOf": {"name": "italy"}}}),
    ("agent", {"text": "rembrandt"}),
    ("agent", {"name": "o'brien"}),
    ("agent", {"AND": [{"occupation": {"name": "painter"}}, {"nationality": {"name": "dutch"}}]}),
    ("agent", {"startAt": {"name": "new haven"}}),
    ("agent", {"startDate": "1800-01-01T00:00:00", "_comp": ">="}),
    ("agent", {"recordType": "group"}),
    ("agent", {"produced": {"classification": {"name": "paintings"}}}),
    ("place", {"text": "connecticut"}),
    ("place", {"name": "paris"}),
    ("place", {"partOf": {"name": "france"}}),
    ("place", {"partOf+": {"name": "france"}}),
    ("concept", {"text": "impressionism"}),
    ("concept", {"name": "art"}),
    ("concept", {"broader": {"name": "painting"}}),
    ("concept", {"broader+": {"name": "art"}}),
    ("set", {"text": "papers"}),
    ("set", {"name": "collection"}),
    ("set", {"aboutAgent": {"name": "yale"}}),
    ("event", {"text": "exhibition"}),
    ("event", {"name": "biennale"}),
    ("event", {"tookPlaceAt": {"name": "new haven"}}),
    ("event", {"carriedOutBy": {"name": "yale"}}),
    ("concept", {"similar": "impressionist landscape painting"}),
    ("place", {"similar": "ports on the mediterranean"}),
    # no `similar` beside another clause in an AND: that is sent as vec:mode "constrained", and
    # whether QLever then pushes the constraint to the sidecar depends on what its cache holds, so
    # the same request is a 504 one time and a 200 the next
    ("agent", {"OR": [{"similar": "dutch golden age painters"}, {"text": "amsterdam"}]}),
    ("agent", {"similarRecords": {"name": "rembrandt"}}),
    ("work", {"aboutConcept": {"similar": "astronomy"}}),
    ("multi", {"_scope": "multi", "OR": [{"_scope": "concept", "text": "exhibition"},
                                         {"_scope": "event", "text": "exhibition"}]}),
]

#: Sort keys tried on a scope's first searches, besides relevance.
SORTS = {
    "item": ["anySortName:asc", "itemProductionDate:desc", "itemHasDigitalImage:desc"],
    "work": ["anySortName:desc", "workCreationDate:asc"],
    "agent": ["anySortName:asc", "agentStartDate:desc"],
    "place": ["anySortName:asc"],
    "concept": ["anySortName:desc", "similarity:desc"],
    "set": ["anySortName:asc", "setCreationDate:desc"],
    "event": ["anySortName:asc", "eventStartDate:asc"],
    "multi": ["anySortName:asc", "archiveSortId:asc"],
}

#: Facets asked of a scope's first searches.
FACETS = {
    "item": ["itemTypeId", "itemMaterialId", "itemProductionDate", "itemHasDigitalImage", "itemProductionAgentId",
             "itemHeightDimensionValue", "itemRecordType", "responsibleUnits"],
    "work": ["workTypeId", "workLanguageId", "workCreationDate", "workAboutConceptId", "workCreationAgentId"],
    "agent": ["agentOccupationId", "agentNationalityId", "agentStartDate", "agentGenderId", "agentRecordType"],
    "place": ["placeTypeId", "placePartOfId"],
    "concept": ["conceptTypeId", "conceptPartOfId", "conceptRecordType"],
    "set": ["setTypeId", "setCreationDate", "setAboutConceptId"],
    "event": ["eventTypeId", "eventStartDate", "eventPlaceId", "eventAgentId"],
}

#: Simple string queries, as typed into the search box.
STRINGS = ["rembrandt", "children's books", '"still life" painting', "andy warhol soup", "the of and"]

CMS_TYPES = ["faq", "featured_block", "landing_page_image", "landing_page", "overlays", "page", "nosuchtype"]


def fixed_requests():
    """The requests that do not depend on what the data holds."""
    out = ["/api/stats", "/api/advanced-search-config"]
    used = {}
    for scope, query in SEARCHES:
        q = _q(query)
        nth = used[scope] = used.get(scope, 0) + 1
        out.append(_url(f"/api/search/{scope}", q=q))
        out.append(_url(f"/api/search-estimate/{scope}", q=q))
        if nth > 3:
            continue
        # paging: the next pages, a page crossing the 60-row window, the largest page
        for params in ({"page": 2}, {"page": 3}, {"page": 3, "pageLength": 25}, {"pageLength": 100},
                       {"page": 7, "pageLength": 10}, {"page": 5000}):
            out.append(_url(f"/api/search/{scope}", q=q, **params))
        for sort in SORTS.get(scope, []):
            out.append(_url(f"/api/search/{scope}", q=q, sort=sort))
            out.append(_url(f"/api/search/{scope}", q=q, sort=sort, page=2, pageLength=20))
        for name in FACETS.get(scope, []):
            out.append(_url(f"/api/facets/{scope}", q=q, name=name))
            out.append(_url(f"/api/facets/{scope}", q=q, name=name, page=2))
            out.append(_url(f"/api/facets/{scope}", q=q, name=name, sort="asc"))
    for scope in ("item", "agent", "concept"):
        for text in STRINGS:
            out.append(_url(f"/api/search/{scope}", q=text))
            out.append(_url(f"/api/search-estimate/{scope}", q=text))
            out.append(_url(f"/api/translate/{scope}", q=text))
    # the caller's mistakes: each has to stay the same error
    out += [
        _url("/api/search/item", q=_q({"nosuchfield": "x"})),
        _url("/api/search/item", q=_q({"text": "the"})),
        _url("/api/search/item", q="{not json"),
        _url("/api/search/item", q=_q({"text": "painting"}), pageLength=101),
        _url("/api/search/item", q=_q({"text": "painting"}), page=0),
        _url("/api/search/item", q=_q({"text": "painting"}), sort="nosuchsort:asc"),
        "/api/search/item",
        _url("/api/search/nosuchscope", q=_q({"text": "painting"})),
        _url("/api/search/multi", q=_q({"_scope": "multi", "text": "painting"})),
        _url("/api/search/multi", q=_q({"_scope": "multi", "OR": []})),
        _url("/api/search/item", q=_q({"producedBy": {"id": "not a uri"}})),
        _url("/api/search/item", q=_q({"similarRecords": {"id": "ftp://x/y"}})),
        _url("/api/facets/item", q=_q({"text": "painting"}), name="nosuchfacet"),
        _url("/api/facets/multi", q=_q({"text": "painting"}), name="itemTypeId"),
        _url("/api/facets/item", q=_q({"text": "painting"})),
        _url("/api/related-list/agent", name="nosuchlist", uri="{MT}/data/person/" + UUID),
        _url("/api/related-list/agent", name="relatedToAgent", uri="{MT}/data/person/" + UUID),
        _url("/api/related-list/agent", name="relatedToAgent", uri="{MT}/data/person/" + UUID, pageLength=1001),
        f"/data/person/{UUID}",
        f"/data/person/{UUID}?profile=name",
        f"/data/person/{UUID}?profile=nosuchprofile",
        "/data/person/not-a-uuid",
        f"/data/nosuchclass/{UUID}",
        "/api/nosuchroute",
    ]
    for node_type in CMS_TYPES:
        out.append(f"/jsonapi/node/{node_type}")
        out.append(f"/jsonapi/node/{node_type}?page[limit]=2&page[offset]=1")
    out.append(f"/jsonapi/node/page/{UUID}")
    return out


def lmdb_sample(path, n, rng, per_class=None):
    """Paths of ``n`` records at random keys of a uuid-keyed record LMDB, no class taking more
    than ``per_class`` of them. The class is read from the record's own ``id``."""
    import zlib

    import lmdb

    per_class = per_class or max(1, n // 3)
    env = lmdb.open(path, max_dbs=3, readonly=True, lock=False)
    db = env.open_db(b"data", dupsort=False)
    out, counts = [], {}
    with env.begin(db=db) as txn:
        cursor = txn.cursor()
        for _ in range(n * 40):
            if len(out) >= n:
                break
            if not cursor.set_range(rng.randbytes(16)):
                continue
            record = json.loads(zlib.decompress(cursor.value()))
            if "id" not in record:  # wrapped, as QLMT_LMDB_JSON_PATH unwraps
                record = next((v for v in record.values() if isinstance(v, dict) and "id" in v), {})
            parts = urllib.parse.urlsplit(record.get("id", "")).path.strip("/").split("/")
            if len(parts) != 3 or parts[0] != "data":
                continue
            path_ = "/" + "/".join(parts)
            if path_ in out or counts.get(parts[1], 0) >= per_class:
                continue
            counts[parts[1]] = counts.get(parts[1], 0) + 1
            out.append(path_)
    env.close()
    return out


def _server_path(uri):
    """An absolute ``{MT}`` URI from a response as a server-relative path, or None."""
    return uri[len("{MT}"):] if uri.startswith("{MT}/") else None


# -- record ---------------------------------------------------------------------------------


def record(args):
    rng = random.Random(args.seed)
    base = args.base.rstrip("/")
    entries, seen = [], set()

    def get(path, repeat=False):
        if path in seen and not repeat:
            return None
        entry = fetch(base, path, args.timeout)
        if path in seen:
            entry["repeat"] = True
        seen.add(path)
        entries.append(entry)
        if entry["seconds"] > 5 or entry["status"] == -1 or len(entries) % 100 == 0:
            print(f"{len(entries):6} {entry['status']:4} {entry['seconds']:8.2f}s {path[:150]}", flush=True)
        return entry

    records = []
    for path in fixed_requests():
        entry = get(path)
        items = (entry or {}).get("json", {})
        items = items.get("orderedItems", []) if isinstance(items, dict) else []
        if path.startswith("/api/search/"):
            for item in items[: args.records_per_search]:
                found = _server_path(item.get("id", "")) if isinstance(item, dict) else None
                if found and found not in records:
                    records.append(found)
    print(f"{len(entries)} fixed requests; {len(records)} records from their results", flush=True)
    if args.lmdb:
        records += [p for p in lmdb_sample(args.lmdb, args.sample, rng) if p not in records]
    print(f"{len(records)} records to fetch", flush=True)

    links = []
    for path in records:
        full = get(path)
        get(path, repeat=True)  # the HAL links again, from the cache this time
        get(path + "?profile=name")
        get(path + "?profile=results")
        hrefs = []
        body = (full or {}).get("json")
        for rel, link in (body.get("_links", {}) if isinstance(body, dict) else {}).items():
            href = link.get("href") if isinstance(link, dict) else None
            if rel != "self" and href and _server_path(href):
                hrefs.append(_server_path(href))
        links += rng.sample(hrefs, min(len(hrefs), args.links_per_record))
    print(f"{len(entries)} requests so far; following {len(links)} links", flush=True)

    for path in links:
        get(path)
        if path.startswith("/api/search/"):
            get(path.replace("/api/search/", "/api/search-estimate/", 1))
            if rng.random() < 0.25:
                get(path + "&page=2")
        elif path.startswith("/api/related-list/") and rng.random() < 0.25:
            get(path + "&page=2&pageLength=10")

    failed = sum(1 for e in entries if e["status"] == -1)
    meta = {"recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "base": base, "seed": args.seed,
            "requests": len(entries), "no_response": failed}
    write_golden(args.golden, meta, entries)
    statuses = {}
    for e in entries:
        statuses[e["status"]] = statuses.get(e["status"], 0) + 1
    print(f"wrote {len(entries)} requests to {args.golden}; statuses {dict(sorted(statuses.items()))}")
    return 0


# -- check ----------------------------------------------------------------------------------


def route_of(entry):
    """The kind of request, for timing: records by what was asked of them, the rest by route."""
    path = entry["path"]
    if path.startswith("/data/"):
        if "profile=" in path:
            return "record, " + path.rsplit("profile=", 1)[1] + " profile"
        return "record, full, again" if entry.get("repeat") else "record, full, first"
    for route in ("/api/search-estimate/", "/api/search/", "/api/facets/", "/api/related-list/", "/jsonapi/"):
        if path.startswith(route):
            return route.strip("/").split("/")[-1]
    return "other"


def timings(entries, fresh):
    """Seconds by kind of request: {kind: {n, median, p90, max, total}}, from a replay's answers."""
    by = {}
    for entry, now in zip(entries, fresh):
        by.setdefault(route_of(entry), []).append(now["seconds"])
    out = {}
    for kind, seconds in sorted(by.items()):
        seconds.sort()
        out[kind] = {"n": len(seconds), "median": seconds[len(seconds) // 2],
                     "p90": seconds[min(len(seconds) - 1, int(len(seconds) * 0.9))],
                     "max": seconds[-1], "total": round(sum(seconds), 3)}
    return out


def run_check(base, entries, concurrency=1, headers=True, timeout=180):
    """Replay ``entries``; returns (results, byte_identical, skipped, timings), results being
    ``(entry, [differences])`` for each request that got an answer when it was recorded."""
    usable = [e for e in entries if e["status"] != -1]
    if concurrency > 1:
        with ThreadPoolExecutor(concurrency) as pool:
            fresh = list(pool.map(lambda e: fetch(base, e["path"], timeout), usable))
    else:
        fresh = [fetch(base, e["path"], timeout) for e in usable]
    results = [(e, differences(e, now, headers)) for e, now in zip(usable, fresh)]
    same_bytes = sum(1 for e, now in zip(usable, fresh) if e["sha256"] == now.get("sha256"))
    return results, same_bytes, len(entries) - len(usable), timings(usable, fresh)


def check(args):
    meta, entries = read_golden(args.golden)
    if args.only:
        entries = [e for e in entries if args.only in e["path"]]
    started = time.monotonic()
    results, same_bytes, skipped, timed = run_check(
        args.base, entries, args.concurrency, not args.ignore_headers, args.timeout)
    elapsed = time.monotonic() - started
    failures = [(e, d) for e, d in results if d]
    for entry, found in failures[: args.show]:
        print(f"DIFFERENT {entry['path'][:200]}")
        for line in found:
            print(f"    {line}")
    if len(failures) > args.show:
        print(f"... and {len(failures) - args.show} more")
    if args.timings:
        print(f"{'ms':>30}{'n':>7}{'median':>9}{'p90':>9}{'max':>9}{'total s':>9}")
        for kind, t in timed.items():
            print(f"{kind:>30}{t['n']:7}{t['median'] * 1000:9.1f}{t['p90'] * 1000:9.1f}{t['max'] * 1000:9.1f}{t['total']:9.1f}")
        if args.timings != "-":
            with open(args.timings, "w") as fh:
                json.dump({"base": args.base, "concurrency": args.concurrency, "seconds": round(elapsed, 2),
                           "different": len(failures), "routes": timed}, fh, indent=1)
    print(f"{len(results)} requests replayed in {elapsed:.1f}s "
          f"(recorded {meta['recorded']}): {len(results) - len(failures)} identical, {len(failures)} different; "
          f"{same_bytes} byte-identical; {skipped} skipped (no response when recorded)")
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("record", "check"):
        p = sub.add_parser(name)
        p.add_argument("base", help="the middle tier, e.g. http://localhost:5051")
        p.add_argument("golden", help="the golden file (.jsonl.gz)")
        p.add_argument("--timeout", type=float, default=180, help="seconds to wait for one response")
    p = sub.choices["record"]
    p.add_argument("--lmdb", help="record LMDB (uuid keys) to sample records from")
    p.add_argument("--sample", type=int, default=150, help="records sampled from --lmdb")
    p.add_argument("--records-per-search", type=int, default=3, help="records fetched from each search's results")
    p.add_argument("--links-per-record", type=int, default=4, help="_links followed from each record")
    p.add_argument("--seed", type=int, default=1)
    p = sub.choices["check"]
    p.add_argument("--concurrency", type=int, default=1, help="requests in flight at once")
    p.add_argument("--ignore-headers", action="store_true", help="compare status and body only")
    p.add_argument("--only", help="replay only the requests whose path contains this")
    p.add_argument("--show", type=int, default=40, help="differences to print")
    p.add_argument("--timings", metavar="FILE", help="print seconds by kind of request, and save them as JSON "
                   "to compare versions (- prints only)")
    args = parser.parse_args(argv)
    return record(args) if args.command == "record" else check(args)


if __name__ == "__main__":
    sys.exit(main())
