"""Compute the HAL links of the most linked-to records ahead of time, into the bitmap store.

    python -m qleverlux.preload [--top 5000] [--concurrency 8] [--stop-below MS] [--replace]

Run it after a data load, from the instance directory, with the same configuration as the
server: the store keeps links only for the index, HAL queries and vector store they were
computed from, and a run configured differently would empty the server's store. That is
refused when the store holds links, unless ``--replace`` says it is meant.

A record's links are computed the first time it is viewed and then kept, which costs a random
record about 45 ms of QLever's time and a hub - a concept like "Books" or "English language",
a place like "United States" - several hundred, more than ten times as much. The hubs are
the records with the most incoming links, which one query lists: every object in the index,
counted and ranked (about 11 s for LUX's 1.2 billion triples). Records are taken in rank
order; any whose links are already stored are skipped, so a second run costs little.

It is meant to run alone, so it keeps QLever as busy as QLever will go: 8 records at once,
each asking QLMT_HAL_CONCURRENCY (4) relations at a time, with the client's own limits raised to
match (``flat_out``) so that none of its queries is shed. On the local LUX QLever (20 threads,
18 cores) 32 queries in flight kept 11.6 cores busy and did 2,000 hubs in 81 s; 64 or 128 kept
fewer busy (8.9) and took 104 s, so more is slower.

``--stop-below MS`` ends the run early once the median time of the last 50 records computed
falls below MS. That time includes waiting behind the run's own queries, so set it for the
concurrency it runs at; from rank 100 to 2,000 of LUX it hardly changes.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time

from qleverlux.clients.qlever import TSV
from qleverlux.enums import CLASS_TO_SCOPE

#: Every object in the index by how many triples point at it. Not filtered to record URIs in
#: SPARQL: that made QLever test the string of each of 224 million objects and timed out at
#: 60 s. Literals and vocabulary IRIs in the list are dropped below instead.
RANKING = "SELECT ?o (COUNT(*) AS ?n) WHERE {{ ?s ?p ?o }} GROUP BY ?o ORDER BY DESC(?n) LIMIT {limit}"
#: Ranked rows asked for a record wanted: about 3 in 4 of the top objects are records.
OVERFETCH = 2
WINDOW = 50


def ranked_records(rows, uris, top):
    """[(record class, identifier, incoming links)] for the first ``top`` record URIs in the
    ranking rows, in rank order. Anything that is not a record of a class with HAL links -
    a literal, a vocabulary IRI - is skipped."""
    out = []
    for row in rows:
        if len(out) >= top:
            break
        iri, count = row[0], row[1]
        if not isinstance(iri, str) or iri.startswith('"'):
            continue
        m = uris.data_pattern.fullmatch(iri)
        if m is None or m["cls"] not in CLASS_TO_SCOPE:
            continue
        out.append((m["cls"], m["id"], count))
    return out


class RollingStop:
    """Says when the median of the last ``window`` times falls below ``threshold`` seconds;
    never, with a threshold of 0."""

    def __init__(self, threshold, window=WINDOW):
        self.threshold = threshold
        self.window = window
        self.times = []

    def add(self, seconds) -> bool:
        self.times.append(seconds)
        recent = self.times[-self.window:]
        return bool(self.threshold) and len(recent) == self.window and statistics.median(recent) < self.threshold


def _summary(results, started, ranked, known, stopped_at):
    computed = [r for r in results if r["seconds"] is not None]
    stored = sum(r["stored"] for r in computed)
    print(f"\n{len(ranked)} records ranked; {known} already stored; {len(computed)} computed "
          f"({stored} stored, {len(computed) - stored} incomplete: a query failed, not kept) "
          f"in {time.monotonic() - started:.0f} s" + (f"; stopped at rank {stopped_at}" if stopped_at else ""))
    if not computed:
        return
    print(f"{'ranks':>14}{'records':>9}{'median ms':>11}{'p90 ms':>9}{'max ms':>9}{'incoming links':>22}")
    for lo, hi in ((0, 100), (100, 1000), (1000, 5000), (5000, 20000), (20000, 10 ** 9)):
        band = [r for r in computed if lo <= r["rank"] < hi]
        if not band:
            continue
        ms = sorted(r["seconds"] * 1000 for r in band)
        links = [r["incoming"] for r in band]
        print(f"{f'{lo + 1}-{min(hi, len(ranked))}':>14}{len(band):9}{statistics.median(ms):11.0f}"
              f"{ms[min(len(ms) - 1, int(len(ms) * 0.9))]:9.0f}{ms[-1]:9.0f}{f'{max(links):,}-{min(links):,}':>22}")


async def preload(mt, top, concurrency, stop_below, replace) -> int:
    settings, store, hal = mt.settings, mt.hal_store, mt.hal
    if not store.enabled:
        print("QLMT_HAL_STORE is not set: there is nowhere to keep the links")
        return 2
    if not mt.uris.classed:
        print("Record URIs here have no class in them (QLMT_RECORD_PATH has no {class}), "
              "so a ranked URI cannot say which record it is")
        return 2

    # The generation is checked before the store is prepared, which would empty one that differs.
    mt.qlever.connect()
    mt.vectors.connect()
    generation = await hal._generation()
    store.open()
    stored_generation, stored_count = store.stored()
    if stored_generation not in (None, generation) and stored_count and not replace:
        print(f"The store holds links for {stored_count:,} records computed from another index, HAL "
              "configuration or vector store than this one. Is this run configured as the server is? "
              "--replace empties it.")
        return 3
    await mt.start()
    if not store.ready:
        print("The store could not be made ready (see above)")
        return 2

    started = time.monotonic()
    print(f"Ranking records by incoming links (top {top:,}) ...", flush=True)
    res = await mt.qlever.query(RANKING.format(limit=top * OVERFETCH), sheddable=False, fmt=TSV)
    if "error" in res:
        print(f"The ranking query failed: {res['error']}")
        return 1
    ranked = ranked_records(res["results"], mt.uris, top)
    print(f"{len(ranked):,} records ranked in {time.monotonic() - started:.0f} s; "
          f"incoming links {ranked[0][2]:,} down to {ranked[-1][2]:,}" if ranked else "no records ranked", flush=True)

    stop = RollingStop(stop_below / 1000)
    results, known, stopped_at = [], 0, None
    limit = asyncio.Semaphore(concurrency)
    halt = asyncio.Event()

    async def one(rank, cls, identifier, incoming):
        async with limit:
            if halt.is_set():
                return
            t = time.monotonic()
            await hal.links(cls, identifier)
            seconds = time.monotonic() - t
        results.append({"rank": rank, "incoming": incoming, "seconds": seconds,
                        "stored": store.get(identifier) is not None})
        if stop.add(seconds) and not halt.is_set():
            nonlocal stopped_at
            stopped_at = rank + 1
            halt.set()
        if len(results) % 250 == 0:
            print(f"  {len(results):,} computed, rank {rank + 1:,} ...", flush=True)

    tasks = []
    for rank, (cls, identifier, incoming) in enumerate(ranked):
        if store.get(identifier) is not None:
            known += 1
            continue
        tasks.append(one(rank, cls, identifier, incoming))
    await asyncio.gather(*tasks)
    await store.flush()
    _summary(results, started, ranked, known, stopped_at)
    store.mark_preloaded({"top": top, "ranked": len(ranked), "computed": len(results),
                          "stored": store.count(), "stopped_at": stopped_at,
                          "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return 0


def flat_out(settings, concurrency):
    """The settings with the client's own limits raised to what the run puts in flight: it runs
    alone, so QLever should be kept busy, and a query shed by our own limit would leave that
    record's links incomplete."""
    in_flight = concurrency * settings.hal_concurrency
    return settings.model_copy(update={
        "max_qlever_connections": max(settings.max_qlever_connections, in_flight),
        "max_qlever_requests": max(settings.max_qlever_requests, 2 * in_flight),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--top", type=int, default=5000, help="records to compute, by incoming links")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="records at once; each asks QLMT_HAL_CONCURRENCY of its relations at a time")
    parser.add_argument("--stop-below", type=float, default=0, metavar="MS",
                        help=f"stop once the median of the last {WINDOW} records is under this; 0 runs through --top")
    parser.add_argument("--replace", action="store_true",
                        help="empty a store computed from another index or configuration")
    args, rest = parser.parse_known_args(argv)

    from qleverlux.app import MiddleTier
    from qleverlux.settings import load_settings

    settings = flat_out(load_settings(rest), max(1, args.concurrency))

    async def run():
        mt = MiddleTier(settings)
        try:
            return await preload(mt, args.top, max(1, args.concurrency), args.stop_below, args.replace)
        finally:
            await mt.aclose()

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
