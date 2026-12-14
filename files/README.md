# files/

Scripts and configuration that sit beside the middle tier rather than inside it. Nothing in
`qleverlux/` imports from here. Run the scripts from the repository root (`python files/<name>.py`)
unless a script says otherwise. Each one's docstring has its full usage; this is the map.

## QLever setup

| File | What it is |
| --- | --- |
| `Qleverfile` | The canonical index and server settings for [qlever-control](https://github.com/ad-freiburg/qlever-control): data source, the `<scope>Words` materialized views (the 14/5/1 relevance weights), memory, cache and timeout. `ACCESS_TOKEN` comes from `QLEVER_ACCESS_TOKEN` in the environment, so every `qlever` command needs that set. Never write a token into the file: the repository is public. |
| `Qleverfile.build` | For the short-lived 64 GB server that builds the indexes, which are then moved to the cheaper server behind the middle tier. Compared with `Qleverfile`: a different S3 prefix, `pigz` instead of `gzcat`, on-disk-compressed vocabulary, larger index batches, 45 GB of memory instead of 80 GB, and no `TEXT_INDEX` setting. |
| `Qleverfile-ui.yml` | Backend configuration for the QLever UI (the `lux` backend at `localhost:7010`, with its autocompletion queries). |
| `lux.settings.json` | Index-builder settings for running `IndexBuilderMain` by hand, as `README.md` and `docs/installing_qlever.md` describe. Its `ascii-prefixes-only` is `false`; the Qleverfiles say `true`. |
| `usearch-view-ram-buffer.patch` | Applied to a USearch checkout at `840374af` so the vector sidecar can serve its graph in place. Drop it once upstream has `view_ram_buffer`. |

## Data loading

| Script | What it does |
| --- | --- |
| `load-json-to-postgres.py` | Loads record JSON into the PostgreSQL `lux_data_cache` table. `--init` creates the table. `N` (0-11) loads every 12th `*.jsonl.gz` (or `*.jsonl`) file in the current directory, starting at file N, so 12 copies can run in parallel. Each line must be `{"json": <record>}`, and the key is the last segment of the record's `id`. The connection (user and database `ubuntu`) is hard-coded. |
| `snapshot_cms.py` | Fetches the six Drupal node types the front end reads and writes them to `<cms-path>/node/<type>.json`, for the `/jsonapi` stub (`services/cms.py`). Defaults to `./cms`. |
| `strip_records.py` | Copies a record LMDB without its item and work records (about 60M), for vector builds of agents, places, concepts, events and sets, which never read them. Needs only `lmdb`. |

## Query translation and config

| Script | What it does |
| --- | --- |
| `tester.py` | REPL: type a simple query string or LUX JSON and it prints the SPARQL the translator makes (`python files/tester.py work`; default scope `item`). Needs no QLever, database or server. The fastest check on a translator change. |
| `derive_from_upstream.py` | Regenerates `queries/*.json` and most of `config/` from `../lux-middletier` and `../lux-marklogic`. A dry run by default. `--write` applies the changes, `--check` exits 1 when out of date, `--prune` deletes queries dropped upstream, and `--base-dir` updates a deployed instance. It runs upstream JavaScript through `node`, so only point it at checkouts you trust. See `config/README.md` and the "Regenerating the derived config" section of `CLAUDE.md`. |

## Verifying and measuring the middle tier

| Script | What it does |
| --- | --- |
| `golden_responses.py` | `record` captures what a running middle tier answers over a fixed spread of requests on every route, plus records and links it finds in the data. `check` replays the capture against another instance and reports any difference in status, body (as parsed JSON) or caching headers. Use it for changes that must leave every response as it was. `--timings` saves per-request times to compare versions. |
| `qlever_serialization_eval.py` | Compares every result format and encoding QLever offers on the middle tier's own queries: warm, on a cache miss (`--cold`) and under concurrency, checking that each one parses to the same rows. It is why the middle tier asks for SPARQL JSON, and TSV for related lists, instead of `application/qlever-results+json`. |

## Vector similarity research

These run in the vector venv (`../vectors/.venv/bin/python`, `requirements-vectors.txt`), not the
middle tier's. Several were used to choose the settings `lux_embed index` builds with.

| Script | What it does |
| --- | --- |
| `similarity_cutoffs.py` | Prints the similarity score curve for given texts, what each candidate `vec:topK` / `vec:minScore` / `vec:maxGap` would keep, and optionally the names at each rank. `--through` goes via QLever when the sidecar is only reachable from its host, and `--recall` checks the HNSW walk against exact scoring. |
| `graph_quantization.py` | Recall of smaller HNSW graphs (bf16, e4m3, i8, b1, fewer dimensions, or a learned projection) against exact cosine, with the sidecar's rerank. |
| `learn_projection.py` | Learns a linear map that shrinks vectors for the graph while keeping each search's true neighbours in the rerank pool. `--epochs 0` saves query-aware PCA. The output feeds `lux_embed index --projection`. |
| `ivf_recall.py` | The same measurement as `graph_quantization.py` for an IVF index (centres in memory, clusters on disk). Needs `faiss-cpu`. |
| `encode_benchmark.py` | Where an embedding machine's time goes: GPU matrix-multiply throughput, attention backends, and cards a second under different batching. Run it with the GPU otherwise idle. |
