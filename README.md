# LUX middle tier on QLever

`qleverlux` serves the [LUX](https://lux.collections.yale.edu/) public API (search, facets, related
lists, records with their HAL links) on top of a [QLever](https://github.com/ad-freiburg/qlever)
SPARQL endpoint instead of MarkLogic. It translates LUX JSON queries into SPARQL, runs them on
QLever, and returns Linked Art JSON, so the LUX front end can run against it unchanged.

These have to be running:

- **QLever**, holding the LUX data as triples. It answers "which records match?"
- **A record store** (LMDB or PostgreSQL) holding each record's JSON. It answers "what does this
  record say?" Record JSON isn't stored in QLever.
- **The vector service** (`sparql_service/`, in this repository), which QLever calls through
  `SERVICE` to answer the `similar` and `similarRecords` search terms from a vector store built
  with `lux_embed`. Without it, those two terms are refused and everything else works.
- **The middle tier** (`qleverlux/`), which serves the API from the others.

## Install QLever

**macOS**, with [Homebrew](https://brew.sh/):

```bash
brew tap qlever-dev/qlever
brew install qlever
```

**Ubuntu**, from QLever's package repository:

```bash
sudo apt install -y wget gpg ca-certificates
wget -qO - https://packages.qlever.dev/pub.asc | gpg --dearmor | sudo tee /usr/share/keyrings/qlever.gpg > /dev/null
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/qlever.gpg] https://packages.qlever.dev/ $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") main" \
  | sudo tee /etc/apt/sources.list.d/qlever.list
sudo apt update && sudo apt install qlever
```

To build QLever from source on Linux instead, see [docs/installing_qlever.md](docs/installing_qlever.md).

## Index the LUX data

The LUX data is about 20 GB of gzipped N-Triples. The index settings are in `files/Qleverfile`.

```bash
mkdir qlever && cp files/Qleverfile files/Qleverfile-ui.yml qlever/
cd qlever
# Edit INPUT_FILES in the Qleverfile to point at the .nt.gz files (`qlever get-data` downloads
# them from S3), and use zcat rather than gzcat in CAT_INPUT_FILES on Linux.
export QLEVER_ACCESS_TOKEN=$(openssl rand -hex 24)   # keep it: every qlever command needs it
qlever index    # builds the index, then the <scope>Words materialized views text search uses
qlever start    # SPARQL on localhost:7010, with the views preloaded and updates persisted
```

The index takes hours.

`QLEVER_ACCESS_TOKEN` authorises SPARQL UPDATE and clearing the cache, and the Qleverfile reads it
from the environment. Never write it into the Qleverfile: this repository is public.

`files/Qleverfile.build` is for building on a separate, short-lived 64 GB machine. Copy the
finished index files (`lux.*`) to the serving machine, which runs `qlever start` with
`files/Qleverfile`. The settings that matter to the middle tier are `TIMEOUT` (60 s), which
`QLMT_QLEVER_TIMEOUT` must not exceed, `CACHE_MAX_NUM_ENTRIES` (10,000), and
`PERSIST_UPDATES` (see "Apply incremental updates"). On the serving machine, delete
`lux.update-triples` before starting a newly copied index: it holds the updates applied to the
index it replaces, and QLever would replay them onto the new one.

## Set up the record store

The middle tier reads each record's JSON from one of:

- **LMDB** (recommended): a directory whose values are zlib-compressed record JSON, keyed by the
  record's UUID as 16 raw bytes. Set `QLMT_USE_LMDB_DATA_CACHE=true` and `QLMT_LMDB_PATH`.
  The store is only ever read; incremental updates go into a small overlay beside it (see
  "Apply incremental updates").
- **PostgreSQL**: a `lux_data_cache` table (`identifier uuid`, `data jsonb`). Load it from the JSONL
  export with `files/load-json-to-postgres.py`: `--init` creates the table, then run one copy for
  each of `0`..`11` in the directory holding the `.jsonl.gz` files. Set
  `QLMT_USE_PG_DATA_CACHE=true` and the `QLMT_PG*` settings below.

## Install the middle tier

```bash
python3 -m venv ENV && source ENV/bin/activate
pip install -r requirements.txt   # includes luxql, from GitHub
pip install -e .
```

## Configure

Every setting is an environment variable starting `QLMT_`. Settings are read from a `.env` in the
directory the server starts in, which wins over the real environment. Most also have a
command-line flag (`python serve.py --help`). Booleans are true only when set to exactly `true`.
Paths (`config/`, `queries/`, `files/` for the certificates) are relative to that directory too, so
start the server from the repository root, or set `QLMT_CONFIG_PATH` and `QLMT_QUERIES_PATH`.

A minimal `.env`:

```bash
# QLever
QLMT_QLHOST=localhost
QLMT_QLPORT=7010
QLMT_QLEVER_TIMEOUT=30            # seconds; no more than the Qleverfile's TIMEOUT

# Record store
QLMT_USE_LMDB_DATA_CACHE=true
QLMT_LMDB_PATH=/data/records.lmdb

# HAL links: which links each record has, shared by the worker processes (on a local disk)
QLMT_HAL_STORE=/data/hal.lmdb

# This server
QLMT_MTPORT=5000
QLMT_MTPROTO=https                # or http
QLMT_CERTNAME=qleverlux           # files/qleverlux.pem and files/qleverlux-key.pem
QLMT_WORKERS=4

# The URI clients use to reach it: every URI in a response is rewritten to this
QLMT_EXTERNAL_HOST=lux.example.org
QLMT_EXTERNAL_PORT=-1             # -1 leaves the port out
QLMT_EXTERNAL_PATH=/              # needed: URIs are built by appending to it
```

Other settings you're likely to need:

| Setting | Default | What it does |
| --- | --- | --- |
| `QLMT_USE_PG_DATA_CACHE`, `QLMT_PGHOST`, `QLMT_PGPORT`, `QLMT_PGUSER`, `QLMT_PGPASS`, `QLMT_PGDB`, `QLMT_PGTABLE` | off, socket, 5432, your user, none, your user, `lux_data_cache` | PostgreSQL record store. Put `QLMT_PGPASS` in `.env`: `--pgpass` on the command line is refused. Over TCP, SSL is required (`QLMT_PGSSLMODE`). |
| `QLMT_DATAURI` | `https://lux.collections.yale.edu/` | The base of the URIs in the data, which responses rewrite to the external URI. |
| `QLMT_REPLACE_PROTO` | `https` | Scheme of the external URI. |
| `QLMT_MAX_OPEN_REQUESTS`, `QLMT_MAX_QLEVER_CONNECTIONS` | 256, 20 | For the whole deployment, split between the workers. Requests past the first limit are shed with a 504. |
| `QLMT_PORTAL` | none | `YPM`, `YCBA`, `YUAG`, `PMC` or `IPCH`: restrict every query to one unit's records. |
| `QLMT_DEBUG_ERRORS`, `QLMT_LOG_QUERIES` | off | Development: QLever's error messages in responses, and the SPARQL of every search in the log. |

`qleverlux/settings.py` declares every setting, with comments.

## Run

```bash
python serve.py          # production: granian, QLMT_WORKERS processes, HTTPS/2 (or HTTP)
python serve.py --dev    # development: uvicorn, one process, plain HTTP
```

For HTTPS, put the certificate and key at `files/<QLMT_CERTNAME>.pem` and
`files/<QLMT_CERTNAME>-key.pem`. TLS 1.2 and 1.3 are accepted. The server listens on IPv4 only by
default, and on macOS `localhost` resolves to IPv6 first, so use `127.0.0.1` there.

**After each data load**, compute the most linked-to records' HAL links into the HAL store, from
the same directory and with the same `.env` as the server:

```bash
python preload.py --top 5000
```

Without this, hub records (concepts like "Books", places like "United States") work out their
links on first view, which is slow. The server logs a warning at startup when the preload hasn't
run for the index QLever is serving. The HAL store empties itself when the index or the HAL config
changes, so it never needs clearing by hand.

### Check it works

```bash
curl -k https://127.0.0.1:5000/api/stats
curl -k 'https://127.0.0.1:5000/api/search/item?q=%7B%22text%22%3A%22rembrandt%22%7D'
curl -k 'https://127.0.0.1:5000/api/search-estimate/agent?q=%7B%22name%22%3A%22turner%22%7D'
```

The routes are `/api/search/{scope}`, `/api/search-estimate/{scope}`, `/api/facets/{scope}`,
`/api/related-list/{scope}`, `/data/{class}/{id}`, `/api/advanced-search-config`, `/api/stats`,
`/api/translate/{scope}`, `/api/ai-translate` and the CMS stub `/jsonapi/node/...`. The scopes are
`item`, `work`, `agent`, `place`, `concept`, `set` and `event`, plus `multi` for search.

## Apply incremental updates

Between full loads, the data pipeline's `lux update` publishes each incremental update as a set of
files at one S3 prefix (for example `s3://yale-lux-data/exports/<machine>/updates/`), named for the
update's label, its run's time (`YYYY-MM-DD-HHMMSS`):

| File | What the middle tier does with it |
| --- | --- |
| `update_<label>_records.jsonl.gz` | Each line (a record's JSON) goes into the record store's overlay as it is, zlib-compressed, keyed by its UUID. |
| `update_<label>_deletes.txt` | Each URI's record gets a tombstone in the overlay. |
| `update_<label>.ru.gz` | SPARQL Update, gzipped, sent to QLever (a plain `.ru` from before 2026-12-22 is read too). |
| `update_<label>.json` | The manifest, uploaded last: an update without one is not complete and is left for a later run. |
| `update_<label>_refs.ru.gz`, `update_<label>.jsonl.gz` | Not for the middle tier (the pipeline's reference graph, and MarkLogic). |

`apply_update.py` (the same as `python -m qleverlux.apply_update`) applies them. Run it from the
instance directory, as the user the server runs as, with the server's `.env` (for
`QLMT_LMDB_PATH` and the `QLMT_QL*` settings) and `QLEVER_ACCESS_TOKEN` set. Reading S3 needs
`pip install boto3`; credentials come from boto3's usual chain, or `--profile NAME`.

```bash
python apply_update.py --updates s3://yale-lux-data/exports/<machine>/updates/ --list      # what is there, what is applied
python apply_update.py --updates s3://yale-lux-data/exports/<machine>/updates/ --dry-run   # fetch and count, change nothing
python apply_update.py --updates s3://yale-lux-data/exports/<machine>/updates/            # apply every new update
python apply_update.py --from /data/updates/                                              # the same files in a directory
```

**The overlay.** The record store the full load made is never written. Updates go into a small
LMDB beside it, `<QLMT_LMDB_PATH>.updates.lmdb`, which the server reads first: a record an update
put there is served instead of the store's, a *tombstone* (the one-byte value `0x00`, which no
zlib-compressed record can be) means the record was deleted even though the store still has it,
and anything the overlay does not hold comes from the store as before. So:

- a bad patch never damages the store: delete the overlay and run `apply_update.py` again, and it
  replays every update since the full load from S3 (QLever is sent each `.ru` again too, which
  is safe: each update's SPARQL deletes a record's triples before inserting them):

  ```bash
  rm -rf /data/records.lmdb.updates.lmdb && python apply_update.py --updates s3://yale-lux-data/exports/<machine>/updates/
  ```

- the overlay stays small (one full load's worth of updates) and in the page cache, so looking
  there first costs about a microsecond a record.

The overlay's own description (`store` in its `meta` database) is the record of what is applied:
the baseline, the updates applied, and how many records and tombstones it holds, written in the
same transactions as the records. `--list` shows it.

Each update is applied in three steps: its records into the overlay, its `.ru` to QLever (one
request per 8 MiB of operations, in order), then its tombstones; only then is it recorded as
applied. So a search never finds a record without its JSON, and a deleted record leaves search
before its JSON goes. Updates are applied oldest first, and a run stops at the first that fails:
run it again once the cause is fixed, since every step can be repeated. `--label L` applies one
update (it must be the oldest not applied); `--no-qlever` or `--no-lmdb` applies one side,
recorded as such, so a later run does the other; `--workdir DIR` keeps the downloads. One run at
a time: a run holds `<overlay>.lock`.

**After a full load**, the record store and QLever already hold every update made before the
build. The pipeline writes the full build's label into the store's description (`baseline` in its
`meta` database). An overlay belongs to one baseline: when the store's is newer, the overlay was
made over the store the load replaced and is stale. A server started on the new store does not
read a stale overlay (it says so), and the next `apply_update.py` run removes it, lists the updates it
held, and starts a new overlay at the new baseline, applying every update after it. No flag is
needed. For a store whose meta has no baseline (one made before the pipeline wrote it), give it
by hand, which starts a new, empty overlay; one older than the store's own is refused:

```bash
python apply_update.py --updates s3://... --baseline 2026-12-20-000000   # the time the full build began
```

Without a store, or with one whose meta has no baseline and no `--baseline` given, the overlay
has no baseline and every update at the prefix is applied, with a warning.

Things to know:

- **The middle tier keeps serving while an update is applied.** Each server process looks at the
  overlay's `data.mdb` at most once a second; when it has changed (written, made, or removed) the
  process reopens the overlay and empties its cache of QLever's answers. The server opens the
  overlay with LMDB's locking, so the user it runs as must be able to write the overlay's
  `lock.mdb`: run `apply_update.py` as that user. If it cannot, the server says so and serves the
  store without the updates. A cache in front of the middle tier (Varnish, in production) is not
  cleared: its own expiry applies.
- **QLever must persist updates.** The Qleverfiles set `PERSIST_UPDATES = true` in `[server]`, so
  `qlever start` runs the server with `--persist-updates`: updates are written to
  `lux.update-triples` beside the index and read back when the server starts. Without it QLever
  forgets every update when it restarts, while the overlay still says they were applied (delete
  the overlay and run again to replay them). A new index from a full load must start without the
  old one's: delete `lux.update-triples` first.
- **Text search** reads the `<scope>Words` materialized views and the text index, which QLever
  builds with the index. A record changed by an update may not be found by its new words until
  the next full load.
- The store's `index` database (records by class, which dataset extraction reads and the middle
  tier never does) stays as the full build made it until the next one.
- HAL links already stored for a record (`QLMT_HAL_STORE`), or cached on disk or in PostgreSQL, are
  not recomputed when an update changes what links to it, and the cache clearing above does not
  touch them. The HAL store empties itself when QLever serves a new index, after the next full
  load.

## Optional services

- **QLever UI**, for writing SPARQL by hand: `qlever ui` in the `qlever/` directory runs it in
  Docker with `Qleverfile-ui.yml`. To run it without Docker, clone
  [qlever-ui](https://github.com/qlever-dev/qlever-ui), `pip install .` in a venv,
  `python manage.py migrate`, `python manage.py createsuperuser`, start it with `./start.sh`, and
  point its `lux` backend at `http://localhost:7010` in the admin console. Examples to try are in
  [docs/sparql-examples.md](docs/sparql-examples.md).
- **Vector similarity** (the `similar` and `similarRecords` search terms) needs a vector store built
  offline with `lux_embed` ([lux_embed/README.md](lux_embed/README.md)) and the vector service
  running where QLever can reach it. Both use their own venv (`pip install -r
  requirements-vectors.txt`). With QLever on the same machine, `serve.py` starts and stops the
  service with the middle tier, given these two settings:

  ```bash
  QLMT_VECTOR_SERVICE=http://127.0.0.1:8081/sparql
  QLMT_VECTOR_STORE=/data/vectors.lmdb
  ```

  It runs on `../vectors/.venv` if there is one, else the middle tier's own Python;
  `QLMT_VECTOR_PYTHON` names another, and `QLMT_VECTOR_ARGS` adds flags. `similar` searches fail
  until it has warmed up. One already listening is used as it is. To run it separately, set
  `QLMT_VECTOR_AUTOSTART=false` and, from the repository root:

  ```bash
  HF_HUB_OFFLINE=1 ../vectors/.venv/bin/python -m sparql_service --store /data/vectors.lmdb --port 8081
  ```

  `QLMT_VECTOR_SERVICE` is the URL as *QLever* sees it, so loopback means QLever's machine.
  `QLMT_VECTOR_STORE`, the store's path as the middle tier sees it, also saves a similarity search
  when deciding "more like this" HAL links, wherever the service runs. The query
  contract is in [sparql_service/README.md](sparql_service/README.md).
- **Natural-language queries** (`/api/ai-translate`) need a model: Gemini on Vertex AI, LM Studio,
  or any OpenAI-compatible endpoint. Set `QLMT_AI_TRANSLATE_BACKEND`, `QLMT_AI_TRANSLATE_MODEL` and
  `QLMT_AI_TRANSLATE_API_ENDPOINT` (or `QLMT_AI_TRANSLATE_PROJECT` for Gemini). Without them the
  endpoint is off.
- **CMS content** for the front end's landing page, FAQs and other editorial pages is served at
  `/jsonapi/` from a snapshot in `cms/`. Refresh it with `python files/snapshot_cms.py`. Edits take
  effect without a restart.

## Repository layout

| Path | What it is |
| --- | --- |
| `qleverlux/` | The middle tier. |
| `config/`, `queries/` | The search vocabulary, facets, sorts, HAL links and related lists it compiles at startup. See their READMEs. |
| `files/` | QLever configuration, data loading, verification and research scripts. See [files/README.md](files/README.md). |
| `cms/` | The CMS snapshot served at `/jsonapi/`. |
| `lux_embed/`, `sparql_service/` | The vector build and the similarity sidecar, with their own venv (`requirements-vectors.txt`). |
| `docs/` | Installation notes and SPARQL examples. |
| `tests/` | `python -m pytest tests/ -q`. |
| `CLAUDE.md` | Detailed architecture and design notes. |
