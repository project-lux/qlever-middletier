"""Middle tier settings: environment variables, then CLI overrides.

Every setting is declared exactly once, as a model field. Its environment
variable is ``QLMT_`` + the field name unless the field carries an explicit
alias, and its command-line flag is the field name with underscores turned into
hyphens unless it is listed in ``NO_CLI``. Precedence is env (including
``.env``, which wins over the real environment) first, then any flag actually
passed on the command line. Only ``QLMT_`` settings are read from ``.env``, and
it is never loaded into ``os.environ``.

The old version declared each setting twice - once reading ``os.getenv`` and
once as an ``argparse`` argument whose default was the env value - which is
where the ``mt_queue_size`` / ``queue_size`` shadowing came from. There is now
one name per setting: the short one the rest of the code already used.

Unknown flags are tolerated (uvicorn's, hypercorn's) and kept in
``remaining_args``.
"""

from __future__ import annotations

import argparse
import os
import sys
from getpass import getuser
from typing import Annotated

from pydantic import BeforeValidator, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if "--pgpass" in sys.argv:
    print("Don't put passwords in the command line, as they're visible via ps")
    print("Instead use the .env file with QLMT_PGPASS")
    sys.exit(1)

#: The .env read for settings: the one in the directory the process started in.
#: Only its QLMT_ settings are read, into the Settings model alone. It is never
#: loaded into os.environ: that once let any variable in it (HTTPS_PROXY,
#: SSL_CERT_FILE, ...) replace the real one for the whole process and every
#: library in it, so whoever could write a .env where a tool was run could
#: redirect its outbound calls, the ones carrying an AI API key among them.
DOTENV_PATH = os.path.join(os.getcwd(), ".env")
if not os.path.isfile(DOTENV_PATH):
    print(f"Warning: No .env file found in {os.getcwd()}")


def _strict_bool(v):
    """Only the exact string "true" is true, matching the original getenv checks."""
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() == "true"


Bool = Annotated[bool, BeforeValidator(_strict_bool)]

#: Settings with no command-line flag: secrets, and knobs only ever set by env.
NO_CLI = frozenset(
    {
        "pgpass",
        "pgsslmode",
        "pgtable_hal",
        "lmdb_binary_uuid_keys",
        "lmdb_key_format",
        "lmdb_json_path",
        "facet_page_length",
        "related_page_length",
    }
)

#: Flags whose spelling does not follow from the field name.
CLI_ALIASES = {"use_pg_hal_cache": "--use-postgres-hal-cache"}

#: Set by ``server.serve`` (and ``server.run_workers``) to the number of worker processes, for those workers to read:
#: each loads its own settings and has no other way to know it is one of several. Not a QLMT_
#: setting: a process must not be told it is a worker by a .env.
WORKER_PROCESSES_ENV = "QLEVERLUX_WORKER_PROCESSES"


class Settings(BaseSettings):
    """Every knob the middle tier has. Pure data - no I/O beyond reading env."""

    model_config = SettingsConfigDict(
        env_prefix="QLMT_", extra="ignore", env_file=DOTENV_PATH, env_file_encoding="utf-8"
    )

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        # .env before the real environment, as when it was loaded with override=True
        return init_settings, dotenv_settings, env_settings, file_secret_settings

    # -- where config and queries live
    config_path: str = "config"
    queries_path: str = "queries"
    hal_cache_path: str = "hal_cache"
    cms_path: str = "cms"
    #: The advanced search config (luxql's vocabulary) to read. Empty: use
    #: <config_path>/advanced-search-config.json if there is one, else luxql's
    #: own saved copy, else the live LUX config. See resolve_search_config.
    search_config: str = ""

    # -- PostgreSQL record / HAL cache
    pguser: str = Field(default_factory=getuser)
    pgpass: str = ""
    pghost: str = ""
    pgport: int = 5432
    pgdb: str = Field(default_factory=getuser)
    pgtable: str = "lux_data_cache"
    pgsslmode: str = "require"
    pgtable_hal: str = "hal_data_cache"
    use_pg_data_cache: Bool = False

    # -- LMDB record cache
    lmdb_path: str = ""
    use_lmdb_data_cache: Bool = False
    lmdb_binary_uuid_keys: Bool = True
    #: "uuid" (16 raw bytes), "text" (the identifier as UTF-8), or "qid" (a
    #: Wikidata Q number plus the store's character for the record's type).
    #: Empty falls back to lmdb_binary_uuid_keys: true is uuid, false text.
    lmdb_key_format: str = ""
    lmdb_json_path: str = ""

    # -- QLever SPARQL endpoint
    qlproto: str = "http"
    qlhost: str = "localhost"
    qlport: int = 7010
    qlpath: str = "sparql"
    qlever_timeout: int = 30
    #: Both limits are for the whole deployment: with several worker processes each takes its share
    #: (``per_process``). They were per process, so four workers opened 80 connections to a
    #: QLever with 20 threads. 256 open requests is what four workers at the old 64 each allowed:
    #: one search is two queries, and 64 between four workers shed 5% of requests at 32 concurrent.
    max_qlever_connections: int = 20
    #: Queries to QLever running or queued for a connection; past it a query is shed at once.
    max_qlever_requests: int = Field(default=256, alias="QLMT_MAX_OPEN_REQUESTS")
    #: Seconds a query may wait in that queue for a connection before it is shed; 0 waits for as
    #: long as it takes. Spent before, not out of, qlever_timeout.
    qlever_queue_timeout: float = Field(default=10, ge=0)
    #: Successful SPARQL results kept, per process; 0 keeps none. It was fixed at 500, when one
    #: search and one uncached record's HAL links are over 400 distinct queries.
    qlever_cache_size: int = Field(default=10000, ge=0)
    use_httpx: Bool = Field(default=True, alias="QLMT_USEHTTPX")

    # -- where the middle tier listens
    mthost: str = "0.0.0.0"
    mtport: int = 5000
    mtproto: str = "https"
    mtpath: str = ""
    cert_name: str = Field(default="qleverlux", alias="QLMT_CERTNAME")
    log_level: str = Field(default="info", alias="QLMT_LOGLEVEL")
    #: Add the full error (QLever's message, an exception) to error responses as "detail". Off,
    #: a client gets a plain message and the detail goes to the log: QLever's message can quote
    #: the whole query and internal addresses (the vector sidecar's, a SERVICE's).
    debug_errors: Bool = False
    #: Print the SPARQL each search compiles to. It was printed always, with every result row
    #: after it: a few thousand characters of blocking stdout per search, on the event loop.
    log_queries: Bool = False

    # -- URI rewriting: data URIs in, this deployment's URIs out
    data_uri: str = Field(
        default="https://lux.collections.yale.edu/", alias="QLMT_DATAURI"
    )
    replace_proto: str = "https"
    replace_host: str = Field(
        default="qleverlux.collections.yale.edu", alias="QLMT_EXTERNAL_HOST"
    )
    replace_port: int = Field(default=-1, alias="QLMT_EXTERNAL_PORT")
    replace_path: str = Field(default="", alias="QLMT_EXTERNAL_PATH")
    #: A record's URI in the data, after data_uri. ``{class}`` is the record
    #: class from the URL path and ``{id}`` its identifier. Data whose URIs
    #: carry no class (Wikidata's, "{id}") get it from the record's type.
    record_path: str = "data/{class}/{id}"

    # -- search behaviour
    page_length: int = Field(default=20, alias="QLMT_PAGELENGTH")
    facet_page_length: int = Field(default=20, alias="QLMT_FACET_PAGELENGTH")
    #: Related-list entries per page (one per related record and relation), when
    #: the request gives no pageLength. 25 is the MarkLogic backend's default.
    related_page_length: int = Field(default=25, alias="QLMT_RELATED_PAGELENGTH")
    facet_delay: int = 0
    portal: str = ""
    use_stopwords: Bool = Field(default=True, alias="QLMT_USESTOPWORDS")

    # -- relevance
    #: Weights of the two relevance sources, each 0..1 per result before
    #: weighting: text is the result's summed view score divided by the best
    #: in that query, vector the cosine similarity.
    text_score_scale: float = 1.0
    vector_score_scale: float = 1.0

    #: Most hops a transitive search term (``broader+``, ``partOf+``, ``memberOf+``
    #: and their inverses) follows: ``lux:broader{1,8}`` rather than ``lux:broader+``.
    #: The hierarchies have cycles, so the full closure is huge. 0 means unbounded.
    max_hops: int = 8

    # -- vector similarity
    #: The `similar` search term is answered by the vectors/sparql_service
    #: sidecar through SERVICE. The URL is the one QLever
    #: calls, so loopback means QLever's host. Empty disables the term.
    vector_service: str = ""
    #: The vector store's path as this process sees it, to decide "more like this" HAL links by
    #: whether the record has a vector, without a similarity search. Empty asks QLever.
    vector_store: str = ""
    #: Start the sidecar with the server and stop it with it (sidecar.py), when vector_service is
    #: a loopback URL nothing listens on yet and vector_store is set.
    vector_autostart: Bool = True
    #: The sidecar's interpreter. Empty: ../vectors/.venv beside the checkout, else this one.
    vector_python: str = ""
    #: More flags for the sidecar, as on a command line: "--device mps --warm-gb 8".
    vector_args: str = ""
    #: Results per `similar` / `similarRecords` clause at the top of the query (not under a
    #: relationship; booleans do not count), so also the most a similar search returns.
    vector_top_k: int = 100
    #: Results per `similar` / `similarRecords` clause under a relationship, as in works
    #: about concepts similar to X: each similar record brings in its related records
    #: unranked, so a long tail of weak matches would drown the close ones.
    vector_nested_top_k: int = 5
    #: Cosine cutoffs the sidecar applies after top-K, for clauses at the top and under
    #: a relationship respectively. `min_score` is an absolute floor; `max_gap` keeps
    #: only hits within that distance of the query's best one, which follows the query
    #: rather than the model's cosine band. 0 disables either.
    vector_min_score: float = 0.0
    vector_max_gap: float = 0.0
    vector_nested_min_score: float = 0.0
    vector_nested_max_gap: float = 0.0
    #: Ask for `vec:mode "constrained"` when a similar clause is ANDed with
    #: others, so a constraint too large for QLever to push down is an error
    #: rather than a near-empty result. A lone clause always uses "auto".
    vector_constrain_in_and: Bool = True

    # -- HAL link cache
    use_pg_hal_cache: Bool = Field(
        default=False, alias="QLMT_USE_POSTGRES_HAL_CACHE"
    )
    use_disk_hal_cache: Bool = True
    #: An LMDB directory holding which links each record has, as bitmaps (clients/hal_store.py);
    #: used instead of the disk and PostgreSQL HAL caches when set. On a local disk.
    hal_store: str = ""
    #: Relations of one record asked of QLever at once when its links are computed; 1 is one
    #: after another, as it was. Each takes an open request, so keep it well under the share of
    #: QLMT_MAX_OPEN_REQUESTS a process has.
    hal_concurrency: int = Field(default=4, ge=1)

    # -- AI query translation
    ai_translate_enabled: Bool = Field(default=True, alias="QLMT_AI_TRANSLATE")
    #: "gemini", "lmstudio" or "openai". Empty infers from the other settings:
    #: a gemini model name, else an endpoint means openai, else disabled.
    ai_translate_backend: str = ""
    ai_translate_model: str = ""
    ai_translate_project: str = ""
    ai_translate_region: str = "global"
    ai_translate_api_key: str = ""
    #: Base URL for the openai backend, or host:port for lmstudio.
    ai_translate_api_endpoint: str = ""
    ai_thinking_budget: int = 2000
    #: Sampling settings, shared by every backend.
    ai_translate_temperature: float = 0.8
    ai_translate_top_p: float = 0.95
    ai_translate_max_tokens: int = 36000
    #: Ask the backend to constrain output to JSON. Not every OpenAI-compatible
    #: server supports it, so the backend retries without it if it is rejected.
    ai_translate_json_mode: Bool = True
    #: Seconds for one whole translation, the retry included; 0 is none. Each backend stops
    #: itself at it (a worker thread cannot be stopped from outside), within one SDK wait.
    ai_translate_timeout: int = 120
    #: Translations running at once, per process; a request beyond that is a 503 rather than a
    #: wait. Every backend's SDK blocks, so each one holds a thread for up to the timeout (twice,
    #: with the retry). 0 is no limit.
    ai_translate_max_concurrent: int = 2
    #: Longest ``q`` and ``prevQuery`` accepted, in characters: past these a request is a 400
    #: rather than a prompt someone pays for by the token.
    ai_translate_max_query_length: int = 1000
    ai_translate_max_prev_query_length: int = 20000

    # -- server tuning
    backlog: int = 512
    queue_size: int = 128
    max_app_queue_size: int = Field(default=128, alias="QLMT_APP_QUEUE_SIZE")
    workers: int = 4
    read_timeout: int = 30

    #: Flags this process did not recognise, left for uvicorn/hypercorn.
    remaining_args: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _derive(self):
        if not self.lmdb_path:
            self.use_lmdb_data_cache = False
        if not self.lmdb_key_format:
            self.lmdb_key_format = "uuid" if self.lmdb_binary_uuid_keys else "text"
        if self.lmdb_key_format not in ("uuid", "text", "qid"):
            raise ValueError(
                f"QLMT_LMDB_KEY_FORMAT must be uuid, text or qid, not {self.lmdb_key_format!r}"
            )
        if "{id}" not in self.record_path:
            raise ValueError(f"QLMT_RECORD_PATH has no {{id}}: {self.record_path!r}")
        return self

    # -- computed ---------------------------------------------------------

    @property
    def _port_suffix(self) -> str:
        """An upstream load balancer may publish a different port."""
        return f":{self.replace_port}" if self.replace_port > 0 else ""

    @property
    def mt_uri(self) -> str:
        """This deployment's own base URI, what responses must use."""
        return (
            f"{self.replace_proto}://{self.replace_host}"
            f"{self._port_suffix}{self.replace_path}"
        )

    @property
    def sparql_endpoint(self) -> str:
        port = f":{self.qlport}" if self.qlport > 0 else ""
        return f"{self.qlproto}://{self.qlhost}{port}/{self.qlpath}"

    # -- reporting --------------------------------------------------------

    @property
    def worker_processes(self) -> int:
        """How many processes are serving this configuration: QLMT_WORKERS under
        ``serve`` / ``run_workers``, which say so in the environment their workers inherit, otherwise 1."""
        try:
            return max(1, int(os.environ.get(WORKER_PROCESSES_ENV, "1")))
        except ValueError:
            return 1

    def per_process(self, limit: int) -> int:
        """This process's share of a limit that is for the whole deployment, at least 1."""
        return max(1, limit // self.worker_processes)

    def print_config(self):
        print("---- Middletier Configuration ----")
        print()
        print(f"Postgres:       {self.pghost or 'localhost'}:{self.pgport}/{self.pgdb}")
        print(f"QLever:         {self.sparql_endpoint}")
        print(f"LMDB:           {self.lmdb_path} ({self.lmdb_key_format} keys)")
        print(f"Use HTTPX:      {self.use_httpx}")
        print()
        print(f"Postgres HAL:   {self.use_pg_hal_cache}")
        print(f"Disk HAL:       {self.use_disk_hal_cache}")
        print(f"HAL store:      {self.hal_store or '-'}")
        print(f"Internal URI:   {self.data_uri}")
        print(f"External URI:   {self.mt_uri}")
        print(f"Record path:    {self.record_path}")
        print()
        print(f"Queue Size:     {self.queue_size}")
        print(f"App Queue Size: {self.max_app_queue_size}")
        print(f"Backlog size:   {self.backlog}")
        print(f"Read timeout:   {self.read_timeout}")
        print(f"SPARQL timeout: {self.qlever_timeout}")
        print(f"SPARQL queue:   {self.qlever_queue_timeout or 'no'} timeout")
        print(f"Workers:        {self.workers}")
        share = f" ({self.worker_processes} processes sharing them)" if self.worker_processes > 1 else ""
        print(f"Max QLever conns:{self.max_qlever_connections}{share}")
        print(f"Max QLever reqs: {self.max_qlever_requests}{share}")
        print(f"QLever cache:    {self.qlever_cache_size} results per process")
        if self.portal:
            print(f"Portal:         {self.portal}")
        print()


def build_parser() -> argparse.ArgumentParser:
    """An argparse parser derived from the model fields.

    Defaults are suppressed, so a flag that is not passed leaves the value from
    the environment alone. Booleans get ``--flag`` / ``--no-flag``, which the
    hand-written ``store_true`` arguments could not express.

    Abbreviations are off: unknown flags are tolerated (``parse_known_args``),
    so a flag meant for something else would otherwise be taken as the prefix
    of a setting - ``--port 5051`` set ``portal`` to ``5051``.
    """
    parser = argparse.ArgumentParser(prog="qleverlux", allow_abbrev=False)
    for name, field in Settings.model_fields.items():
        if name in NO_CLI or name == "remaining_args":
            continue
        flag = CLI_ALIASES.get(name, "--" + name.replace("_", "-"))
        help_text = f"{name} (env: QLMT_{name.upper()})"
        if field.annotation is bool or name.startswith("use_"):
            parser.add_argument(
                flag,
                dest=name,
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help=help_text,
            )
        else:
            parser.add_argument(
                flag,
                dest=name,
                type=(
                    field.annotation
                    if field.annotation in (int, float, str)
                    else str
                ),
                default=argparse.SUPPRESS,
                help=help_text,
            )
    return parser


def load_settings(argv=None) -> Settings:
    """Environment (and ``.env``) first, then whatever flags were passed."""
    settings = Settings()
    args, rest = build_parser().parse_known_args(argv)
    for key, value in vars(args).items():
        setattr(settings, key, value)
    settings.remaining_args = rest
    if not settings.lmdb_path:
        settings.use_lmdb_data_cache = False
    return settings
