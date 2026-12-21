#!/usr/bin/env python
"""Apply the data pipeline's incremental updates: records into the LMDB record store, SPARQL
Update to QLever. Run from the instance directory, with the server's .env, and
QLEVER_ACCESS_TOKEN set. ``--help`` for the options; the same as ``python -m qleverlux.apply_update``.
"""

import sys

from qleverlux.apply_update import main

if __name__ == "__main__":
    sys.exit(main())
