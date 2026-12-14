#!/usr/bin/env python
"""After each data load: compute the most linked-to records' HAL links into QLMT_HAL_STORE.

Run from the instance directory, with the server's .env. ``--help`` for the options.
"""

import sys

from qleverlux.preload import main

if __name__ == "__main__":
    sys.exit(main())
