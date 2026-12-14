#!/usr/bin/env python
"""Production server, as serve.py: granian with QLMT_WORKERS processes.

It ran hypercorn's workers; kept so a deployment started with it keeps working.
`python -m qleverlux.server --hypercorn-workers` is hypercorn's (pip install hypercorn).
"""

from qleverlux.server import serve

if __name__ == "__main__":
    serve()
