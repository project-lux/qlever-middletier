"""Snapshot the LUX Drupal CMS into the files the middle tier's /jsonapi stub serves.

The front end (lux-frontend, src/redux/api/cmsApi.ts and src/config/cms.ts)
reads six kinds of CMS resource: the landing page, its hero images, the
featured collection blocks, the FAQs, content pages, and the results-page
overlays. This fetches every resource of those node types, following
JSON:API pagination, and writes one file per type to <cms-path>/node/<type>.json
as a plain list of resource objects.

``links`` are dropped - the front end never reads them and they name the CMS
host - so the stub can generate its own. Everything else is kept as served.

    python files/snapshot_cms.py                      # writes ./cms
    python files/snapshot_cms.py --cms-path /srv/mt/cms
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import httpx

DEFAULT_BASE = "https://lux-cms.collections.yale.edu/jsonapi/"
NODE_TYPES = [
    "landing_page",
    "landing_page_image",
    "featured_block",
    "faq",
    "page",
    "overlays",
]


def strip_links(obj):
    if isinstance(obj, dict):
        return {k: strip_links(v) for k, v in obj.items() if k != "links"}
    if isinstance(obj, list):
        return [strip_links(v) for v in obj]
    return obj


def fetch_type(client, base, node_type):
    """Every resource of one node type, across as many pages as it takes."""
    url = f"{base}node/{node_type}"
    resources = []
    while url:
        resp = client.get(url)
        resp.raise_for_status()
        js = resp.json()
        resources.extend(js["data"])
        url = js.get("links", {}).get("next", {}).get("href")
    return [strip_links(r) for r in resources]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default=DEFAULT_BASE, help="CMS JSON:API base URL")
    ap.add_argument(
        "--cms-path",
        default=os.environ.get("QLMT_CMS_PATH", "cms"),
        help="directory to write into (default: $QLMT_CMS_PATH or ./cms)",
    )
    args = ap.parse_args(argv)
    base = args.base if args.base.endswith("/") else args.base + "/"

    outdir = os.path.join(args.cms_path, "node")
    os.makedirs(outdir, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for node_type in NODE_TYPES:
            try:
                resources = fetch_type(client, base, node_type)
            except httpx.HTTPError as e:
                print(f"{node_type}: failed ({e})", file=sys.stderr)
                continue
            path = os.path.join(outdir, f"{node_type}.json")
            with open(path, "w") as fh:
                json.dump(resources, fh, indent=2, ensure_ascii=False)
            print(f"{node_type}: {len(resources)} -> {path}")


if __name__ == "__main__":
    main()
