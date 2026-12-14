# Where the home page text comes from

The front end's home page is assembled from two sources: CMS content, which the middle tier serves from a
snapshot at `/jsonapi/`, and text hard-coded in `lux-frontend`. To change a name such as "LUX" or "Yale", you
usually have to edit both.

## 1. CMS content (served by this middle tier)

Files: `<instance>/cms/node/*.json` (the directory named by `QLMT_CMS_PATH`, default `cms` relative to where the
server starts). Each file is a list of JSON:API resources; the text is HTML inside the `attributes` strings.

| On the page | File | Field | LUX | Yale |
|---|---|---|---|---|
| "More About LUX" section | `landing_page.json` | `field_more_about_lux` | 2 | 7 |
| The three blocks at the bottom | `landing_page.json` | `field_footer_blocks` (a list of HTML strings) | 3 | 6 |
| Hero image caption / alt text | `landing_page_image.json` | `title` (one of 93, picked at random) | 0 | 1 |
| Featured collections (three cards) | `featured_block.json` | `title`, `body` (three of 35, picked at random) | 1 | 41 |

Counts are from the snapshot taken on 2026-09-23.

What the "Yale" matches are:

- **`field_more_about_lux`**: the heading "Yale's Cultural Heritage IT Collaboration", a sentence about "Yale's
  rich cultural heritage collections", and a list of the contributing units (Yale University Library, Yale
  Center for British Art, Yale Peabody Museum, Yale University Art Gallery, Elizabethan Club of Yale
  University). Each unit links to its `/view/group/<uuid>` record, so replacing the units means changing the
  links as well as the names.
- **`field_footer_blocks`**: Yale's mission and open access (with a "Learn more about open access at Yale" link),
  Yale University in the interoperability block, and Yale's cultural heritage institutions in the
  bias-in-collections block.
- **`featured_block.json`**: every featured collection is a Yale collection. 17 titles begin with the unit's name
  ("Yale Peabody Museum Botany Collection…", "Yale Center for British Art Department of…"), and the bodies
  describe gifts to the Yale University Art Gallery and similar. Rewording won't help here; the blocks need
  replacing with collections of your own.

The instance's files have been trimmed to the fields the front end reads, so what is in them is what appears.
The "What Is LUX?" text beside the hero image is hard-coded (see below), not CMS content; the CMS has a
`field_what_is_lu` for it, but the front end never reads it, and it was trimmed out. A fresh snapshot brings
back every field.

- **No restart needed.** The server notices changed files on the next CMS request and rereads them; the log
  says `CMS: reloaded … resources`. Reload the page in the browser to see the change.
- Keep the JSON valid. The HTML sits inside JSON strings, so quotes and backslashes must stay escaped. If a
  file doesn't parse, the log says `CMS: not reloading, … is unreadable` and the previous content stays in
  service until the file is fixed.
- **Re-running `files/snapshot_cms.py` into the same directory overwrites local edits** with the live CMS
  content. Keep a copy of edited files, or snapshot somewhere else and merge.

Find every occurrence. Run it in the instance directory; the search is case-sensitive, so the lowercase
`yale.edu` in image and link URLs is not matched:

```bash
python - Yale <<'EOF'
import glob, json, re, sys
word = sys.argv[1]
for path in sorted(glob.glob("cms/node/*.json")):
    for r in json.load(open(path)):
        for field, value in r["attributes"].items():
            for m in re.finditer(f".{{0,40}}{word}.{{0,40}}", json.dumps(value)):
                print(f"{path} {r['id'][:8]} {field}: {m.group(0)}")
EOF
```

Replace `Yale` on the first line to search for another word.

Other pages are in the same place: content pages (About, Open Access, Terms of Use…) in `page.json`, FAQs in
`faq.json`, and the descriptions at the top of each results tab in `overlays.json`. The front end requests
pages and overlays by the UUIDs in `lux-frontend/client/src/config/cms.ts`. Both words are far more common
there than on the home page: about 155 "Yale" and 95 "LUX" in `page.json`, and 65 and 79 in `faq.json`.

## 2. Hard-coded in the front end

Files under `lux-frontend/client/src/`. These need a front-end rebuild, or they reload on their own when its dev
server is running.

| On the page | File |
|---|---|
| "Explore Yale Collections" main heading | `features/landing/LandingPage.tsx` |
| "What Is LUX?" beside the hero image | `features/landing/WhatIsLux.tsx` |
| "What's in LUX?" statistics heading | `features/landing/InfographicsSection.tsx` |
| Site title ("LUX: Yale Collections Discovery") and the "About LUX" menu item in the header (every page) | `features/header/Header.tsx` |
| "Yale" link to `https://www.yale.edu`, and the Yale accessibility and privacy links, in the footer (every page) | `features/common/Footer.tsx` |
| Page names used for analytics ("LUX Landing Page", "LUX Technology", "History of Digital Collaboration among Yale's…") | `config/routerPages.ts` |

Find every occurrence:

```bash
cd lux-frontend/client
grep -rn "LUX" src/features src/config --include=*.tsx --include=*.ts | grep -v "src/test"
grep -rn "Yale" src/features src/config src/styles --include=*.tsx --include=*.ts | grep -v "src/test" | grep -v "YaleIdPrefix"
```

`stripYaleIdPrefix` is a function name used throughout the code, not visible text; the second command filters
it out. `whereAtYaleSearchTermFacets` (`config/facets.ts`) is also just a name and can be ignored.

The searches also turn up text that is not on the home page:

- **Record and search pages**: "Yale University does not have any objects or works directly related to this …"
  in `features/common/RelatedObjectsWorksAndCollections.tsx`; the advanced search help text in
  `config/advancedSearch/advancedSearch.ts` ("…the curation of Yale's collections", and the
  `aiInterpretationLabel: 'LUX URI Of'` labels).
- **Yale's typefaces**: `styles/global.ts` loads YaleNew (`resources/fonts/YaleNew-Roman.otf`), and the header
  and footer set `font-family: YaleDesign` (`styles/features/header/Header.ts`,
  `styles/features/common/Footer.ts`). They are Yale's own brand fonts, so a rebrand probably wants them
  replaced too.
- **Yale's units**: `config/cms.ts` defines `UnitCode` (YCBA, YPM, YUAG, YUL), which picks the hero image and
  featured collections by unit via each CMS item's `field_chit_unit`. That is structure, not wording: with
  non-Yale content, either reuse the codes for your own units or leave them. An item whose unit matches
  nothing is still picked at random.
