# SPARQL examples

Queries to run by hand against the LUX QLever endpoint (`http://localhost:7010`, or in the QLever
UI). They show QLever features the middle tier relies on or might use. They aren't the queries the
middle tier sends: to see those for a given LUX query, use `python files/tester.py <scope>`, or set
`QLMT_LOG_QUERIES=true`.

## Free-text search through a materialized view

Text search runs on one materialized view per scope, `<scope>Words`. Each row is a word, a record
URI and a score: how often the word occurs, times a weight for where it occurs (14 for the primary
name, 5 for the record's text, 1 for the name of anything the record refers to). The views are
defined under `MATERIALIZED_VIEWS` in `files/Qleverfile`, built at the end of `qlever index`, and
loaded at startup by `PRELOAD_MATERIALIZED_VIEWS`. The definition for items:

```sparql
PREFIX lux: <https://lux.collections.yale.edu/ns/>
SELECT ?word ?uri ?score ?tf WHERE {
  { ?uri lux:itemPrimaryName ?text BIND (14 AS ?weight) }
  UNION
  { ?uri lux:itemRecordText ?text BIND (5 AS ?weight) }
  UNION
  { ?uri lux:itemAny/lux:primaryName ?text BIND (1 AS ?weight) }
  ?uri a lux:Item .
  GRAPH ?tf { ?text ql:has-word ?word }
  BIND (?tf * ?weight AS ?score)
}
```

A search for three words, ranked by their summed scores. Each word is one `SERVICE` block, and they
join on the record:

```sparql
PREFIX view: <https://qlever.cs.uni-freiburg.de/materializedView/>
PREFIX lux: <https://lux.collections.yale.edu/ns/>

SELECT ?subject (SUM(?s1 + ?s2 + ?s3) AS ?score) WHERE {
  SERVICE view:itemWords { [ view:column-word "dort" ; view:column-uri ?subject ; view:column-score ?s1 ] }
  SERVICE view:itemWords { [ view:column-word "turner" ; view:column-uri ?subject ; view:column-score ?s2 ] }
  SERVICE view:itemWords { [ view:column-word "painting" ; view:column-uri ?subject ; view:column-score ?s3 ] }
}
GROUP BY ?subject
ORDER BY DESC(?score)
```

## Nearest places to a point

QLever's spatial search finds the 20 places whose coordinates (`lux:placeDefinedBy`) are nearest to
a point (here Auckland) and within 5 km of it. The middle tier doesn't use this yet.

```sparql
PREFIX lux: <https://lux.collections.yale.edu/ns/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX qlss: <https://qlever.cs.uni-freiburg.de/spatialSearch/>

SELECT ?where ?coords ?dist_left_right WHERE {
  BIND ("POINT(174.763336 -36.848461)"^^geo:wktLiteral AS ?akl)

  SERVICE qlss: {
    _:config qlss:algorithm qlss:s2 ;
             qlss:left ?akl ;
             qlss:right ?coords ;
             qlss:numNearestNeighbors 20 ;
             qlss:maxDistance 5000 ;
             qlss:bindDistance ?dist_left_right ;
             qlss:payload ?where .
    {
      ?where lux:placeDefinedBy ?coords .
    }
  }
}
```
