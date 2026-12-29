"""Export the active WebShop Lucene index using its native BM25 scorer."""

import json
import sys

from pyserini.index.lucene import IndexReader
from pyserini.search.lucene import LuceneSearcher
from jnius import autoclass


def export(path, output):
    reader = IndexReader(path)
    searcher = LuceneSearcher(path)
    term = autoclass("org.apache.lucene.index.Term")
    query = autoclass("org.apache.lucene.search.TermQuery")
    count = searcher.num_docs
    if not 0 < count <= 2000:
        raise ValueError(f"Expected the small WebShop catalog, got {count} documents")
    docs = sorted(reader.convert_internal_docid_to_collection_docid(i) for i in range(count))
    positions = {doc: i for i, doc in enumerate(docs)}
    if len(positions) != count:
        raise ValueError("Duplicate product IDs")
    rows = {}
    for entry in reader.terms():
        hits = searcher.search(query(term("contents", entry.term)), k=count)
        rows[entry.term] = [(positions[h.docid], h.score) for h in hits]
    checks = []
    for text in ("shoes", "red cotton shirt", "rubber sole shoes", "black", "zzzxxyqq"):
        checks.append((reader.analyze(text), [h.docid for h in searcher.search(text, k=50)]))
    if not any(ids for _, ids in checks):
        raise ValueError("No matching products in reference queries")
    with open(output, "w") as stream:
        json.dump(dict(docs=docs, rows=rows, checks=checks), stream)
    print(f"Exported {len(rows)} terms and {count} products")


if __name__ == "__main__":
    export(*sys.argv[1:])
