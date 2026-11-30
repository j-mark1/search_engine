import heapq
import itertools
import json
import math
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urldefrag

from tokenizer import MAX_POSITION, field_weights, make_soup, tokenize_text

INDEX_DIR = Path(__file__).parent / "index"
POSTINGS_PER_PARTIAL = 250_000  # offload the in-memory index to disk after this many postings
WORKERS = 4
BATCH_SIZE = 200  # parse in small batches, so finished pages do not pile up in memory

def parse_page(path):
    try:
        with open(path, encoding="utf-8") as file:
            page = json.load(file)
        url = urldefrag(page["url"])[0]
        if any(char in url for char in "\t\r\n"):
            return url, {}
        soup = make_soup(page["content"])
        words = tokenize_text(soup.get_text(" "))
        boosts = field_weights(soup)
        positions = {word: [] for word in words}
        for position, word in enumerate(words[:MAX_POSITION]):
            positions[word].append(str(position))
        postings = {term: f"{tf}:{boosts.get(term, 0)}:{','.join(positions[term])}" for term, tf in Counter(words).items()}
        return url, postings
    except Exception as error:  # one broken page shouldn't stop the whole build
        print(f"  skipped {path.name}: {error!r:.200}", file=sys.stderr)
        return str(path), {}

def write_partial(index, number):
    path = INDEX_DIR / f"partial_{number}.txt"
    with open(path, "w", encoding="utf-8") as out:
        for term in sorted(index):
            out.write(f"{term}\t{' '.join(index[term])}\n")
    print(f"  wrote {path.name} ({len(index):,} terms)")
    return path

# Pass 1: parse every page, offloading the in-memory index to disk every POSTINGS_PER_PARTIAL postings.
def build_partials(files):
    index, partials, num_postings = {}, [], 0
    seen_urls = set()
    doc_id = 0
    with Pool(WORKERS) as pool, open(INDEX_DIR / "docs.tsv", "w", encoding="utf-8") as docs_out:
        batches = (files[start:start + BATCH_SIZE] for start in range(0, len(files), BATCH_SIZE))
        pages = (page for batch in batches for page in pool.imap(parse_page, batch))
        for url, postings in pages:
            if url in seen_urls or not postings:
                continue
            seen_urls.add(url)
            docs_out.write(f"{doc_id}\t{url}\n")
            for term, posting in postings.items():
                index.setdefault(term, []).append(f"{doc_id}:{posting}")
            doc_id += 1
            num_postings += len(postings)
            if num_postings >= POSTINGS_PER_PARTIAL:
                partials.append(write_partial(index, len(partials)))
                index, num_postings = {}, 0
    partials.append(write_partial(index, len(partials)))

    return partials, doc_id

def term_of(line):
    return line.split("\t", 1)[0]

def merge_partials(partials, num_docs):
    handles = [open(path, encoding="utf-8") for path in partials]
    squared_lengths = [0.0] * num_docs
    num_terms = 0
    with open(INDEX_DIR / "postings.txt", "w", encoding="utf-8") as postings_out, open(INDEX_DIR / "lexicon.tsv", "w", encoding="utf-8") as lexicon_out:
        for term, lines in itertools.groupby(heapq.merge(*handles, key=term_of), key=term_of):
            postings = []
            for line in lines:
                postings.extend(line.rstrip("\n").split("\t")[1].split(" "))
            idf = math.log10(num_docs / len(postings))
            lexicon_out.write(f"{term}\t{len(postings)}\t{postings_out.tell()}\n")
            items = []
            for posting in postings:
                doc, tf, boost, positions = posting.split(":")
                weight = (1 + math.log10(int(tf))) * idf * (1 + float(boost))
                squared_lengths[int(doc)] += weight * weight
                items.append(f"{doc}:{weight:.4f}:{positions}")
            postings_out.write(f"{term}\t{' '.join(items)}\n")
            num_terms += 1
    for handle in handles:
        handle.close()
    for path in partials:
        path.unlink()
    with open(INDEX_DIR / "norms.txt", "w", encoding="utf-8") as norms_out:
        norms_out.writelines(f"{math.sqrt(total):.6f}\n" for total in squared_lengths)
    return num_terms

def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python indexer.py /path/to/DEV")

    #a mistyped path stops before touching my index
    files = sorted(Path(sys.argv[1]).rglob("*.json"))
    if not files:
        sys.exit(f"no .json files found in {sys.argv[1]}")
    INDEX_DIR.mkdir(exist_ok=True)
    print(f"Indexing {len(files):,} files...")
    start = time.time()

    partials, num_docs = build_partials(files)
    print(f"Merging {len(partials)} partial indexes...")
    num_terms = merge_partials(partials, num_docs)

    size_kb = sum(f.stat().st_size for f in INDEX_DIR.iterdir()) / 1024
    print(f"Done in {time.time() - start:.0f}s: {num_docs:,} unique pages, {num_terms:,} unique terms, {size_kb:,.0f} KB on disk")

if __name__ == "__main__":
    main()
