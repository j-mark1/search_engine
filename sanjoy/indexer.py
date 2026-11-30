import heapq
import itertools
import json
import math
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from pagerank import pagerank
from tokenizer import MAX_POSITION, clean_url, field_weights, make_soup, page_links, simhash, tokenize_text, url_key

INDEX_DIR = Path(__file__).parent / "index"
LINKS_PATH = INDEX_DIR / "links.txt"
POSTINGS_PER_PARTIAL = 250_000  # offload the in-memory index to disk after this many postings
WORKERS = 4
BATCH_SIZE = 200  # parse in small batches, so finished pages do not pile up in memory

# fingerprints are 64 bits; pages that differ in at most this many are near duplicates
MAX_DIFFERENT_BITS = 1
HALF_BITS = 32
ANCHOR_BOOST = 0.5 # link words count as an important field

def parse_page(path):
    try:
        with open(path, encoding="utf-8") as file:
            page = json.load(file)
        url = clean_url(page["url"])
        soup = make_soup(page["content"])
        words = tokenize_text(soup.get_text(" "))
        boosts = field_weights(soup)
        positions = {word: [] for word in words}
        for position, word in enumerate(words[:MAX_POSITION]):
            positions[word].append(str(position))
        postings = {term: f"{tf}:{boosts.get(term, 0)}:{','.join(positions[term])}" for term, tf in Counter(words).items()}
        return url, postings, simhash(words), page_links(soup, url)
    except Exception as error:  # one broken page shouldn't stop the whole build
        print(f"  skipped {path.name}: {error!r:.200}", file=sys.stderr)
        return str(path), {}, 0, {}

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
    doc_ids, urls, fingerprints, buckets = {}, [], [], ({}, {})
    with Pool(WORKERS) as pool, open(LINKS_PATH, "w", encoding="utf-8", errors="ignore") as links_out:
        batches = (files[start:start + BATCH_SIZE] for start in range(0, len(files), BATCH_SIZE))
        pages = (page for batch in batches for page in pool.imap(parse_page, batch))
        for url, postings, fingerprint, links in pages:
            key = url_key(url)
            if key in doc_ids or not postings:
                continue
            original = find_near_duplicate(fingerprint, fingerprints, buckets)
            if original is not None:
                doc_ids[key] = original
                if fingerprint == fingerprints[original]:  # identical copy: show the shorter address
                    urls[original] = min(urls[original], url, key=len)
                continue
            doc_id = doc_ids[key] = len(urls)
            urls.append(url)
            for term, posting in postings.items():
                index.setdefault(term, []).append(f"{doc_id}:{posting}")
            # links saved to temp file as source -> target -> words
            for target, words in links.items():
                links_out.write(f"{doc_id}\t{target}\t{' '.join(words)}\n")
            num_postings += len(postings)
            if num_postings >= POSTINGS_PER_PARTIAL:
                partials.append(write_partial(index, len(partials)))
                index, num_postings = {}, 0
    partials.append(write_partial(index, len(partials)))

    return partials, doc_ids, urls

# gives the words of each link to the page it points at
def process_links(doc_ids, num_docs, partial_number):
    out_links = [set() for _ in range(num_docs)]
    anchors = {}
    with open(LINKS_PATH, encoding="utf-8") as links:
        for line in links:
            source, target, words = line.rstrip("\n").split("\t")
            source, target = int(source), doc_ids.get(target)
            if target is None or target == source or target in out_links[source]:
                continue
            out_links[source].add(target)
            for word in words.split():
                counts = anchors.setdefault(word, {})
                counts[target] = counts.get(target, 0) + 1
    LINKS_PATH.unlink()
    index = {word: [f"{doc}:{count}:{ANCHOR_BOOST}:" for doc, count in counts.items()] for word, counts in anchors.items()}
    return out_links, write_partial(index, partial_number)

def term_of(line):
    return line.split("\t", 1)[0]

def merge_partials(partials, num_docs):
    handles = [open(path, encoding="utf-8") for path in partials]
    squared_lengths = [0.0] * num_docs
    num_terms = 0
    with open(INDEX_DIR / "postings.txt", "w", encoding="utf-8") as postings_out, open(INDEX_DIR / "lexicon.tsv", "w", encoding="utf-8") as lexicon_out:
        for term, lines in itertools.groupby(heapq.merge(*handles, key=term_of), key=term_of):
            postings = {}
            for line in lines:
                for posting in line.rstrip("\n").split("\t")[1].split(" "):
                    doc, tf, boost, positions = posting.split(":")
                    # a page occurs twice only if it also has an anchor posting, which has no positions
                    old_tf, old_boost, old_positions = postings.get(int(doc), (0, 0, ""))
                    postings[int(doc)] = old_tf + int(tf), old_boost + float(boost), old_positions + positions
            idf = math.log10(num_docs / len(postings))
            lexicon_out.write(f"{term}\t{len(postings)}\t{postings_out.tell()}\n")
            items = []
            for doc, (tf, boost, positions) in sorted(postings.items()):
                weight = (1 + math.log10(tf)) * idf * (1 + boost)
                squared_lengths[doc] += weight * weight
                items.append(f"{doc}:{weight:.4f}:{positions}")
            postings_out.write(f"{term}\t{' '.join(items)}\n")
            num_terms += 1
    for handle in handles:
        handle.close()
    for path in partials:
        path.unlink()
    return num_terms, [math.sqrt(total) for total in squared_lengths]

# If at most 1 of the 64 bits differs, at least one 32-bit half is identical,
def find_near_duplicate(fingerprint, fingerprints, buckets):
    halves = divmod(fingerprint, 1 << HALF_BITS)
    for half, bucket in zip(halves, buckets):
        for doc_id in bucket.get(half, []):
            if (fingerprint ^ fingerprints[doc_id]).bit_count() <= MAX_DIFFERENT_BITS:
                return doc_id
    for half, bucket in zip(halves, buckets):
        bucket.setdefault(half, []).append(len(fingerprints))
    fingerprints.append(fingerprint)
    return None

def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python indexer.py /path/to/DEV")

    #a mistyped path stops before touching my index
    files = sorted(Path(sys.argv[1]).rglob("*.json"))
    if not files:
        sys.exit(f"no .json files found in {sys.argv[1]}")
    INDEX_DIR.mkdir(exist_ok=True)
    (INDEX_DIR / "docs.tsv").unlink(missing_ok=True)  # marks a complete index
    print(f"Indexing {len(files):,} files...")
    start = time.time()

    partials, doc_ids, urls = build_partials(files)
    out_links, anchor_partial = process_links(doc_ids, len(urls), len(partials))
    partials.append(anchor_partial)
    ranks = pagerank(out_links)
    print(f"Merging {len(partials)} partial indexes...")
    num_terms, lengths = merge_partials(partials, len(urls))

    # one line per page: url, length, PageRank
    with open(INDEX_DIR / "docs.tsv", "w", encoding="utf-8", errors="ignore") as docs_out:
        for url, length, rank in zip(urls, lengths, ranks):
            docs_out.write(f"{url}\t{length:.4f}\t{rank:.4f}\n")

    size_kb = sum(f.stat().st_size for f in INDEX_DIR.iterdir()) / 1024
    print(f"Done in {time.time() - start:.0f}s: {len(urls):,} unique pages ({len(doc_ids) - len(urls):,} near duplicates merged), {num_terms:,} unique terms, {size_kb:,.0f} KB on disk")

if __name__ == "__main__":
    main()
