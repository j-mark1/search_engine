import heapq
import math
import sys
import time
from bisect import bisect_right
from itertools import islice
from pathlib import Path

from tokenizer import tokenize_text

INDEX_DIR = Path(__file__).parent / "index"
RESULTS_TO_SHOW = 5
SAMPLE_EVERY = 100 # one lexicon term kept in memory out of every 100 (memory is minimal with almost instant lookup @ 100)

class SearchEngine:
    def __init__(self):
        # remembering hte byte offset of every 100th lexicon line
        self.lexicon_file = open (INDEX_DIR / "lexicon.tsv", "rb")
        self.sample_terms, self.sample_offsets = [], []
        offset = 0
        for number, line in enumerate (self.lexicon_file):
            if number % SAMPLE_EVERY == 0:
                self.sample_terms.append(line.split(b"\t", 1)[0].decode())
                self.sample_offsets.append(offset)
            offset += len(line)
        with open(INDEX_DIR / "docs.tsv", encoding="utf-8") as file:
            self.urls = [line.rstrip("\n").split("\t", 1)[1] for line in file]
        with open(INDEX_DIR / "norms.txt", encoding="utf-8") as file:
            self.lengths = [float(line) or 1.0 for line in file]
        self.postings_file = open(INDEX_DIR / "postings.txt", "rb")

    def find_term(self, term):
        #(df, offset of the posting), or None. Reads at most SAMPLE_EVERY lexicon lines.
        slot = bisect_right(self.sample_terms, term) -1
        if slot < 0:
            return None
        self.lexicon_file.seek(self.sample_offsets[slot])
        for line in islice(self.lexicon_file, SAMPLE_EVERY):
            found, df, offset = line.decode().split("\t")
            if found == term:
                return int(df), int(offset)
        return None

    def read_postings(self, offset):
        self.postings_file.seek(offset)
        line = self.postings_file.readline().decode()
        postings = {}
        for item in line.split("\t")[1].rstrip().split(" "):
            doc, weight = item.split(":")
            postings[int(doc)] = float(weight)
        return postings

    def search(self, query):
        terms = list(dict.fromkeys(tokenize_text(query)))
        entries = {term: self.find_term(term) for term in terms}
        if not terms or None in entries.values():
            return 0, []
        terms.sort(key=lambda term: entries[term][0])

        scores = None
        for term in terms:
            df, offset = entries[term]
            query_weight = math.log10(len(self.urls) / df)
            postings = self.read_postings(offset)
            if scores is None:
                scores = {doc: weight * query_weight for doc, weight in postings.items()}
            else:
                scores = {doc: score + postings[doc] * query_weight for doc, score in scores.items() if doc in postings}
            if not scores:
                return 0, []

        cosine = {doc: score / self.lengths[doc] for doc, score in scores.items()}
        best = heapq.nlargest(RESULTS_TO_SHOW, cosine.items(), key=lambda item: item[1])
        return len(cosine), [(self.urls[doc], score) for doc, score in best]

def main():
    if not (INDEX_DIR / "lexicon.tsv").exists():
        sys.exit("No index found. Run: python indexer.py /path/to/DEV")
    print("Loading...")
    engine = SearchEngine()
    print(f"Ready: {len(engine.urls):,} pages. Press Enter on an empty line to quit.\n")
    while True:
        try:
            query = input("search> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        start = time.perf_counter()
        matches, results = engine.search(query)
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"{matches:,} pages contain all terms ({elapsed_ms:.0f} ms)")
        for rank, (url, score) in enumerate(results, 1):
            print(f"  {rank}. {url}   (score {score:.2f})")
        print()


if __name__ == "__main__":
    main()