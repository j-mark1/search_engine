import heapq
import math
import sys
import time
from bisect import bisect_right
from collections import Counter
from itertools import islice
from pathlib import Path

from tokenizer import tokenize_text

INDEX_DIR = Path(__file__).parent / "index"
RESULTS_TO_SHOW = 5
SAMPLE_EVERY = 100 # one lexicon term kept in memory out of every 100 (memory is minimal with almost instant lookup @ 100)
COVERAGE_TIERS = (0.75, 0.4, 0.0) #share of the query's total idf that a page contains
CONTENDERS = 1000 # best pages get more expensive phrase check
ALPHA = 0.7 # query part of score v. PageRank part
BETA = 0.3 # tf-idf without length normalization vs. cosine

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
        self.urls, self.lengths, ranks = [], [], []
        with open(INDEX_DIR / "docs.tsv", encoding="utf-8") as file:
            for line in file:
                url, length, rank = line.split("\t")
                self.urls.append(url)
                self.lengths.append(float(length) or 1.0)
                ranks.append(float(rank))
        # PageRank very skewed so take the log and scale it into [0, 1]
        lowest = min(ranks)
        scale = math.log(max(ranks) / lowest) or 1.0
        self.quality = [math.log(rank / lowest) / scale for rank in ranks]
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
            doc, weight, positions = item.split(":")
            postings[int(doc)] = float(weight), positions
        return postings

    # how much of the query appears in the same order and at the same distances.
    # 0 = no two words line up, 1 = the whole phrase
    def phrase_weight(self, doc, query_terms, postings):
        if len(query_terms) == 1:
            return 0.0
        starts = Counter()
        for slot, term in enumerate(query_terms):
            text = postings.get(term, {}).get(doc, (0, ""))[1]
            if text:
                starts.update(int(position) - slot for position in text.split(","))
        return max(max(starts.values(), default=0) - 1, 0) / (len(query_terms) - 1)


    def search(self, query):
        query_terms = tokenize_text(query)
        num_docs = len(self.urls)
        idf, postings = {}, {}
        for term in set(query_terms):
            entry = self.find_term(term)
            if entry is not None:
                idf[term] = math.log10(num_docs / entry[0])
                postings[term] = self.read_postings(entry[1])
        if not postings:
            return 0, []

        # add each term's contribution to one accumulator per page.
        query_weights = {term: (1 + math.log10(query_terms.count(term))) * idf[term] for term in postings}
        query_length = math.sqrt(sum(weight * weight for weight in query_weights.values())) or 1.0
        dots, coverage = {}, {}
        for term, pages in postings.items():
            query_weight = query_weights[term] / query_length
            for doc, (weight,_) in pages.items():
                dots[doc] = dots.get(doc, 0.0) + weight * query_weight
                coverage[doc] = coverage.get(doc, 0.0) + idf[term]

        # S = ALPHA * [BETA * tfidf + (1 - BETA) * cos] * (1 + phrase) + (1 - ALPHA) * g
        # tfidf is the dot product, scaled so the best page gets 1; cos divides it by the page length.
        # The field weight P is already inside every stored weight, so it counts in both.
        best_dot = max(dots.values()) or 1.0

        def score(doc, phrase=0.0):
            tfidf = dots[doc] / best_dot
            cosine = dots[doc] / self.lengths[doc]
            return ALPHA * (BETA * tfidf + (1 - BETA) * cosine) * (1 + phrase) + (1 - ALPHA) * self.quality[doc]

        # Soft conjunction so that pages covering most of the query come first. A lower tier is used only
        # to fill up the results. Coverage is measured in idf, so missing "of" costs almost nothing.
        total_idf = sum(idf.values())
        results = {}
        for level in COVERAGE_TIERS:
            tier = [doc for doc in dots if doc not in results and coverage[doc] >= level * total_idf]
            contenders = heapq.nlargest(CONTENDERS, tier, key=score)
            finals = {doc: score(doc, self.phrase_weight(doc, query_terms, postings)) for doc in contenders}
            for doc in heapq.nlargest(RESULTS_TO_SHOW - len(results), finals, key=finals.get):
                results[doc] = finals[doc]
            if len(results) == RESULTS_TO_SHOW:
                break
        return len(dots), [(self.urls[doc], value) for doc, value in results.items()]

def main():
    if not (INDEX_DIR / "docs.tsv").exists(): # docs.tsv only exists once a build has fully finished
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
        print(f"{matches:,} pages contain a query word ({elapsed_ms:.0f} ms)")
        for rank, (url, score) in enumerate(results, 1):
            print(f"  {rank}. {url}   (score {score:.2f})")
        print()


if __name__ == "__main__":
    main()