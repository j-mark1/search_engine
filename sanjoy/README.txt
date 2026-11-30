Setup (Python 3.10 or newer)
    pip install -r requirements.txt

### 1. Build the index
    python indexer.py /path/to/DEV

    Give it the folder that contains the domain folders of developer.zip.
    It takes about 3 to 5 minutes on a laptop and writes three files into index/:
        postings.txt   term -> page:weight:positions ...   (the inverted index)
        lexicon.tsv    term -> document frequency, byte offset in postings.txt
        docs.tsv       page -> url, vector length, PageRank

### 2. Start the search prompt
    python search.py

### 3. Run a query
    search> machine learning
    The top 5 pages are printed with their scores and the query time.
    Press Enter on an empty line to quit.

### Files
    tokenizer.py    tokens, stemming, important tags, links, simhash fingerprint
    pagerank.py     PageRank
    indexer.py      partial indexes on disk, k-way merge, tf-idf weights
    search.py       query processing and ranking

See TEST.txt for the queries used to evaluate and improve the engine.