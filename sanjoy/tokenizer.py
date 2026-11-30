import hashlib
import re
import warnings
from functools import lru_cache
from urllib.parse import urldefrag, urljoin
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning, XMLParsedAsHTMLWarning
from nltk.stem import PorterStemmer

# parsing XML feeds as HTML is fine
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
# P(t, D) in the scoring formula so the boost a word gets for being in an important tag
FIELD_WEIGHTS = {"title": 1.0, "h1": 0.75, "h2": 0.5, "h3": 0.5, "b": 0.25, "strong": 0.25}
# every word is indexed and counted - only the first 20,000 words of a page get a pos
MAX_POSITION = 20_000
SHINGLE_SIZE = 3
FINGERPRINT_BITS = 64
_stemmer = PorterStemmer()

@lru_cache(maxsize=50_000)
def stem(word):
    return _stemmer.stem(word)


# Used for pages and queries since both sides must be tokenized the same way.
def tokenize_text(text):
    return [stem(match.group()) for match in TOKEN_PATTERN.finditer(text.lower())]

# lxml repairs broken HTML. Scripts and styles are code, not page text.
def make_soup(html):
    soup = BeautifulSoup(html, "lxml")
    for junk in soup(["script", "style"]):
        junk.decompose()
    return soup

# Each tag type counts once per term. e.g. repeating a bold word does not help.
def field_weights(soup):
    weights = {}
    for tag_name, weight in FIELD_WEIGHTS.items():
        terms = set()
        for tag in soup.find_all(tag_name):
            terms.update(tokenize_text(tag.get_text(" ")))
        for term in terms:
            weights[term] = weights.get(term, 0) + weight
    return weights

# Drops the #fragment, and any whitespace that would break our tab-separated files.
def clean_url(url):
    return "".join(urldefrag(url)[0].split())

# Two spellings of one address (http/https, trailing slash) get the same key.
def url_key(url):
    return re.sub("^https?://", "", clean_url(url)).rstrip("/")

# key of the linked page: set of words in the link text
def page_links(soup, url):
    links = {}
    for anchor in soup.find_all("a", href=True):
        try:
            target = url_key(urljoin(url, anchor["href"]))
        except ValueError:  # malformed href, e.g. "http://["
            continue
        links.setdefault(target, set()).update(tokenize_text(anchor.get_text(" ")))
    return links

# Simhash so each distinct 3-word shingle votes +1/-1 on every bit of the fingerprint.
def simhash(words):
    votes = [0] * FINGERPRINT_BITS
    words = words[:MAX_POSITION]
    shingles = {" ".join(words[i:i + SHINGLE_SIZE]) for i in range(max(1, len(words) - SHINGLE_SIZE + 1))}
    for shingle in shingles:
        bits = int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")
        for i in range(FINGERPRINT_BITS):
            votes[i] += 1 if bits >> i & 1 else -1
    return sum(1 << i for i in range(FINGERPRINT_BITS) if votes[i] > 0)