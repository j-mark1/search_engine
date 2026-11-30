import re
import warnings
from functools import lru_cache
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
