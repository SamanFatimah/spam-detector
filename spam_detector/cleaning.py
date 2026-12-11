"""
cleaning.py - Text cleaning using two SEARCH algorithms

1. BFS (Breadth-First Search)  -> decodes disguised words
       "fr33"  -> "free"     "c@$h" -> "cash"     "v1agra" -> "viagra"
   Each BFS level = one more character substitution, so BFS always finds
   the real word that needs the FEWEST changes.

2. DFS with backtracking        -> splits joined-up words
       "clickhereforfreemoney" -> "click here for free money"
   DFS tries a dictionary word as the first piece, then recursively splits
   the rest. If it gets stuck, it backtracks and tries another piece.
"""

import re
from collections import deque

# ---------------------------------------------------------------------------
# Characters spammers use instead of letters
# ---------------------------------------------------------------------------
SUBSTITUTIONS = {
    "0": ["o"], "1": ["i", "l"], "3": ["e"], "4": ["a"], "5": ["s"],
    "7": ["t"], "8": ["b"], "9": ["g"], "@": ["a"], "$": ["s"],
    "!": ["i"], "|": ["l"], "+": ["t"],
}

# ---------------------------------------------------------------------------
# Base dictionary (common English words + typical spam words).
# train.py adds every frequent word from the dataset on top of this.
# ---------------------------------------------------------------------------
BASE_WORDS = """
a i am an and are as at be been but by can could did do does for from get got
had has have he her here him his how if in into is it its just like me more my
no not now of on one or our out over please so some than that the their them
then there these they this to up us was we were what when where which who why
will with would you your yours all any about after again also always another
back because before best better big both call came come day days dear did down
each even every find first free friend go going good great hello help hi home
hope know last let life little long look love made make many may meet message
money month more most much must name need new next night nothing number off
offer old only open other own part people phone place price really right said
same say see send sent should show since small start still stop sure take tell
thank thanks thing think time today together too try two under until use very
want way week well went while win work world year years yes yet already around
attached attachment agenda budget class course deadline discuss document draft
email exam feedback file files following forward group homework job lab lecture
lunch meeting minutes monday tuesday wednesday thursday friday saturday sunday
morning afternoon evening notes office plan presentation professor project
question questions regards reminder report review schedule semester slides
student students submit submission team teacher tomorrow update weekend
yesterday assignment university campus dinner family mom dad birthday party
photos trip ticket tickets flight hotel reservation confirm confirmation
account bank card cash cheap claim click congratulations credit deal discount
dollar dollars earn exclusive expire expires fast gift guaranteed income
investment limited loan lottery million millions offer order password pharmacy
pills prize promotion purchase rich risk sale save selected special subscribe
unsubscribe urgent verify viagra winner winning won bonus casino bitcoin crypto
cheap weight loss buy act instant approved apply cost lowest rate rates refund
reward rewards secret amazing incredible miracle trial unlimited instantly
access security suspended login link visit website online here now hurry
""".split()

DICTIONARY = set(BASE_WORDS)
_cache = {}


def load_dictionary(words):
    """Add extra words (e.g. from the training dataset) to the dictionary."""
    DICTIONARY.update(w for w in words if w.isalpha() and 2 <= len(w) <= 20)
    _cache.clear()


def is_word(w):
    return w in DICTIONARY and (len(w) > 1 or w in ("a", "i"))


# ---------------------------------------------------------------------------
# 1) BFS - decode disguised words
# ---------------------------------------------------------------------------
def bfs_decode(word, max_depth=5, trace=False):
    """
    Breadth-first search over character substitutions.
    State     = a version of the word
    Neighbour = the same word with ONE symbol replaced by a letter
    Goal      = a word that exists in the dictionary

    Returns the decoded word (or None). If trace=True, returns
    (result, levels) where levels[d] = list of states explored at depth d.
    """
    queue = deque([(word, 0)])
    visited = {word}
    levels = {}

    while queue:
        current, depth = queue.popleft()          # FIFO -> breadth first
        levels.setdefault(depth, []).append(current)

        if is_word(current):                       # goal test
            return (current, levels) if trace else current
        if depth == max_depth:
            continue

        for i, ch in enumerate(current):           # expand neighbours
            for letter in SUBSTITUTIONS.get(ch, []):
                nxt = current[:i] + letter + current[i + 1:]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, depth + 1))

    return (None, levels) if trace else None


# ---------------------------------------------------------------------------
# 2) DFS - split joined-up words
# ---------------------------------------------------------------------------
def dfs_split(text, trace=False):
    """
    Depth-first search with backtracking.
    Tries the LONGEST dictionary word first as the next piece, then
    recursively splits the rest. If the rest can't be split, backtracks.

    Returns a list of words (or None). If trace=True, returns
    (result, steps) where steps is a readable log of the search.
    """
    steps = []
    failed = set()            # positions we already know are dead ends

    def dfs(start, depth):
        if start == len(text):
            return []
        if start in failed:
            return None
        for end in range(len(text), start, -1):    # longest piece first
            piece = text[start:end]
            if is_word(piece):
                if trace:
                    steps.append(("  " * depth) + f"try '{piece}'")
                rest = dfs(end, depth + 1)
                if rest is not None:
                    return [piece] + rest
                if trace:
                    steps.append(("  " * depth) + f"backtrack from '{piece}'")
        failed.add(start)
        return None

    result = dfs(0, 0)
    return (result, steps) if trace else result


# ---------------------------------------------------------------------------
# Full cleaning pipeline
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
EDGE_PUNCT = ".,?;:\"'()[]{}<>!*-_=~#%^&/\\"


def _decode_token(tok):
    """BFS step for one token. Returns (new_token, changed?)."""
    if tok in _cache:
        return _cache[tok]
    out = (tok, False)
    has_letter = any(c.isalpha() for c in tok)
    has_symbol = any(c in SUBSTITUTIONS for c in tok)
    if has_letter and has_symbol and not is_word(tok) and len(tok) <= 20:
        decoded = bfs_decode(tok)
        if decoded:
            out = (decoded, True)
    _cache[tok] = out
    return out


def _split_token(tok):
    """DFS step for one alphabetic token. Returns list of words or None."""
    key = "#split#" + tok
    if key in _cache:
        return _cache[key]
    out = None
    if len(tok) >= 6 and len(tok) <= 30 and not is_word(tok):
        parts = dfs_split(tok)
        if parts and len(parts) > 1:
            out = parts
    _cache[key] = out
    return out


def clean_text(text, return_steps=False):
    """
    lowercase -> replace links/emails -> BFS decode -> remove symbols
    -> DFS split -> cleaned text
    """
    steps = []
    text = str(text).lower()
    text = URL_RE.sub(" link ", text)
    text = EMAIL_RE.sub(" emailaddress ", text)

    words = []
    for raw in text.split():
        tok = raw.strip(EDGE_PUNCT)
        if not tok or tok.isdigit():
            continue

        # Step 1: BFS decoding
        tok2, changed = _decode_token(tok)
        if changed:
            steps.append(("BFS", tok, tok2))

        # remove anything that is still not a letter
        for part in re.sub(r"[^a-z]", " ", tok2).split():
            # Step 2: DFS splitting
            pieces = _split_token(part)
            if pieces:
                steps.append(("DFS", part, " ".join(pieces)))
                words.extend(pieces)
            else:
                words.append(part)

    cleaned = " ".join(words)
    return (cleaned, steps) if return_steps else cleaned


if __name__ == "__main__":
    demo = "CONGRATULATIONS!!! You w0n FR33 c@$h. clickhereforfreemoney now: http://bad.site"
    cleaned, steps = clean_text(demo, return_steps=True)
    print("Original:", demo)
    print("Cleaned :", cleaned)
    for s in steps:
        print(f"  {s[0]}: {s[1]} -> {s[2]}")
    print(bfs_decode("fr33", trace=True))
    print(dfs_split("clickhereforfreemoney", trace=True))
