"""MinHash signatures and banded LSH over three-word shingles.

A shingle is three consecutive normalised tokens. Each shingle is hashed once to a
64-bit integer with blake2b, and the 128 hash functions are universal hashes
h_i(x) = (a_i * x + b_i) mod p over the Mersenne prime p = 2^61 - 1, with (a_i, b_i)
drawn from a fixed seed. A signature keeps the minimum of each h_i over the set, so
Pr[sig_i(A) == sig_i(B)] = J(A, B) and the fraction of equal components estimates J.

LSH splits the signature into `bands` bands of `rows` rows. Two sets become candidates
when any band matches exactly, which happens with probability 1 - (1 - J^rows)^bands.
"""

import hashlib
import random
import re

NUM_PERM = 128
SHINGLE_K = 3
PRIME = (1 << 61) - 1
MAX_HASH = (1 << 64) - 1
SEED = 580

_TOKEN = re.compile(r"[a-z0-9]+")
_HEXISH = re.compile(r"^[0-9a-f]+$")
_DIGITS = re.compile(r"\d+")


def tokens(text, mask_numbers=False):
    """Lower-case alphanumeric tokens. With mask_numbers, every number (and hex id) becomes '0'."""
    toks = _TOKEN.findall(str(text).lower())
    if mask_numbers:
        toks = ["0" if _HEXISH.match(t) and any(c.isdigit() for c in t) else _DIGITS.sub("0", t)
                for t in toks]
    return toks


def shingles(text, k=SHINGLE_K, mask_numbers=False):
    """The set of k-word shingles of `text` (a short text yields its whole token run)."""
    toks = tokens(text, mask_numbers)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard similarity of two sets."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class MinHasher:
    """Turns shingle sets into fixed-length MinHash signatures."""

    def __init__(self, num_perm=NUM_PERM, seed=SEED):
        rng = random.Random(seed)
        self.num_perm = num_perm
        self.params = [(rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(num_perm)]

    @staticmethod
    def _base_hash(shingle):
        return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")

    def signature(self, shingle_set):
        """Tuple of num_perm minima; the empty set gets the all-MAX signature."""
        if not shingle_set:
            return (MAX_HASH,) * self.num_perm
        xs = [self._base_hash(s) for s in shingle_set]
        return tuple(min((a * x + b) % PRIME for x in xs) for a, b in self.params)

    def signature_of_text(self, text, mask_numbers=False):
        return self.signature(shingles(text, mask_numbers=mask_numbers))


def estimate(sig_a, sig_b):
    """Estimated Jaccard: the fraction of positions where two signatures agree."""
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)


class LSHIndex:
    """Banded LSH over MinHash signatures, mapping keys to signatures and payloads."""

    def __init__(self, num_perm=NUM_PERM, bands=32):
        if num_perm % bands:
            raise ValueError("bands must divide num_perm")
        self.bands, self.rows = bands, num_perm // bands
        self.buckets = [dict() for _ in range(bands)]
        self.signatures = {}
        self.payloads = {}

    def _band_keys(self, sig):
        r = self.rows
        return [tuple(sig[i * r:(i + 1) * r]) for i in range(self.bands)]

    def add(self, key, sig, payload=None):
        self.signatures[key] = sig
        self.payloads[key] = payload
        for band, bucket in zip(self._band_keys(sig), self.buckets):
            bucket.setdefault(band, []).append(key)

    def candidates(self, sig):
        """Keys sharing at least one band with `sig`, in insertion order."""
        found = {}
        for band, bucket in zip(self._band_keys(sig), self.buckets):
            for key in bucket.get(band, ()):
                found[key] = None
        return list(found)

    def query(self, sig, threshold=0.0):
        """[(estimated J, key)] for LSH candidates with estimate >= threshold, best first."""
        scored = [(estimate(sig, self.signatures[k]), k) for k in self.candidates(sig)]
        return sorted((s for s in scored if s[0] >= threshold), key=lambda s: -s[0])

    def __len__(self):
        return len(self.signatures)


def candidate_probability(j, bands, rows):
    """Probability that a pair with Jaccard j shares at least one LSH band."""
    return 1.0 - (1.0 - j ** rows) ** bands
