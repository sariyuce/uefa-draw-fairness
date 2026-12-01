"""Fields: 36 teams with a pot and an association each.

A Field is three parallel lists indexed 0..n-1: names, pot (0-based), assoc (int).
Real fields come from the dataset JSONs in data/draws; synthetic
fields are built from an association profile [(a1, b1), ...] (see profiles.py).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

DATASETS = Path(__file__).resolve().parents[2] / "data" / "draws"

REAL = ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27",
        "uecl-25-26", "uecl-26-27"]


@dataclass
class Field:
    names: list
    pot: list      # pot index 0..P-1
    assoc: list    # association index
    assoc_names: list

    @property
    def n(self):
        return len(self.names)

    @property
    def n_pots(self):
        return max(self.pot) + 1

    def assoc_sizes(self):
        sizes = {}
        for a in self.assoc:
            sizes[a] = sizes.get(a, 0) + 1
        return sizes


def load_real(name: str):
    """Return (Field, undirected edge list as index pairs) for a real draw."""
    d = json.loads((DATASETS / f"{name}.json").read_text())
    nodes = sorted(d["nodes"], key=lambda x: (x["pot"], x["id"]))
    idx = {x["id"]: i for i, x in enumerate(nodes)}
    cnames = sorted({x["country"] for x in nodes})
    cidx = {c: i for i, c in enumerate(cnames)}
    f = Field([x["label"] for x in nodes], [x["pot"] - 1 for x in nodes],
              [cidx[x["country"]] for x in nodes], cnames)
    edges = [(idx[e["source"]], idx[e["target"]]) for e in d["edges"]]
    return f, edges


def from_profile(pairs, placement: str = "spread", rng: random.Random | None = None,
                 n_pots: int = 4, pot_size: int = 9) -> Field:
    """Field with the association profile [(a1, b1), (a2, b2), ...]: b_x associations
    of a_x teams each, sum a_x * b_x = n. Associations are numbered largest first.

    placement:
      spread - teams of the larger associations go to successive pots, round-robin
      top    - larger associations fill pot 0 first, then pot 1, ...
      random - uniformly random positions (needs rng)
      empirical - pots resampled from the real UCL fields: each club copies the pot of a
               random real club whose association is in the same size class (1, 2-3, 4+),
               ties broken at random, then the 36 clubs are cut into pots (needs rng)
    """
    n = n_pots * pot_size
    sizes = sorted((a for a, b in pairs for _ in range(b)), reverse=True)
    assert sum(sizes) == n, pairs
    labels = [i for i, a in enumerate(sizes) for _ in range(a)]
    if placement == "empirical":
        pool = _empirical_pool()
        score = [rng.choice(pool[_size_class(sizes[lab])]) + rng.random() for lab in labels]
        order = sorted(range(n), key=lambda i: score[i])
        slots = [0] * n
        for pos, i in enumerate(order):
            slots[i] = pos
    elif placement == "top":
        slots = list(range(n))                             # slot s -> pot s // pot_size
    elif placement == "spread":
        slots = [(s % n_pots) * pot_size + s // n_pots for s in range(n)]
    elif placement == "random":
        slots = list(range(n))
        rng.shuffle(slots)
    else:
        raise ValueError(placement)
    assoc = [None] * n
    for lab, s in zip(labels, slots):
        assoc[s] = lab
    pot = [s // pot_size for s in range(n)]
    return Field([f"t{s}" for s in range(n)], pot, assoc, [f"c{i}" for i in range(len(sizes))])


def _size_class(a: int) -> int:
    return 0 if a == 1 else (1 if a <= 3 else 2)


_POOL = None


def _empirical_pool():
    """Pots of real UCL clubs, by size class of their association."""
    global _POOL
    if _POOL is None:
        _POOL = {0: [], 1: [], 2: []}
        for name in ("ucl-24-25", "ucl-25-26", "ucl-26-27"):
            f, _ = load_real(name)
            sz = f.assoc_sizes()
            for v in range(f.n):
                _POOL[_size_class(sz[f.assoc[v]])].append(f.pot[v])
    return _POOL


def synthetic(A: int, B: int, placement: str = "spread", rng: random.Random | None = None) -> Field:
    """Two-parameter special case: B associations of A teams, the rest singletons."""
    pairs = [(A, B), (1, 36 - A * B)] if A > 1 else [(1, 36)]
    return from_profile(pairs, placement, rng)
