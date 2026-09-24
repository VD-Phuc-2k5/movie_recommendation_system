from __future__ import annotations

import pandas as pd


class Coverage:
    name = "Coverage"

    def compute(
        self,
        recs: dict[int, list[int]],
        movies: pd.DataFrame | None = None,
    ) -> float:
        recommended: set[int] = set()
        for items in recs.values():
            recommended.update(items)
        if movies is None:
            raise ValueError("Coverage requires movies DataFrame")
        total = movies["movieId"].nunique()
        return len(recommended) / total if total > 0 else 0.0


class Diversity:
    name = "Diversity"

    def __init__(self, item_genres: dict[int, set[str]]):
        self.item_genres = item_genres

    def compute(
        self,
        recs: dict[int, list[int]],
        movies: pd.DataFrame | None = None,
    ) -> float:
        scores: list[float] = []
        for items in recs.values():
            if len(items) < 2:
                continue
            sim_sum = 0.0
            pairs = 0
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    sim_sum += self._jaccard(items[i], items[j])
                    pairs += 1
            if pairs > 0:
                scores.append(1.0 - sim_sum / pairs)
        return sum(scores) / len(scores) if scores else 0.0

    def _jaccard(self, a: int, b: int) -> float:
        ga = self.item_genres.get(a, set())
        gb = self.item_genres.get(b, set())
        if not ga and not gb:
            return 0.0
        union = ga | gb
        if not union:
            return 0.0
        return len(ga & gb) / len(union)