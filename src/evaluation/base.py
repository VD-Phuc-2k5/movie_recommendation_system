from typing import Protocol

import pandas as pd


class RankingMetric(Protocol):
    name: str

    def compute(
        self,
        recs: dict[int, list[int]],
        ground_truth: dict[int, set[int]],
        k: int,
    ) -> float: ...


class CatalogMetric(Protocol):
    name: str

    def compute(
        self,
        recs: dict[int, list[int]],
        movies: pd.DataFrame | None = None,
    ) -> float: ...