from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.models.base import Recommender

ScoringMode = Literal["count", "bayesian"]


@dataclass(frozen=True)
class PopularityConfig:
    mode: ScoringMode = "count"
    min_ratings: int = 10
    global_mean: float | None = None


class PopularityRecommender(Recommender):
    def __init__(self, config: PopularityConfig | None = None):
        self.config = config or PopularityConfig()
        self._ranked_items: np.ndarray | None = None
        self._seen: dict[int, set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        self._seen = (
            train.groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

        stats = (
            train.groupby("movieId")["rating"]
            .agg(count="count", mean="mean")
            .reset_index()
        )

        if self.config.mode == "count":
            stats["score"] = stats["count"]
        elif self.config.mode == "bayesian":
            m = self.config.min_ratings
            C = self.config.global_mean or train["rating"].mean()
            stats["score"] = (
                (stats["count"] * stats["mean"] + m * C)
                / (stats["count"] + m)
            )
        else:
            raise ValueError(f"Unknown mode: {self.config.mode}")

        stats = stats.sort_values("score", ascending=False)
        self._ranked_items = stats["movieId"].to_numpy()

    def recommend(
        self,
        user_ids: list[int],
        k: int,
        exclude_seen: bool = True,
    ) -> dict[int, list[int]]:
        if self._ranked_items is None:
            raise RuntimeError("Call fit() before recommend()")

        result: dict[int, list[int]] = {}
        for uid in user_ids:
            result[uid] = self._top_k_for_user(uid, k, exclude_seen)
        return result

    def _top_k_for_user(
        self,
        user_id: int,
        k: int,
        exclude_seen: bool,
    ) -> list[int]:
        if not exclude_seen:
            return self._ranked_items[:k].tolist()

        seen = self._seen.get(user_id, set())
        if not seen:
            return self._ranked_items[:k].tolist()

        out: list[int] = []
        for mid in self._ranked_items:
            if mid in seen:
                continue
            out.append(int(mid))
            if len(out) == k:
                break
        return out