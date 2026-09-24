from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import Recommender


class RandomRecommender(Recommender):
    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._all_items: np.ndarray | None = None
        self._seen: dict[int, set[int]] = {}

    def fit(self, train: pd.DataFrame) -> None:
        self._all_items = train["movieId"].unique()
        self._seen = (
            train.groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

    def recommend(
        self,
        user_ids: list[int],
        k: int,
        exclude_seen: bool = True,
    ) -> dict[int, list[int]]:
        if self._all_items is None:
            raise RuntimeError("Call fit() before recommend()")

        result: dict[int, list[int]] = {}
        for uid in user_ids:
            candidates = self._candidates(uid, exclude_seen)
            if len(candidates) <= k:
                result[uid] = list(candidates)
                continue
            picked = self._rng.choice(candidates, size=k, replace=False)
            result[uid] = picked.tolist()
        return result

    def _candidates(self, user_id: int, exclude_seen: bool) -> np.ndarray:
        if not exclude_seen:
            return self._all_items
        seen = self._seen.get(user_id, set())
        if not seen:
            return self._all_items
        mask = ~np.isin(self._all_items, list(seen))
        return self._all_items[mask]