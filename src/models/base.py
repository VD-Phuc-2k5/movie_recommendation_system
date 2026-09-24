from typing import Protocol

import pandas as pd


class Recommender(Protocol):
    def recommend(
        self,
        user_ids: list[int],
        k: int,
        exclude_seen: bool = True,
    ) -> dict[int, list[int]]:
        ...

    def fit(self, train: pd.DataFrame) -> None:
        ...