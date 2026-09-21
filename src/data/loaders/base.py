from abc import ABC, abstractmethod

import pandas as pd

from src.schema import RATINGS_SCHEMA, RATINGS_COLUMNS, MOVIES_COLUMNS


class BaseLoader(ABC):
    def load_ratings(self) -> pd.DataFrame:
        df = self._read_ratings()
        return self._transform_ratings(df)

    def load_movies(self) -> pd.DataFrame:
        df = self._read_movies()
        return self._transform_movies(df)

    @abstractmethod
    def _read_ratings(self) -> pd.DataFrame: ...

    @abstractmethod
    def _read_movies(self) -> pd.DataFrame: ...

    def _transform_ratings(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.astype(RATINGS_SCHEMA)
        df = df.drop_duplicates(subset=["userId", "movieId", "timestamp"])
        return df.reset_index(drop=True)

    def _transform_movies(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[MOVIES_COLUMNS].reset_index(drop=True)
