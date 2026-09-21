from pathlib import Path
from typing import Protocol

import pandas as pd


class DataLoader(Protocol):
    def load_ratings(self) -> pd.DataFrame: ...
    def load_movies(self) -> pd.DataFrame: ...


class DataWriter(Protocol):
    def write(self, df: pd.DataFrame, name: str) -> Path: ...
