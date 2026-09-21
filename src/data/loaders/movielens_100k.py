from pathlib import Path

import pandas as pd

from src.schema import RATINGS_COLUMNS
from src.data.loaders.base import BaseLoader

GENRE_COLS = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

ITEM_COLS = [
    "movieId",
    "title",
    "release_date",
    "video_release",
    "imdb_url",
    *GENRE_COLS,
]


class MovieLens100KLoader(BaseLoader):
    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def _read_ratings(self) -> pd.DataFrame:
        path = self.raw_dir / "u.data"
        self._require(path)
        return pd.read_csv(path, sep="\t", names=RATINGS_COLUMNS, engine="python")

    def _read_movies(self) -> pd.DataFrame:
        path = self.raw_dir / "u.item"
        self._require(path)
        df = pd.read_csv(
            path,
            sep="|",
            names=ITEM_COLS,
            encoding="latin-1",
            engine="python",
        )
        df["genres"] = df.apply(lambda r: [g for g in GENRE_COLS if r[g] == 1], axis=1)
        df["movieId"] = df["movieId"].astype(int)
        return df

    @staticmethod
    def _require(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"File {path} does not exist.")
