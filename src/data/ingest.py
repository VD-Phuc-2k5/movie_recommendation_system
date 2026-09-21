from pathlib import Path

import pandas as pd

from src.data.factory import LoaderFactory
from src.data.ports import DataLoader, DataWriter
from src.data.writers.parquet_writer import ParquetWriter


class IngestPipeline:
    def __init__(self, loader: DataLoader, writer: DataWriter):
        self.loader = loader
        self.writer = writer

    def run(self) -> None:
        ratings = self.loader.load_ratings()
        self._log_ratings(ratings)
        ratings_path = self.writer.write(ratings, "ratings")

        movies = self.loader.load_movies()
        self._log_movies(movies)
        movies_path = self.writer.write(movies, "movies")

        print(f"Wrote: {ratings_path}")
        print(f"Wrote: {movies_path}")

    @staticmethod
    def _log_ratings(df: pd.DataFrame) -> None:
        print(
            f"[ratings] rows={len(df):,} | users={df.userId.nunique():,} "
            f"| movies={df.movieId.nunique():,}"
        )
        print(
            f"[ratings] time: "
            f"{pd.to_datetime(df.timestamp.min(), unit='s')} → "
            f"{pd.to_datetime(df.timestamp.max(), unit='s')}"
        )

    @staticmethod
    def _log_movies(df: pd.DataFrame) -> None:
        print(f"[movies] rows={len(df):,}")


def main() -> None:
    loader = LoaderFactory.create("ml-100k", Path("data/ml-100k"))
    writer = ParquetWriter(Path("data/processed"))
    IngestPipeline(loader, writer).run()


if __name__ == "__main__":
    main()
