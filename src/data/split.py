from pathlib import Path

import pandas as pd

from src.data.splitters.base import BaseSplitter
from src.data.splitters.time_based import TimeBasedSplitter
from src.data.writers.parquet_writer import ParquetWriter


class SplitPipeline:
    def __init__(
        self,
        splitter: BaseSplitter,
        writer: ParquetWriter,
        input_path: Path,
    ):
        self.splitter = splitter
        self.writer = writer
        self.input_path = Path(input_path)

    def run(self) -> None:
        df = self._load()
        print(f"[input] rows={len(df):,}")

        result = self.splitter.split(df)
        self._log(result)

        self.writer.write(result.train, "train")
        self.writer.write(result.val, "val")
        self.writer.write(result.test, "test")

        print(f"Wrote: train.parquet, val.parquet, test.parquet")

    def _load(self) -> pd.DataFrame:
        if not self.input_path.exists():
            raise FileNotFoundError(f"Missing: {self.input_path}")
        return pd.read_parquet(self.input_path)

    @staticmethod
    def _log(result) -> None:
        for name, part in [
            ("train", result.train),
            ("val", result.val),
            ("test", result.test),
        ]:
            print(
                f"[{name}] rows={len(part):,} | "
                f"users={part.userId.nunique():,} | "
                f"movies={part.movieId.nunique():,} | "
                f"time={pd.to_datetime(part.timestamp.min(), unit='s')} -> "
                f"{pd.to_datetime(part.timestamp.max(), unit='s')}"
            )


def main() -> None:
    SplitPipeline(
        splitter=TimeBasedSplitter(),
        writer=ParquetWriter(Path("data/processed")),
        input_path=Path("data/processed/ratings.parquet"),
    ).run()


if __name__ == "__main__":
    main()