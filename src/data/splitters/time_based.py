from dataclasses import dataclass

import pandas as pd

from src.data.splitters.base import BaseSplitter, SplitResult


@dataclass(frozen=True)
class TimeSplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    time_col: str = "timestamp"

    def __post_init__(self):
        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio must be in (0, 1)")
        if not 0 < self.val_ratio < 1:
            raise ValueError("val_ratio must be in (0, 1)")
        if self.train_ratio + self.val_ratio >= 1:
            raise ValueError("train_ratio + val_ratio must be < 1")


class TimeBasedSplitter(BaseSplitter):
    def __init__(self, config: TimeSplitConfig | None = None):
        self.config = config or TimeSplitConfig()

    def _do_split(self, df: pd.DataFrame) -> SplitResult:
        df = df.sort_values(self.config.time_col).reset_index(drop=True)

        n = len(df)
        n_train = int(n * self.config.train_ratio)
        n_val = int(n * self.config.val_ratio)

        train = df.iloc[:n_train].reset_index(drop=True)
        val = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
        test = df.iloc[n_train + n_val:].reset_index(drop=True)

        return SplitResult(train=train, val=val, test=test)