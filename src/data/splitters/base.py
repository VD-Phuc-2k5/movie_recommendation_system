from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class BaseSplitter(ABC):
    def split(self, df: pd.DataFrame) -> SplitResult:
        result = self._do_split(df)
        self._validate(result)
        return result

    @abstractmethod
    def _do_split(self, df: pd.DataFrame) -> SplitResult: ...

    def _validate(self, result: SplitResult) -> None:
        for name, part in [
            ("train", result.train),
            ("val", result.val),
            ("test", result.test),
        ]:
            if part.empty:
                raise ValueError(f"{name} split is empty")

        if not (result.train.timestamp.max() <= result.val.timestamp.min()):
            raise ValueError("Leakage: train.timestamp.max() > val.timestamp.min()")
        if not (result.val.timestamp.max() <= result.test.timestamp.min()):
            raise ValueError("Leakage: val.timestamp.max() > test.timestamp.min()")