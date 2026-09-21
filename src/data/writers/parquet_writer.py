from pathlib import Path

import pandas as pd


class ParquetWriter:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def write(self, df: pd.DataFrame, name: str) -> Path:
        path = self.out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        return path
