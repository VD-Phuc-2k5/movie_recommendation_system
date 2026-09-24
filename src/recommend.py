from pathlib import Path

import pandas as pd

from src.models.base import Recommender


class RecommendPipeline:
    def __init__(
        self,
        model: Recommender,
        train_path: Path,
        test_path: Path,
        out_path: Path,
        k: int = 10,
    ):
        self.model = model
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        self.out_path = Path(out_path)
        self.k = k

    def run(self) -> None:
        train = pd.read_parquet(self.train_path)
        test = pd.read_parquet(self.test_path)

        print(f"[train] rows={len(train):,} | users={train.userId.nunique():,}")
        print(f"[test]  rows={len(test):,}  | users={test.userId.nunique():,}")

        self.model.fit(train)

        test_users = sorted(test["userId"].unique().tolist())
        print(f"[recommend] generating Top-{self.k} for {len(test_users):,} users")

        recs = self.model.recommend(test_users, k=self.k, exclude_seen=True)

        out_df = self._to_dataframe(recs)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(self.out_path, index=False)

        print(f"Wrote: {self.out_path}")
        print(f"[recs] rows={len(out_df):,}")

    def _to_dataframe(self, recs: dict[int, list[int]]) -> pd.DataFrame:
        rows = [
            {"userId": uid, "rank": rank, "movieId": mid}
            for uid, items in recs.items()
            for rank, mid in enumerate(items, start=1)
        ]
        return pd.DataFrame(rows)


def main() -> None:
    from src.models.random_baseline import RandomRecommender

    RecommendPipeline(
        model=RandomRecommender(seed=42),
        train_path=Path("data/split/train.parquet"),
        test_path=Path("data/split/test.parquet"),
        out_path=Path("data/artifacts/recs_random_k10.parquet"),
        k=10,
    ).run()


if __name__ == "__main__":
    main()