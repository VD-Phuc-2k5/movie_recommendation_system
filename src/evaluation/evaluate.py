from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluation.catalog import Coverage, Diversity
from src.evaluation.ranking import RecallAtK, NDCGAtK, MAPAtK


class Evaluator:
    def __init__(
        self,
        test_path: Path,
        movies_path: Path,
        ks: tuple[int, ...] = (5, 10, 20),
    ):
        self.test_path = Path(test_path)
        self.movies_path = Path(movies_path)
        self.ks = ks
        self._ground_truth = self._load_ground_truth()
        self._movies = pd.read_parquet(self.movies_path)
        self._item_genres = self._build_item_genres()

    def _load_ground_truth(self) -> dict[int, set[int]]:
        test = pd.read_parquet(self.test_path)
        return (
            test.groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

    def _build_item_genres(self) -> dict[int, set[str]]:
        return {
            row.movieId: set(row.genres)
            for row in self._movies.itertuples(index=False)
        }

    def evaluate(self, recs_path: Path, model_name: str) -> pd.DataFrame:
        recs_df = pd.read_parquet(recs_path)
        recs = (
            recs_df.sort_values(["userId", "rank"])
            .groupby("userId")["movieId"]
            .apply(list)
            .to_dict()
        )

        rows: list[dict] = []
        for k in self.ks:
            rows.append({
                "model": model_name,
                "k": k,
                "metric": "Recall@K",
                "value": RecallAtK().compute(recs, self._ground_truth, k),
            })
            rows.append({
                "model": model_name,
                "k": k,
                "metric": "NDCG@K",
                "value": NDCGAtK().compute(recs, self._ground_truth, k),
            })
            rows.append({
                "model": model_name,
                "k": k,
                "metric": "MAP@K",
                "value": MAPAtK().compute(recs, self._ground_truth, k),
            })

        max_k = max(self.ks)
        recs_maxk = {uid: items[:max_k] for uid, items in recs.items()}
        rows.append({
            "model": model_name,
            "k": max_k,
            "metric": "Coverage",
            "value": Coverage().compute(recs_maxk, self._movies),
        })
        rows.append({
            "model": model_name,
            "k": max_k,
            "metric": "Diversity",
            "value": Diversity(self._item_genres).compute(recs_maxk),
        })

        return pd.DataFrame(rows)


class EvaluatePipeline:
    def __init__(
        self,
        test_path: Path,
        movies_path: Path,
        artifacts: dict[str, Path],
        out_path: Path,
        ks: tuple[int, ...] = (5, 10, 20),
    ):
        self.evaluator = Evaluator(test_path, movies_path, ks)
        self.artifacts = artifacts
        self.out_path = Path(out_path)

    def run(self) -> None:
        all_results = []
        for model_name, path in self.artifacts.items():
            print(f"[eval] {model_name} <- {path}")
            df = self.evaluator.evaluate(path, model_name)
            all_results.append(df)

        result = pd.concat(all_results, ignore_index=True)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(self.out_path, index=False)

        print(f"\nWrote: {self.out_path}\n")
        self._print_pivot(result)

    @staticmethod
    def _print_pivot(df: pd.DataFrame) -> None:
        pivot = df.pivot_table(
            index=["model", "k"],
            columns="metric",
            values="value",
        ).round(4)
        print(pivot.to_string())


def main() -> None:
    EvaluatePipeline(
        test_path=Path("data/split/test.parquet"),
        movies_path=Path("data/processed/movies.parquet"),
        artifacts={
            "random": Path("data/artifacts/recs_random_k10.parquet"),
            "popularity_count": Path("data/artifacts/recs_popularity_k10.parquet"),
            "popularity_bayes": Path("data/artifacts/recs_popularity_bayes_k10.parquet"),
        },
        out_path=Path("data/artifacts/evaluation_10.parquet"), ks=(10,),
    ).run()


if __name__ == "__main__":
    main()