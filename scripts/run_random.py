from pathlib import Path

from src.models.random_baseline import RandomRecommender
from src.recommend import RecommendPipeline

RecommendPipeline(
    model=RandomRecommender(seed=42),
    train_path=Path("data/split/train.parquet"),
    test_path=Path("data/split/test.parquet"),
    out_path=Path("data/artifacts/recs_random_k10.parquet"),
    k=10,
).run()