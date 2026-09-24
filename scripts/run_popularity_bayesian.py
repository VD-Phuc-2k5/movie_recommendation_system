from pathlib import Path

from src.models.popularity import PopularityRecommender, PopularityConfig
from src.recommend import RecommendPipeline

RecommendPipeline(
    model=PopularityRecommender(
        PopularityConfig(mode="bayesian", min_ratings=10)
    ),
    train_path=Path("data/split/train.parquet"),
    test_path=Path("data/split/test.parquet"),
    out_path=Path("data/artifacts/recs_popularity_bayes_k10.parquet"),
    k=10,
).run()