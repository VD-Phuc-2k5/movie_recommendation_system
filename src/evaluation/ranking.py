from __future__ import annotations

import math


class RecallAtK:
    name = "Recall@K"

    def compute(
        self,
        recs: dict[int, list[int]],
        ground_truth: dict[int, set[int]],
        k: int,
    ) -> float:
        scores: list[float] = []
        for uid, items in recs.items():
            gt = ground_truth.get(uid, set())
            if not gt:
                continue
            top_k = set(items[:k])
            scores.append(len(top_k & gt) / len(gt))
        return sum(scores) / len(scores) if scores else 0.0


class NDCGAtK:
    name = "NDCG@K"

    def compute(
        self,
        recs: dict[int, list[int]],
        ground_truth: dict[int, set[int]],
        k: int,
    ) -> float:
        scores: list[float] = []
        for uid, items in recs.items():
            gt = ground_truth.get(uid, set())
            if not gt:
                continue
            dcg = self._dcg(items[:k], gt)
            idcg = self._idcg(min(len(gt), k))
            scores.append(dcg / idcg if idcg > 0 else 0.0)
        return sum(scores) / len(scores) if scores else 0.0

    @staticmethod
    def _dcg(items: list[int], gt: set[int]) -> float:
        return sum(
            1.0 / math.log2(i + 2)
            for i, item in enumerate(items)
            if item in gt
        )

    @staticmethod
    def _idcg(k: int) -> float:
        return sum(1.0 / math.log2(i + 2) for i in range(k))


class MAPAtK:
    name = "MAP@K"

    def compute(
        self,
        recs: dict[int, list[int]],
        ground_truth: dict[int, set[int]],
        k: int,
    ) -> float:
        scores: list[float] = []
        for uid, items in recs.items():
            gt = ground_truth.get(uid, set())
            if not gt:
                continue
            hits = 0
            precision_sum = 0.0
            for i, item in enumerate(items[:k], start=1):
                if item in gt:
                    hits += 1
                    precision_sum += hits / i
            denom = min(len(gt), k)
            scores.append(precision_sum / denom if denom > 0 else 0.0)
        return sum(scores) / len(scores) if scores else 0.0