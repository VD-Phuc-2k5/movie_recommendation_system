from pathlib import Path

from src.data.loaders.movielens_100k import MovieLens100KLoader
from src.data.ports import DataLoader


class LoaderFactory:
    _registry: dict[str, type] = {
        "ml-100k": MovieLens100KLoader,
    }

    @classmethod
    def create(cls, name: str, raw_dir: Path) -> DataLoader:
        if name not in cls._registry:
            raise ValueError(
                f"Unknown dataset '{name}'. Available: {list(cls._registry)}"
            )
        return cls._registry[name](raw_dir)

    @classmethod
    def register(cls, name: str, loader_cls: type) -> None:
        cls._registry[name] = loader_cls
