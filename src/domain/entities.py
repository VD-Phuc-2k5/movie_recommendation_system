from dataclasses import dataclass


@dataclass(frozen=True)
class RatingRecord:
    userId: int
    movieId: int
    rating: float
    timestamp: int


@dataclass(frozen=True)
class MovieRecord:
    movieId: int
    title: str
    genres: tuple[str, ...]
