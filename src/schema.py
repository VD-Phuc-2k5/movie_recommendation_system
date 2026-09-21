# ---------- Interactions ----------
RATINGS_SCHEMA = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int64",
}

RATINGS_COLUMNS = list(RATINGS_SCHEMA.keys())

# ---------- Movies metadata ----------
MOVIES_SCHEMA = {
    "movieId": "int32",
    "title": "string",
    "genres": "object",
}

MOVIES_COLUMNS = list(MOVIES_SCHEMA.keys())

# ---------- Item payload cho Vector DB ----------
ITEM_PAYLOAD_SCHEMA = {
    "movieId": "int32",
    "title": "string",
    "genres": "object",
    "embedding": "object",
}
