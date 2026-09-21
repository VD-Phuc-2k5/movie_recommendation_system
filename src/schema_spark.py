from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    FloatType,
    LongType,
    StringType,
    ArrayType,
)

# ---------- Interactions ----------
RATINGS_SCHEMA_SPARK = StructType(
    [
        StructField("userId", IntegerType(), False),
        StructField("movieId", IntegerType(), False),
        StructField("rating", FloatType(), False),
        StructField("timestamp", LongType(), False),
    ]
)

# ---------- Movies metadata ----------
MOVIES_SCHEMA_SPARK = StructType(
    [
        StructField("movieId", IntegerType(), False),
        StructField("title", StringType(), False),
        StructField("genres", ArrayType(StringType()), False),
    ]
)

# ---------- ALS output: item factors ----------
ITEM_FACTORS_SCHEMA_SPARK = StructType(
    [
        StructField("movieId", IntegerType(), False),
        StructField("embedding", ArrayType(FloatType()), False),
    ]
)

# ---------- ALS output: user factors ----------
USER_FACTORS_SCHEMA_SPARK = StructType(
    [
        StructField("userId", IntegerType(), False),
        StructField("embedding", ArrayType(FloatType()), False),
    ]
)
