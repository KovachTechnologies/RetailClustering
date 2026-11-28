from pyspark.sql import Row
from pyspark.sql.types import StructType, StructField, StringType, ArrayType, FloatType

@torch.no_grad()
def embed_texts(texts):
    if not texts:
        return []
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=512,
        padding=True,
        return_tensors="pt",
    )
    output = model(**encoded)
    embeddings = mean_pooling(output, encoded["attention_mask"])
    embeddings = Fnn.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy().astype("float32").tolist()


def embed_dataframe(df, text_col, embedding_col="embedding"):
    unique_texts = (
        df.select(F.col(text_col).alias("text"))
          .filter(F.col("text").isNotNull() & (F.length(F.trim(F.col("text"))) > 0))
          .distinct()
    )

    schema = StructType([
        StructField("text", StringType(), False),
        StructField(embedding_col, ArrayType(FloatType()), False),
    ])

    lookup_df = None
    batch = []

    def flush(batch):
        nonlocal lookup_df
        if not batch:
            return
        embs = embed_texts(batch)
        rows = [
            Row(text=t, **{embedding_col: e})
            for t, e in zip(batch, embs)
        ]
        chunk = spark.createDataFrame(rows, schema=schema)
        lookup_df = chunk if lookup_df is None else lookup_df.unionByName(chunk)

    for row in unique_texts.toLocalIterator():
        batch.append(row["text"])
        if len(batch) >= BATCH_SIZE:
            flush(batch)
            batch = []

    flush(batch)

    if lookup_df is None:
        # no texts to embed
        return df.withColumn(embedding_col, F.lit(None).cast(ArrayType(FloatType())))

    return (
        df.join(lookup_df, df[text_col] == lookup_df["text"], "left")
          .drop("text")
    )
