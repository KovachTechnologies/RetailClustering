from pyspark.ml.feature import RegexTokenizer, Word2Vec

tok_item = (
    RegexTokenizer(inputCol="json", outputCol="tokens", pattern=r"\w+")
    .setToLowercase(True)
    .setMinTokenLength(2)
)

df_tok_item = tok_item.transform(df_item.fillna({"json": ""}))

train_df_item = (
    df_tok_item.select("tokens")
    .sample(SAMPLE_TRAIN_ITEM, seed=0.01)
    .repartition(N_PARTS)
)

w2v_item = (
    Word2Vec()
    .setVectorSize(EMBEDDING_DIM)
    .setMinCount(1)
    .setWindowSize(3)
    .setNumPartitions(N_PARTS)
    .setMaxIter(1)
    .setInputCol("tokens")
    .setOutputCol("embedding")
)

print(f"Fitting Word2Vec, train_df_item size: {train_df_item.count():,}")
w2v_model_item = w2v_item.fit(train_df_item)

try:
    dbutils.fs.rm(ITEM_MODEL_PATH, recurse=True)
except Exception:
    pass

w2v_model_item.write().overwrite().save(ITEM_MODEL_PATH)

ci = l2_normalize(w2v_model_item.transform(df_tok_item))
print(f"Word2Vec rows ci: {ci.count():,}")
