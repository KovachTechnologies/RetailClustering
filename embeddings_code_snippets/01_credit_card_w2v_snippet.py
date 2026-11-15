from pyspark.ml.feature import RegexTokenizer, Word2Vec

tok = (
    RegexTokenizer(inputCol="json", outputCol="tokens", pattern=r"\w+")
    .setToLowercase(True)
    .setMinTokenLength(2)
)

df_tok = tok.transform(df.fillna({"json": ""}))

train_df = (
    df_tok.select("tokens")
    .sample(SAMPLE_TRAIN, seed=SAMPLE_SEED)
    .repartition(N_PARTS)
)

w2v = (
    Word2Vec()
    .setVectorSize(EMBEDDING_DIM)
    .setMinCount(1)
    .setWindowSize(3)
    .setNumPartitions(N_PARTS)
    .setMaxIter(1)
    .setInputCol("tokens")
    .setOutputCol("embedding")
)

print(f"Fitting Word2Vec, train_df size: {train_df.count():,}")
w2v_model = w2v.fit(train_df)          # fitted Word2VecModel

try:
    dbutils.fs.rm(CC_MODEL_PATH, recurse=True)
except Exception:
    pass

w2v_model.write().overwrite().save(CC_MODEL_PATH)   # save the fitted model

cc = (
    l2_normalize(w2v_model.transform(df_tok))
    .withColumnRenamed("embedding", "embedding_cc")
)
cc.createOrReplaceTempView("cc")
print(f"Word2Vec rows cc: {cc.count():,}")
