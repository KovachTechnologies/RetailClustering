from pyspark.ml.feature import RegexTokenizer, Word2VecModel

tok = (
    RegexTokenizer(inputCol="json", outputCol="tokens", pattern=r"\w+")
    .setToLowercase(True)
    .setMinTokenLength(2)
)

df_tok = tok.transform(df.fillna({"json": ""}))

# Load the fitted model (not the estimator)
w2v_model = Word2VecModel.load(CC_MODEL_PATH)

cc = (
    l2_normalize(w2v_model.transform(df_tok))
    .withColumnRenamed("embedding", "embedding_cc")
)
cc.createOrReplaceTempView("cc")
print(f"Word2Vec rows cc: {cc.count():,}")
