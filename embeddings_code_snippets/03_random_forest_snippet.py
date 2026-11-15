from pyspark.ml.classification import RandomForestClassifier

rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    maxDepth=8,
    seed=42
)

model = rf.fit(train_df)               # fitted RandomForestClassificationModel

try:
    dbutils.fs.rm(RF_MODEL_PATH, recurse=True)
except Exception:
    pass

model.write().overwrite().save(RF_MODEL_PATH)
