"""
embeddings_snowflake_full_pipeline.py

Complete Databricks-ready pipeline:
1. Generate Snowflake Arctic embeddings for credit-card and item data (driver-side, unique texts).
2. Build basket embeddings (normalized vector sum).
3. Unify CC + basket features.
4. Create positive (same PAR) and negative (different PAR) pairs.
5. Train and evaluate a Random Forest classifier on cosine distances, Jaccard-style pct_match, and Levenshtein.

Compatible with Databricks shared clusters / Spark Connect.
Model is loaded once on the driver; no UDF serialization of the transformer.
"""

import os
import torch
import torch.nn.functional as Fnn
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StringType, ArrayType, FloatType, StructType, StructField
)
from pyspark.sql.window import Window
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.functions import vector_to_array
from pyspark.storagelevel import StorageLevel
from transformers import AutoTokenizer, AutoModel

# ---------------------------------------------------------------------------
# 1. Parameters
# ---------------------------------------------------------------------------
spark.conf.set("spark.databricks.execution.timeout", "3600000")

LOOKBACK_MONTHS = 1

IDR_RUN_DATE = spark.sql(
    f"""
    select add_months(current_date(), -{LOOKBACK_MONTHS}) dt
    """
).first()["dt"]

RF_MODEL_PATH = "dbfs:/models/customer_idr/random_forest"

CC_TABLE = "prod.customer.credit_card"
TXN_TABLE = "prod.customer.transaction_record_bridge"
STR_TABLE = "prod.str_ops_db.space_str"
ITEM_TABLE = "prod.serve.dim_product_all"
CUST_SALE_TABLE = "prod.customer_identity.fact_customer_record_sale_transaction_item_detail"

table_splink = spark.table("prod.customer_splink.linker_base")
table_record = spark.table("prod.customer.record")
table_txn_bridge = spark.table("prod.customer.transaction_record_bridge")
table_txn_item_detail = spark.table(
    "prod.customer_identity.fact_customer_record_sale_transaction_item_detail"
)
table_product = spark.table("prod.serve.dim_product_all")

CC_KEY = "record_id"
TXN_KEY = "transactional_index"
SAL_KEY = "sals_trx_id"
STR_KEY = "id_str"
ITEM_KEY = "ID_CONSM_UNT_CD"

CC_PII_FIELDS = ["zip_code", "expiration_date", "card_type"]
TXN_PII_FIELDS = ["onl_trx_sw"]
STR_PII_FIELDS = [
    "STR_NM", "STR_ADR_1", "STR_ADR_CITY", "STR_ADR_ST", "STR_ADR_POST_CD",
]
ITEM_FIELDS = [
    "DSC_ITEM", "ID_SUB_COMM", "DSC_COMM", "DSC_CLASS", "DSC_DEPT",
    "DSC_CAT", "DSC_BRAND", "DSC_VENDOR", "DSC_MFG_CO", "NM_PARNT_CO",
    "DSC_SEASONALITY", "ONLIN_PROD_DES", "ONLIN_CAT_HIER_DES",
]
ALL_PII_FIELDS = CC_PII_FIELDS + TXN_PII_FIELDS + STR_PII_FIELDS

EMBEDDING_DIM = 768
SAMPLE_SEED = 42
ENOUGH_PURCHASES = 20
TOP_ITEMS_LIMIT = 200

MODEL_NAME = "Snowflake/snowflake-arctic-embed-l-v2.0"
BATCH_SIZE = 2048

NEGATIVE_LIMIT = 1_000_000

# ---------------------------------------------------------------------------
# 2. Utility functions
# ---------------------------------------------------------------------------
def _nz(v):
    return "" if v is None else str(v).strip()

def create_json(zip_code, expiration_date, card_type, onl_trx_sw,
                STR_NM, STR_ADR_1, STR_ADR_CITY, STR_ADR_ST, STR_ADR_POST_CD):
    parts = [
        "zip_code " + _nz(zip_code),
        "expiration_date " + _nz(expiration_date),
        "card_type " + _nz(card_type),
        "onl_trx_sw " + _nz(onl_trx_sw),
        "STR_NM " + _nz(STR_NM),
        "STR_ADR_1 " + _nz(STR_ADR_1),
        "STR_ADR_CITY " + _nz(STR_ADR_CITY),
        "STR_ADR_ST " + _nz(STR_ADR_ST),
        "STR_ADR_POST_CD " + _nz(STR_ADR_POST_CD),
    ]
    return " ".join(p for p in parts if p)

combine_names_udf = F.udf(create_json, StringType())

def create_json_item(
    DSC_ITEM, ID_SUB_COMM, DSC_COMM, DSC_CLASS, DSC_DEPT, DSC_CAT,
    DSC_BRAND, DSC_VENDOR, DSC_MFG_CO, NM_PARNT_CO, DSC_SEASONALITY,
    ONLIN_PROD_DES, ONLIN_CAT_HIER_DES,
):
    parts = [
        "DSC_ITEM " + _nz(DSC_ITEM),
        "ID_SUB_COMM " + _nz(ID_SUB_COMM),
        "DSC_COMM " + _nz(DSC_COMM),
        "DSC_CLASS " + _nz(DSC_CLASS),
        "DSC_DEPT " + _nz(DSC_DEPT),
        "DSC_CAT " + _nz(DSC_CAT),
        "DSC_BRAND " + _nz(DSC_BRAND),
        "DSC_VENDOR " + _nz(DSC_VENDOR),
        "DSC_MFG_CO " + _nz(DSC_MFG_CO),
        "NM_PARNT_CO " + _nz(NM_PARNT_CO),
        "DSC_SEASONALITY " + _nz(DSC_SEASONALITY),
        "ONLIN_PROD_DES " + _nz(ONLIN_PROD_DES),
        "ONLIN_CAT_HIER_DES " + _nz(ONLIN_CAT_HIER_DES),
    ]
    return " ".join(p for p in parts if p)

combine_names_udf_item = F.udf(create_json_item, StringType())

# ---------------------------------------------------------------------------
# 3. Model loading (once on the driver)
# ---------------------------------------------------------------------------
print("Loading Snowflake Arctic model on driver...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
model.eval()

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    )
    return torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(
        input_mask_expanded.sum(dim=1), min=1e-9
    )

@torch.no_grad()
def embed_texts(texts):
    if not texts:
        return []
    encoded = tokenizer(
        texts, truncation=True, max_length=512, padding=True, return_tensors="pt"
    )
    output = model(**encoded)
    embeddings = mean_pooling(output, encoded["attention_mask"])
    embeddings = Fnn.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy().astype("float32").tolist()

def embed_dataframe(df, text_col, id_cols, embedding_col="embedding"):
    unique_texts = (
        df.select(F.col(text_col).alias("text"))
          .filter(F.col("text").isNotNull() & (F.trim(F.col("text")) != ""))
          .distinct()
    )
    text_to_emb = {}
    batch = []
    for row in unique_texts.toLocalIterator():
        batch.append(row["text"])
        if len(batch) >= BATCH_SIZE:
            embs = embed_texts(batch)
            for t, e in zip(batch, embs):
                text_to_emb[t] = e
            batch = []
    if batch:
        embs = embed_texts(batch)
        for t, e in zip(batch, embs):
            text_to_emb[t] = e

    lookup_rows = [{"text": t, embedding_col: e} for t, e in text_to_emb.items()]
    if not lookup_rows:
        schema = df.schema.add(StructField(embedding_col, ArrayType(FloatType()), True))
        return spark.createDataFrame([], schema)

    lookup_df = spark.createDataFrame(lookup_rows)
    return (
        df.join(F.broadcast(lookup_df), df[text_col] == lookup_df["text"], "left")
          .drop("text")
    )

# ---------------------------------------------------------------------------
# 4. Credit-card candidate selection and feature assembly
# ---------------------------------------------------------------------------
par_candidates = (
    table_splink.filter(
        (F.col("idr_run_date") >= F.lit(IDR_RUN_DATE))
        & F.col("par").isNotNull()
        & (F.col("source_id") == F.lit(3))
        & F.col("full_name").isNull()
        & F.col("trx_id_set").isNotNull()
    )
    .groupBy("par")
    .agg(F.countDistinct("external_id").alias("cnt"))
    .filter(F.col("cnt") > 1)
    .limit(5_000_000)
    .select("par")
)
print(f"par_candidates ........................ : {par_candidates.count():,}")

external_ids = (
    table_splink
    .join(par_candidates, on="par", how="inner")
    .select("external_id", "par")
    .orderBy("par")
)
print(f"External IDs .......................... : {external_ids.count():,}")

df_records = (
    table_record
    .join(external_ids, on="external_id", how="inner")
    .select("external_id", "record_id", "par")
    .where("record_id is not null")
    .dropDuplicates()
)
print(f"df_records ............................ : {df_records.count():,}")

df_cc = (
    spark.table(CC_TABLE)
    .filter(f"{CC_KEY} is not null")
    .filter(f"{TXN_KEY} is not null")
    .join(df_records, "record_id", "inner")
    .select("external_id", "par", CC_KEY, TXN_KEY, *CC_PII_FIELDS)
    .dropDuplicates()
)
print(f"CC dataframe count .................... : {df_cc.count():,}")

df_txn_temp = (
    spark.table(TXN_TABLE)
    .filter(f"{CC_KEY} is not null")
    .filter(f"{SAL_KEY} is not null")
    .filter(f"{STR_KEY} is not null")
    .filter(f"last_updated_ts >= '{IDR_RUN_DATE}'")
    .select(CC_KEY, STR_KEY, SAL_KEY, *TXN_PII_FIELDS)
    .dropDuplicates()
)

record_ids_with_enough_txns = (
    df_txn_temp
    .groupBy("record_id")
    .agg(F.countDistinct("sals_trx_id").alias("txn_count"))
    .filter(F.col("txn_count") >= ENOUGH_PURCHASES)
    .select("record_id")
)

df_txn = (
    df_txn_temp
    .filter(f"created_ts >= '{IDR_RUN_DATE}'")
    .join(record_ids_with_enough_txns, on="record_id", how="inner")
    .dropDuplicates()
)
print(f"df_txn ............................... : {df_txn.count():,}")

df_str = (
    spark.table(STR_TABLE)
    .filter("STR_KEY is not null")
    .select("STR_KEY", *STR_PII_FIELDS)
    .dropDuplicates()
)

df = (
    df_txn
    .join(df_cc, df_txn["record_id"] == df_cc["record_id"], "inner")
    .join(df_str, df_txn["id_str"] == df_str["STR_KEY"], "inner")
    .select(
        "external_id",
        F.col("prod.customer.credit_card.record_id").alias("record_id"),
        "par",
        "id_str",
        *ALL_PII_FIELDS,
    )
    .dropDuplicates()
    .withColumn(
        "json",
        combine_names_udf(
            F.col("zip_code"), F.col("expiration_date"), F.col("card_type"),
            F.col("onl_trx_sw"), F.col("STR_NM"), F.col("STR_ADR_1"),
            F.col("STR_ADR_ST"), F.col("STR_ADR_CITY"), F.col("STR_ADR_POST_CD"),
        ),
    )
)
df.cache()
print(f"Joined CC dataframe count ............. : {df.count():,}")

# ---------------------------------------------------------------------------
# 5. Credit-card embeddings (driver-side)
# ---------------------------------------------------------------------------
cc = embed_dataframe(
    df.fillna({"json": ""}),
    text_col="json",
    id_cols=["external_id", "record_id", "par", "id_str", "card_type"],
    embedding_col="embedding_cc",
)
cc = cc.withColumn("json", F.col("json"))  # keep json for later Levenshtein
cc.createOrReplaceTempView("cc")
print(f"CC rows ............................... : {cc.count():,}")

# ---------------------------------------------------------------------------
# 6. Item feature assembly + embeddings
# ---------------------------------------------------------------------------
dfc = spark.table(CUST_SALE_TABLE)
df_all_items = spark.table(ITEM_TABLE).dropDuplicates()

top_items = (
    dfc.groupBy("consumer_unit_code_id")
       .agg(F.count("*").alias("n_purchases"))
       .join(df_all_items, df_all_items.ID_CONSM_UNT_CD == F.col("consumer_unit_code_id"), "inner")
       .select("consumer_unit_code_id", "DSC_ITEM", "n_purchases")
       .dropDuplicates()
       .orderBy("n_purchases", ascending=False)
       .limit(TOP_ITEMS_LIMIT)
)

df_txn_joined = df_txn.join(df_cc, "record_id", "inner")

df_txn_item_detail_temp = (
    df_txn_joined
    .join(
        table_txn_item_detail,
        df_txn.sals_trx_id == table_txn_item_detail.sale_transaction_id,
        how="inner",
    )
    .select("external_id", "par", "record_id", "sals_trx_id", "consumer_unit_code_id", "card_type")
)

df_txn_item_detail = (
    df_txn_item_detail_temp
    .join(top_items, on="consumer_unit_code_id", how="left_anti")
)

df_par_with_items = (
    df_txn_item_detail
    .join(table_product, df_txn_item_detail.consumer_unit_code_id == table_product.ID_CONSM_UNT_CD, how="inner")
)

df_item = (
    df_par_with_items
    .select("external_id", "par", "record_id", "sals_trx_id", "DSC_ITEM", *ITEM_FIELDS)
    .dropDuplicates()
    .withColumn(
        "json",
        combine_names_udf_item(
            F.col("DSC_ITEM"), F.col("ID_SUB_COMM"), F.col("DSC_COMM"),
            F.col("DSC_CLASS"), F.col("DSC_DEPT"), F.col("DSC_CAT"),
            F.col("DSC_BRAND"), F.col("DSC_VENDOR"), F.col("DSC_MFG_CO"),
            F.col("NM_PARNT_CO"), F.col("DSC_SEASONALITY"),
            F.col("ONLIN_PROD_DES"), F.col("ONLIN_CAT_HIER_DES"),
        ),
    )
    .select("external_id", "par", "record_id", "sals_trx_id", "DSC_ITEM", "json")
)
print(f"Items dataframe count ................. : {df_item.count():,}")

ci = embed_dataframe(
    df_item.fillna({"json": ""}),
    text_col="json",
    id_cols=["external_id", "par", "record_id", "sals_trx_id", "DSC_ITEM"],
    embedding_col="embedding_item",
)
ci.createOrReplaceTempView("ci")
print(f"CI rows ............................... : {ci.count():,}")

# ---------------------------------------------------------------------------
# 7. Basket embeddings (normalized vector sum per external_id)
# ---------------------------------------------------------------------------
basket = (
    ci.filter(F.col("embedding_item").isNotNull())
    .groupBy("external_id", "par")
    .agg(
        F.collect_list("embedding_item").alias("embs"),
        F.collect_set("DSC_ITEM").alias("items"),
        F.count("*").alias("n_purchases"),
    )
    .withColumn(
        "embedding_basket_raw",
        F.expr("""
            transform(
                sequence(0, size(embs[0]) - 1),
                i -> aggregate(embs, cast(0 as double), (acc, e) -> acc + e[i])
            )
        """),
    )
)
basket = (
    basket.withColumn(
        "norm",
        F.sqrt(F.aggregate(F.col("embedding_basket_raw"), F.lit(0.0), lambda acc, x: acc + x * x)),
    )
    .withColumn(
        "embedding_item",  # keep name expected by later code
        F.transform(F.col("embedding_basket_raw"), lambda x: x / F.col("norm")),
    )
    .filter(F.col("norm") > 0)
    .drop("embs", "embedding_basket_raw", "norm")
)
basket.createOrReplaceTempView("basket")
print(f"Basket rows ........................... : {basket.count():,}")

# ---------------------------------------------------------------------------
# 8. Unify CC and Basket Embeddings
# ---------------------------------------------------------------------------
df_unified = (
    basket
    .join(cc.select("external_id", "embedding_cc", "json", "id_str", "card_type"), "external_id", "inner")
    .withColumnRenamed("json", "cc_json")
)
df_unified.cache()
print(f"df_unified ............................ : {df_unified.count():,}")

pars_with_multiple_external_ids = (
    df_unified.groupBy("par")
    .agg(F.countDistinct("external_id").alias("external_id_count"))
    .filter(F.col("external_id_count") > 1)
    .select("par")
)
matching_par_different_external_id_rows = (
    df_unified.join(pars_with_multiple_external_ids, on="par", how="inner")
)
print(f"Rows with PAR shared across different external_ids: {matching_par_different_external_id_rows.count():,}")

# ---------------------------------------------------------------------------
# 9. ML – Positive / Negative pair generation
# ---------------------------------------------------------------------------
df_items = (
    df_item
    .groupBy("external_id")
    .agg(F.collect_set("DSC_ITEM").alias("items"))
)

# Ensure items column exists on unified (already present from basket)
df_aggregated = df_unified

df_aggregated_1 = (
    df_aggregated
    .join(df_items, "external_id", "inner")
    .withColumnRenamed("external_id", "external_id_1")
    .withColumnRenamed("par", "par_1")
    .withColumn("embedding_item_1", F.col("embedding_item").cast("array<float>"))
    .withColumn("embedding_cc_1", F.col("embedding_cc").cast("array<float>"))
    .withColumnRenamed("cc_json", "cc_json_1")
    .withColumnRenamed("n_purchases", "n_purchases_1")
    .withColumnRenamed("items", "items_1")
    .withColumnRenamed("id_str", "id_str_1")
    .withColumnRenamed("card_type", "card_type_1")
    .select(
        "external_id_1", "par_1", "embedding_item_1", "embedding_cc_1",
        "cc_json_1", "items_1", "n_purchases_1", "id_str_1", "card_type_1",
    )
    .dropDuplicates()
)

df_aggregated_2 = (
    df_aggregated
    .join(df_items, "external_id", "inner")
    .withColumnRenamed("external_id", "external_id_2")
    .withColumnRenamed("par", "par_2")
    .withColumn("embedding_item_2", F.col("embedding_item").cast("array<float>"))
    .withColumn("embedding_cc_2", F.col("embedding_cc").cast("array<float>"))
    .withColumnRenamed("cc_json", "cc_json_2")
    .withColumnRenamed("n_purchases", "n_purchases_2")
    .withColumnRenamed("items", "items_2")
    .withColumnRenamed("id_str", "id_str_2")
    .withColumnRenamed("card_type", "card_type_2")
    .select(
        "external_id_2", "par_2", "embedding_item_2", "embedding_cc_2",
        "cc_json_2", "items_2", "n_purchases_2", "id_str_2", "card_type_2",
    )
    .dropDuplicates()
)

# Positive examples: same PAR, different external_id
df_test_inner = (
    df_aggregated_1
    .join(df_aggregated_2, df_aggregated_1.par_1 == df_aggregated_2.par_2, "inner")
    .filter(df_aggregated_1.external_id_1 != df_aggregated_2.external_id_2)
    .filter(df_aggregated_1.id_str_1 == df_aggregated_2.id_str_2)
    .filter(df_aggregated_1.card_type_1 == df_aggregated_2.card_type_2)
    .withColumn(
        "item_cosine_similarity",
        F.expr("vector_cosine_similarity(embedding_item_1, embedding_item_2)"),
    )
    .withColumn("item_cosine_distance", F.lit(1.0) - F.col("item_cosine_similarity"))
    .withColumn(
        "cc_cosine_similarity",
        F.expr("vector_cosine_similarity(embedding_cc_1, embedding_cc_2)"),
    )
    .withColumn("cc_cosine_distance", F.lit(1.0) - F.col("cc_cosine_similarity"))
    .withColumn("intersection_size", F.size(F.array_intersect("items_1", "items_2")))
    .withColumn("union_size", F.size(F.array_union("items_1", "items_2")))
    .withColumn(
        "pct_match",
        F.when(F.col("union_size") > 0, F.col("intersection_size") / F.col("union_size")).otherwise(0.0),
    )
    .withColumn(
        "cc_levenshtein_distance",
        F.levenshtein(
            F.coalesce(F.col("cc_json_1"), F.lit("")),
            F.coalesce(F.col("cc_json_2"), F.lit("")),
        ),
    )
    .withColumn(
        "cc_levenshtein_distance_normalized",
        F.when(
            F.greatest(F.length(F.col("cc_json_1")), F.length(F.col("cc_json_2"))) > 0,
            F.col("cc_levenshtein_distance")
            / F.greatest(F.length(F.col("cc_json_1")), F.length(F.col("cc_json_2"))),
        ).otherwise(F.lit(0.0)),
    )
    .limit(1_000_000)
)
print(f"df_test_inner dataframe ............... : {df_test_inner.count():,}")

# Negative examples: different PAR
df_test_outer = (
    df_aggregated_1
    .crossJoin(df_aggregated_2)
    .filter(df_aggregated_1.par_1 != df_aggregated_2.par_2)
    .filter(df_aggregated_1.external_id_1 != df_aggregated_2.external_id_2)
    .filter(df_aggregated_1.id_str_1 == df_aggregated_2.id_str_2)
    .withColumn(
        "item_cosine_similarity",
        F.expr("vector_cosine_similarity(embedding_item_1, embedding_item_2)"),
    )
    .withColumn("item_cosine_distance", F.lit(1.0) - F.col("item_cosine_similarity"))
    .withColumn(
        "cc_cosine_similarity",
        F.expr("vector_cosine_similarity(embedding_cc_1, embedding_cc_2)"),
    )
    .withColumn("cc_cosine_distance", F.lit(1.0) - F.col("cc_cosine_similarity"))
    .withColumn("intersection_size", F.size(F.array_intersect("items_1", "items_2")))
    .withColumn("union_size", F.size(F.array_union("items_1", "items_2")))
    .withColumn(
        "pct_match",
        F.when(F.col("union_size") > 0, F.col("intersection_size") / F.col("union_size")).otherwise(0.0),
    )
    .withColumn(
        "cc_levenshtein_distance",
        F.levenshtein(
            F.coalesce(F.col("cc_json_1"), F.lit("")),
            F.coalesce(F.col("cc_json_2"), F.lit("")),
        ),
    )
    .withColumn(
        "cc_levenshtein_distance_normalized",
        F.when(
            F.greatest(F.length(F.col("cc_json_1")), F.length(F.col("cc_json_2"))) > 0,
            F.col("cc_levenshtein_distance")
            / F.greatest(F.length(F.col("cc_json_1")), F.length(F.col("cc_json_2"))),
        ).otherwise(F.lit(0.0)),
    )
    .limit(NEGATIVE_LIMIT)
)
print(f"df_test_outer dataframe ............... : {df_test_outer.count():,}")

df_positive = (
    df_test_inner
    .withColumn("match", F.lit(1))
    .select(
        "external_id_1", "external_id_2", "par_1", "par_2",
        "items_1", "items_2",
        "item_cosine_distance", "pct_match",
        "cc_cosine_distance", "cc_levenshtein_distance_normalized",
        "match",
    )
)

df_negative = (
    df_test_outer
    .withColumn("match", F.lit(0))
    .select(
        "external_id_1", "external_id_2", "par_1", "par_2",
        "items_1", "items_2",
        "item_cosine_distance", "pct_match",
        "cc_cosine_distance", "cc_levenshtein_distance_normalized",
        "match",
    )
)
print(f"df_negative ........................... : {df_negative.count():,}")
print(f"df_positive ........................... : {df_positive.count():,}")

df_ml = (
    df_positive
    .unionByName(df_negative)
    .dropna()
)
df_ml.persist(StorageLevel.MEMORY_AND_DISK)
print(f"Total rows ............................ : {df_ml.count():,}")

# ---------------------------------------------------------------------------
# 10. Feature vector + Train / Test split
# ---------------------------------------------------------------------------
feature_columns = [
    "item_cosine_distance",
    "pct_match",
    "cc_cosine_distance",
    "cc_levenshtein_distance_normalized",
]

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features",
    handleInvalid="skip",
)

df_features = (
    assembler.transform(df_ml)
    .withColumnRenamed("match", "label")
    .select(
        "external_id_1", "external_id_2", "par_1", "par_2",
        "items_1", "items_2",
        *feature_columns,
        "features",
        "label",
    )
)

train_df, test_df = df_features.randomSplit([0.8, 0.2], seed=SAMPLE_SEED)
print(f"Train rows ............................ : {train_df.count():,}")
print(f"Test rows ............................. : {test_df.count():,}")

# ---------------------------------------------------------------------------
# 11. Train Random Forest
# ---------------------------------------------------------------------------
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    maxDepth=8,
    seed=SAMPLE_SEED,
)

model = rf.fit(train_df)

try:
    dbutils.fs.rm(RF_MODEL_PATH, recurse=True)
except Exception:
    pass
model.write().overwrite().save(RF_MODEL_PATH)
print(f"Model saved to {RF_MODEL_PATH}")

# ---------------------------------------------------------------------------
# 12. Predict + Metrics
# ---------------------------------------------------------------------------
predictions = model.transform(test_df)

accuracy = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="accuracy"
).evaluate(predictions)

precision = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="weightedPrecision"
).evaluate(predictions)

recall = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="weightedRecall"
).evaluate(predictions)

f1 = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="f1"
).evaluate(predictions)

roc_auc = BinaryClassificationEvaluator(
    labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
).evaluate(predictions)

pr_auc = BinaryClassificationEvaluator(
    labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
).evaluate(predictions)

print("\n===== MODEL PERFORMANCE =====")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")
print(f"PR AUC    : {pr_auc:.4f}")

print("\n===== CONFUSION MATRIX =====")
(
    predictions
    .groupBy("label", "prediction")
    .count()
    .orderBy("label", "prediction")
    .show()
)

print("\n===== FEATURE IMPORTANCE =====")
for feature, importance in zip(feature_columns, model.featureImportances):
    print(f"{feature}: {importance:.4f}")

print("\n===== SAMPLE PREDICTIONS =====")
predictions.select(
    "external_id_1", "external_id_2", "par_1", "par_2",
    "item_cosine_distance", "pct_match",
    "cc_cosine_distance", "cc_levenshtein_distance_normalized",
    "label", "prediction", "probability",
).show(20, truncate=False)

print("\n===== FALSE POSITIVES =====")
predictions.filter(
    (F.col("label") == 0) & (F.col("prediction") == 1)
).select(
    "external_id_1", "external_id_2", "par_1", "par_2",
    "item_cosine_distance", "pct_match",
    "cc_cosine_distance", "cc_levenshtein_distance_normalized",
    "probability",
).show(100, truncate=False)

print("\n===== FALSE NEGATIVES =====")
predictions.filter(
    (F.col("label") == 1) & (F.col("prediction") == 0)
).select(
    "external_id_1", "external_id_2", "par_1", "par_2",
    "item_cosine_distance", "pct_match",
    "cc_cosine_distance", "cc_levenshtein_distance_normalized",
    "probability",
).show(100, truncate=False)

print("\nPipeline complete.")
