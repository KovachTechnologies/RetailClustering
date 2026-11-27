"""
embeddings_snowflake_training_pipeline.py

Databricks-ready pipeline for Snowflake Arctic embeddings on credit-card and item data,
grouped by PAR / external_id.

Key design points (shared / serverless clusters):
- Model is loaded ONCE on the driver.
- Unique texts are embedded in batches on the driver (no UDF serialization of the model).
- Resulting DataFrames are ordinary Spark DataFrames.
- Compatible with Spark Connect / shared clusters.

Sections:
1. Imports and parameters
2. Utility functions
3. Credit-card candidate selection and feature assembly
4. Credit-card embeddings (driver-side)
5. Item / transaction feature assembly
6. Item embeddings (driver-side)
7. Basket embeddings (normalized vector sum)
"""

import os
import torch
import torch.nn.functional as Fnn
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StringType, ArrayType, FloatType, StructType, StructField
)
from pyspark.sql.window import Window
from pyspark.ml.feature import RegexTokenizer, Word2Vec
from pyspark.ml.functions import vector_to_array
from pyspark.storagelevel import StorageLevel
from transformers import AutoTokenizer, AutoModel

# ---------------------------------------------------------------------------
# 1. Imports and parameters
# ---------------------------------------------------------------------------
spark.conf.set("spark.databricks.execution.timeout", "3600000")

LOOKBACK_MONTHS = 1

IDR_RUN_DATE = spark.sql(
    f"""
    select add_months(current_date(), -{LOOKBACK_MONTHS}) dt
    """
).first()["dt"]

# Legacy Word2Vec paths (kept for reference; not used in this Arctic path)
CC_MODEL_PATH = "dbfs:/models/customer_idr/cc_w2v"
ITEM_MODEL_PATH = "dbfs:/models/customer_idr/item_w2v"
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
table_popular = spark.table("prod.customer.embeddings_popular_items_with_description")

CC_EMBEDDINGS = "prod.customer.credit_card_embeddings"
CC_PRE_TABLE = "prod.customer.credit_card_prepped"

CC_KEY = "record_id"
TXN_KEY = "transactional_index"
SAL_KEY = "sals_trx_id"
STR_KEY = "id_str"
ITEM_KEY = "ID_CONSM_UNT_CD"

CC_PII_FIELDS = [
    "zip_code",
    "expiration_date",
    "card_type",
]
TXN_PII_FIELDS = [
    "onl_trx_sw",
]
STR_PII_FIELDS = [
    "STR_NM",
    "STR_ADR_1",
    "STR_ADR_CITY",
    "STR_ADR_ST",
    "STR_ADR_POST_CD",
]
ITEM_FIELDS = [
    "DSC_ITEM",
    "ID_SUB_COMM",
    "DSC_COMM",
    "DSC_CLASS",
    "DSC_DEPT",
    "DSC_CAT",
    "DSC_BRAND",
    "DSC_VENDOR",
    "DSC_MFG_CO",
    "NM_PARNT_CO",
    "DSC_SEASONALITY",
    "ONLIN_PROD_DES",
    "ONLIN_CAT_HIER_DES",
]

ALL_PII_FIELDS = CC_PII_FIELDS + TXN_PII_FIELDS + STR_PII_FIELDS

EMBEDDING_DIM = 768
N_PARTS = 320
SAMPLE_TRAIN = 1.0
SAMPLE_TRAIN_ITEM = 0.2
SAMPLE_SEED = 42
MIN_NONEMPTY_FIELDS = 4
SIM_THRESHOLD = 0.78
TOP_K_PER_CC = 5
ENOUGH_PURCHASES = 20
TOP_ITEMS_LIMIT = 200

MODEL_NAME = "Snowflake/snowflake-arctic-embed-l-v2.0"
BATCH_SIZE = 2048  # driver-side batch size; tune to available driver memory

# ---------------------------------------------------------------------------
# 2. Functions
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
    ONLIN_PROD_DES, ONLIN_CAT_HIER_DES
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

def nonempty_count(fields):
    return sum(
        F.when(F.col(c).isNotNull() & (F.trim(F.col(c).cast("string")) != ""), 1).otherwise(0)
        for c in fields
    )

def zip5(colname):
    return F.regexp_extract(
        F.upper(F.coalesce(F.col(colname).cast("string"), F.lit(""))),
        r"(\d{5})",
        1,
    )

def last3(colname):
    return F.substring(
        F.regexp_replace(
            F.upper(F.coalesce(F.col(colname).cast("string"), F.lit(""))),
            r"[^A-Z0-9]",
            "",
        ),
        1,
        3,
    )

def l2_normalize(df):
    vals = vector_to_array(F.col("embedding")).cast("array<float>")
    norm = F.sqrt(F.aggregate(vals, F.lit(0.0), lambda acc, x: acc + x * x))
    unit = F.transform(vals, lambda x: x / norm)
    return (
        df.withColumn("vec", unit)
          .filter(F.col("embedding").isNotNull() & (norm > 0))
          .drop("embedding", "tokens")
    )

def l2_normalize_2(df, embedding_col, normalized_col):
    vals = vector_to_array(F.col(embedding_col)).cast("array<float>")
    norm = F.sqrt(F.aggregate(vals, F.lit(0.0), lambda acc, x: acc + x * x))
    unit = F.transform(vals, lambda x: x / norm)
    return (
        df.withColumn(normalized_col, unit)
          .filter(F.col(embedding_col).isNotNull() & (norm > 0))
          .drop(embedding_col)
    )

# ---------------------------------------------------------------------------
# Model loading (once on the driver)
# ---------------------------------------------------------------------------
print("Loading Snowflake Arctic model on driver...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
model.eval()

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = (
        attention_mask
        .unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )
    return torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(
        input_mask_expanded.sum(dim=1), min=1e-9
    )

@torch.no_grad()
def embed_texts(texts):
    """Batch-embed a list of strings. Returns list of list[float]."""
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

def embed_dataframe(df, text_col, id_cols, embedding_col="embedding"):
    """
    Embed unique values of text_col on the driver and join the embeddings back.
    Safe for shared / serverless clusters (model never leaves the driver).
    """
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

    result = (
        df.join(F.broadcast(lookup_df), df[text_col] == lookup_df["text"], "left")
          .drop("text")
    )
    return result

# ---------------------------------------------------------------------------
# 3. Dataframes for CC transaction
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
    # .filter(f"last_updated_ts >= '{IDR_RUN_DATE}'")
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
print(f"df_txn_bridge (temp) .................. : {df_txn_temp.count():,}")

record_ids_with_enough_txns = (
    df_txn_temp
    .groupBy("record_id")
    .agg(F.countDistinct("sals_trx_id").alias("txn_count"))
    .filter(F.col("txn_count") >= ENOUGH_PURCHASES)
    .select("record_id")
)
print(f"record_ids_with_enough_txns ........... : {record_ids_with_enough_txns.count():,}")

df_txn = (
    df_txn_temp
    .filter(f"created_ts >= '{IDR_RUN_DATE}'")
    .join(record_ids_with_enough_txns, on="record_id", how="inner")
    .dropDuplicates()
)
print(f"df_txn_bridge ......................... : {df_txn.count():,}")

df_str = (
    spark.table(STR_TABLE)
    .filter("STR_KEY is not null")
    .select("STR_KEY", *STR_PII_FIELDS)
    .dropDuplicates()
)
print(f"Store dataframe count ................. : {df_str.count():,}")

# join store and transaction data with cc data
df = (
    df_txn
    .join(df_cc, df_txn["record_id"] == df_cc["record_id"], "inner")
    .join(df_str, df_txn["id_str"] == df_str["STR_KEY"], "inner")
    .select(
        "external_id",
        "prod.customer.credit_card.record_id",
        "par",
        "id_str",
        *ALL_PII_FIELDS,
    )
    .withColumnRenamed("prod.customer.credit_card.record_id", "record_id")
    .dropDuplicates()
    .withColumn(
        "json",
        combine_names_udf(
            F.col("zip_code"),
            F.col("expiration_date"),
            F.col("card_type"),
            F.col("onl_trx_sw"),
            F.col("STR_NM"),
            F.col("STR_ADR_1"),
            F.col("STR_ADR_ST"),
            F.col("STR_ADR_CITY"),
            F.col("STR_ADR_POST_CD"),
        ),
    )
)
df.cache()
df.persist(StorageLevel.MEMORY_AND_DISK)
print(f"Joined dataframe count ................ : {df.count():,}")

# ---------------------------------------------------------------------------
# 4. Embeddings for CC transaction
#    (driver-side unique-text embedding – no UDF)
# ---------------------------------------------------------------------------
cc = embed_dataframe(
    df.fillna({"json": ""}),
    text_col="json",
    id_cols=["external_id", "record_id", "par", "id_str"],
    embedding_col="embedding_cc",
)
cc.createOrReplaceTempView("cc")
print(f"CC rows ............................... : {cc.count():,}")

# ---------------------------------------------------------------------------
# Items and Baskets
# ---------------------------------------------------------------------------
dfc = spark.table(CUST_SALE_TABLE)
df_all_items = (
    spark.table(ITEM_TABLE)
    .dropDuplicates()
)

top_items = (
    dfc
    .groupBy("consumer_unit_code_id")
    .agg(F.count("*").alias("n_purchases"))
    .join(df_all_items, df_all_items.ID_CONSM_UNT_CD == F.col("consumer_unit_code_id"), "inner")
    .select("consumer_unit_code_id", "DSC_ITEM", "n_purchases")
    .dropDuplicates()
    .orderBy("n_purchases", ascending=False)
    .limit(TOP_ITEMS_LIMIT)
)
print(f"top_items ............................. : {top_items.count():,}")

df_txn_joined = (
    df_txn
    .join(df_cc, "record_id", "inner")
    # .filter(f"created_ts >= '{IDR_RUN_DATE}'")  # already filtered
)
print(f"df_txn_joined ......................... : {df_txn_joined.count():,}")

df_txn_item_detail_temp = (
    df_txn_joined
    .join(
        table_txn_item_detail,
        df_txn.sals_trx_id == table_txn_item_detail.sale_transaction_id,
        how="inner",
    )
    .select("external_id", "par", "record_id", "sals_trx_id", "consumer_unit_code_id", "card_type")
)
print(f"df_txn_item_detail .................... : {df_txn_item_detail_temp.count():,}")

df_txn_item_detail = (
    df_txn_item_detail_temp
    .join(top_items, on="consumer_unit_code_id", how="left_anti")
)
print(f"df_txn_item_detail (after top filter) . : {df_txn_item_detail.count():,}")

df_par_with_items = (
    df_txn_item_detail
    .join(table_product, df_txn_item_detail.consumer_unit_code_id == table_product.ID_CONSM_UNT_CD, how="inner")
)
print(f"df_par_with_items ..................... : {df_par_with_items.count():,}")

# 5. Dataframe with items as json
df_item = (
    df_par_with_items
    .select(
        "external_id",
        "par",
        "record_id",
        "consumer_unit_code_id",
        "sals_trx_id",
        "card_type",
        *ITEM_FIELDS,
    )
    .dropDuplicates()
    .withColumn(
        "json",
        combine_names_udf_item(
            F.col("DSC_ITEM"),
            F.col("ID_SUB_COMM"),
            F.col("DSC_COMM"),
            F.col("DSC_CLASS"),
            F.col("DSC_DEPT"),
            F.col("DSC_CAT"),
            F.col("DSC_BRAND"),
            F.col("DSC_VENDOR"),
            F.col("DSC_MFG_CO"),
            F.col("NM_PARNT_CO"),
            F.col("DSC_SEASONALITY"),
            F.col("ONLIN_PROD_DES"),
            F.col("ONLIN_CAT_HIER_DES"),
        ),
    )
    .select("external_id", "par", "record_id", "sals_trx_id", "DSC_ITEM", "json")
)
print(f"Items dataframe count ................. : {df_item.count():,}")

# ---------------------------------------------------------------------------
# 6. Embeddings for item transaction
#    (driver-side unique-text embedding – no UDF)
# ---------------------------------------------------------------------------
ci = embed_dataframe(
    df_item.fillna({"json": ""}),
    text_col="json",
    id_cols=["external_id", "par", "record_id", "sals_trx_id", "DSC_ITEM"],
    embedding_col="embedding_item",
)
ci.createOrReplaceTempView("ci")
print(f"CI rows ............................... : {ci.count():,}")

# ---------------------------------------------------------------------------
# 7. Basket embeddings (normalized vector sum per external_id / par)
# ---------------------------------------------------------------------------
basket = (
    ci.filter(F.col("embedding_item").isNotNull())
    .groupBy("external_id", "par")
    .agg(
        F.collect_list("embedding_item").alias("embs"),
        F.count("*").alias("n_items"),
    )
    .withColumn(
        "embedding_basket_raw",
        F.expr(
            """
            transform(
                sequence(0, size(embs[0]) - 1),
                i -> aggregate(embs, cast(0 as double), (acc, e) -> acc + e[i])
            )
            """
        ),
    )
)

# L2-normalize the basket vector
basket = (
    basket.withColumn(
        "norm",
        F.sqrt(
            F.aggregate(
                F.col("embedding_basket_raw"),
                F.lit(0.0),
                lambda acc, x: acc + x * x,
            )
        ),
    )
    .withColumn(
        "embedding_basket",
        F.transform(F.col("embedding_basket_raw"), lambda x: x / F.col("norm")),
    )
    .filter(F.col("norm") > 0)
    .drop("embs", "embedding_basket_raw", "norm")
)
basket.createOrReplaceTempView("basket")
print(f"Basket rows ........................... : {basket.count():,}")

print("Pipeline complete. Temp views: cc, ci, basket")
