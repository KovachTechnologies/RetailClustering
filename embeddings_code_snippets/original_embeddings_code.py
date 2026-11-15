###########################################################################
# 01 code snippet:
# Word2Vec model applied to credit card data
# this snippet focuses on  training the model and saving it
###########################################################################

# initialize tokenizer
tok = (
    RegexTokenizer(inputCol="json", outputCol-"tokens", pattern="\\w+")
    setToLowercase(True)
    setMinTokenLength(2)
)

# tokenize the 'json' column in the dataframe 'df'
df_tok = tok.transform(df.fillna({"json"; ""}))

# create a training dataframe, 'train_df' from the tokenized data
train_df = (
    df_tok.select( "tokens")
    .sample (SAMPLE TRAIN, seed-SAMPLE_SEED)
    .repartition(N_PARTS)
)

# instantiate Word2Vec model
w2v = (
    Word2Vec()
    .setVectorSize(EMBEDDING_DIM)
    .setMinCount(1)
    .setwindowSize(3)
    .setNumPartitions(N_PARTS)
    .setMaxIter(1)
    .setInputCol("tokens")
    .setOutputCol("embedding")
)

print(f"Fitting Word2Vec, train_df size ... : {train_df.count() :,}")

# train Word2Vec model on train_df data
w2v_model = w2v.fit(train_df)

# remove any previously saved models 
try:
    dbutils.fs.rm( CC_MODEL_PATH, recurse=True )
except:
    pass

# write the data - should this be the trained 'w2v_model' instead of 'w2v'??
w2v.write().overwrite().save(CC_MODEL_PATH)

# apply the trained model and post process (l2_normalize())
cc = 12_normalize(w2v_model.transform(df_tok)).withColumnRenamed("vec", "embedding_cc")

cc.createOrReplaceTempView("cc")

print(f"Word2Vec rows cc : {cc.count() :,}")


###########################################################################
# 02 code snippet:
# Word2Vec model applied to item data 
# - (items in customers' baskets for the purpose of behavioral profiling
# this snippet focuses on  training the model and saving it
###########################################################################

# initialize tokenizer
tok_item = (
    RegexTokenizer(inputCol="json", outputCol="tokens", pattern="\\w+")
    .setToLowercase (True)
    .setMinTokenLength (2)

# tokenize the 'json' column in the dataframe 'df_item'
df_tok_item = tok_item.transform(df_item.fillna({"json": ""}))

# create a training dataframe, 'train_df_item' from the tokenized data
train_df_item = (
    df_tok_item.select("tokens")
    .sample(SAMPLE_TRAIN_ITEM, seed=0.01)
    .repartition(N_PARTS)
)

# instantiate Word2Vec model
w2v_item = (
    Word2Vec()
    .setVectorSize(EMBEDDING_DIM)
    .setMinCount(1)
    .setwindowSize(3)
    .setNumPartitions(N_PARTS)
    .setMaxIter(1)
    .setInputCol("tokens")
    .setoutputCo1("embedding")
)

print(f"Fitting Word2Vec, train_df_item size: {train_df_item. count () :,}")

# train Word2Vec model on train_df_item data
w2v_model_item = w2v_item.fit(train_df_item)

# remove any previously saved models 
try:
    dbutils.fs.rm( ITEM_MODEL_PATH, recurse=True )
except:
    pass

# write the data - 'w2v_model_item' seems like the right thing to save, not the uninitialized 'w2v_item'
w2v_model_item.write().overwrite().save(ITEM_MODEL_PATH)

# apply the trained model and post process (l2_normalize())
ci = 12_normalize(w2v_model_item.transform(df_tok_item))

print(f"Word2vec rows ci ........: {ci.count():,}")

###########################################################################
# 03 code snippet:
# RandomForest model
# - concatenate word2vec embeddings for credit card and items
# - include other data such as the Jaccard index on customer items
# - RandomForest classifer then predicts matches/nonmatches
# - training data is known matches/non-matches from PAR data
# this snippet focuses on  training the model and saving it
###########################################################################

# intialize random forest classifier
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    maxDepth=8,
    seed=42
)

# train the model
model = rf.fit(train_df)

# remove previous models (if any)
try:
    dbutils.fs.rm(RF_MODEL_PATH, recurse=True )
except:
    pass

# save the trained model
model.write().overwrite().save(RF_MODEL_PATH)

###########################################################################
# 04 code snippet:
# load Word2Vec model and apply it to credit card data
# - note:  the RegexTokenizer is untrained, thus not saved/loaded 
# - the below produces the following eror:
#   `AttributeError: 'Word2Vec' object has no attribute 'transform'`
###########################################################################

# initialize tokenizer
tok = (
    RegexTokenizer(inputCol="json", outputCol-"tokens", pattern="\\w+")
    setToLowercase(True)
    setMinTokenLength(2)
)

# apply tokenizer to 'json' column in 'df' (just like in training)
df_tok = tok.transform(df.fillna({"json": ""})

# Load pre-trained Word2Vec model instead of training a new one
w2v_model = Word2Vec.load(CC_MODEL_PATH)

# Apply the loaded model (this emits an error)
cc = (
    l2_normalize(w2v_model.transtorm(dt_tok))
    .withColumnRenamed("vec", "embedding_cc")
)

cc.createOrReplaceTempView("cc")
print(f"Word2Vec rows cc {cc.count() :,}")
