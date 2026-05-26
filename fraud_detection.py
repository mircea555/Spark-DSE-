from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import time

spark = SparkSession.builder \
    .appName("CreditCardFraudDetection") \
    .master("spark://spark-master:7077") \
    .getOrCreate()

print("--- Loading Large Dataset ---")
start_time = time.time()
df = spark.read.csv("/opt/spark/data/creditcard.csv", header=True, inferSchema=True)

feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
data = assembler.transform(df).select("features", "Class")

train_data, test_data = data.randomSplit([0.6, 0.4], seed=42)
lr = LogisticRegression(labelCol="Class", featuresCol="features", maxIter=10)
print("--- Training Model across 2 Workers ---")
lr_model = lr.fit(train_data)

predictions = lr_model.transform(test_data)
evaluator = BinaryClassificationEvaluator(labelCol="Class")
accuracy = evaluator.evaluate(predictions)

print(f"--- Model Accuracy (AreaUnderROC): {accuracy:.4f} ---")
print(f"--- Total Execution Time: {time.time() - start_time:.2f} seconds ---")

predictions.explain()

spark.stop()