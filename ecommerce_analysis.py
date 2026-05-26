from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import time

spark = SparkSession.builder \
    .appName("BrazilianECommerceAnalysis") \
    .master("spark://spark-master:7077") \
    .getOrCreate()

print("--- Starting Analysis ---")
start_time = time.time()
df_customers = spark.read.csv("/opt/spark/data/olist_customers_dataset.csv", header=True, inferSchema=True)

city_counts = df_customers.groupBy("customer_state", "customer_city") \
    .count() \
    .orderBy(F.desc("count"))

city_counts.show(20)
city_counts.explain()

end_time = time.time()
print(f"--- Analysis Completed in {end_time - start_time:.2f} seconds ---")
spark.stop()