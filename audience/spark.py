"""One local Spark session with Delta Lake. On Databricks the platform provides this session."""
import os

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def session(cores: str | None = None) -> SparkSession:
    b = (SparkSession.builder.appName("audience-ledger").master(f"local[{cores or os.environ.get('SPARK_CORES', '6')}]")
         .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
         .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
         .config("spark.sql.shuffle.partitions", "12").config("spark.driver.memory", "5g")
         .config("spark.databricks.delta.snapshotPartitions", "2")
         .config("spark.databricks.delta.retentionDurationCheck.enabled", "false")      # forget() must be able to clean old versions at once
         .config("spark.sql.session.timeZone", "UTC").config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
         .config("spark.sql.sources.partitionOverwriteMode", "static"))
    s = configure_spark_with_delta_pip(b).getOrCreate()
    s.sparkContext.setLogLevel("ERROR")
    return s
