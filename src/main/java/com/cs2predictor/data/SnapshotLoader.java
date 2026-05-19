package com.cs2predictor.data;

import com.cs2predictor.config.InputConfig;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Loads the preprocessed snapshot Parquet into a Spark DataFrame.
 */
public final class SnapshotLoader {

    private static final Logger LOG = LoggerFactory.getLogger(SnapshotLoader.class);

    private SnapshotLoader() {}

    /**
     * Reads the Parquet snapshot data from the path specified in {@code config}.
     * Supports both a single file and a directory of Parquet part-files.
     */
    public static Dataset<Row> load(SparkSession spark, InputConfig config) {
        LOG.info("Loading snapshots from: {}", config.parquetPath());
        Dataset<Row> df = spark.read().parquet(config.parquetPath());
        LOG.info("Loaded {} rows from {}", df.count(), config.parquetPath());
        return df;
    }
}