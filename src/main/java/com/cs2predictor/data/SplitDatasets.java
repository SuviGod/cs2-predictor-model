package com.cs2predictor.data;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;

/**
 * Result of a match-grouped train/validation/test split.
 *
 * <p>The {@code train} dataset includes a {@code cv_fold} integer column
 * (0 to cvFolds − 1) for use with Spark's {@code CrossValidator.setFoldCol}.
 */
public record SplitDatasets(
        Dataset<Row> train,
        Dataset<Row> val,
        Dataset<Row> test
) {}