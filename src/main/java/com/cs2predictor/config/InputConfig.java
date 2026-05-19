package com.cs2predictor.config;

/**
 * Input data location. {@code parquetPath} may point at a single file or a
 * directory of Parquet files (Spark auto-discovers files in a directory).
 */
public record InputConfig(
        String parquetPath
) {
}
