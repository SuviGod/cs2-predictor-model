package com.cs2predictor.config;

/**
 * Spark session settings.
 *
 * <p><b>About {@code driverMemory}:</b> in local mode (master starts with
 * {@code "local"}), the JVM heap is fixed at process start, so setting
 * {@code spark.driver.memory} via the SparkSession builder has no effect.
 * Use {@code -Xmx} on the launching JVM instead (see {@code exec-maven-plugin}
 * configuration in {@code pom.xml}). The value here is functional once you move
 * to {@code spark-submit} / cluster mode. {@link com.cs2predictor.spark.SparkSessionFactory}
 * emits a warning when this mismatch could bite.
 */
public record SparkConfig(
        String appName,
        String master,
        int shufflePartitions,
        String driverMemory
) {
}
