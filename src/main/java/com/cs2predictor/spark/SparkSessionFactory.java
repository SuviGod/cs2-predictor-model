package com.cs2predictor.spark;

import com.cs2predictor.config.SparkConfig;
import org.apache.spark.sql.SparkSession;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Centralized {@link SparkSession} construction from a {@link SparkConfig}.
 *
 * <p>Keeping this in one place means tests, the main trainer, and any future
 * scripts share identical Spark configuration. Add new config keys here rather
 * than scattering {@code .config(...)} calls throughout the codebase.
 */
public final class SparkSessionFactory {

    private static final Logger LOG = LoggerFactory.getLogger(SparkSessionFactory.class);

    private SparkSessionFactory() {
        // utility class — no instances
    }

    public static SparkSession create(SparkConfig config) {
        LOG.info(
                "Creating SparkSession (app='{}', master='{}', shufflePartitions={}, driverMemory='{}')",
                config.appName(),
                config.master(),
                config.shufflePartitions(),
                config.driverMemory()
        );

        warnIfDriverMemoryIgnored(config);

        SparkSession spark = SparkSession.builder()
                .appName(config.appName())
                .master(config.master())
                .config("spark.sql.shuffle.partitions", config.shufflePartitions())
                .config("spark.driver.memory", config.driverMemory())
                // Adaptive Query Execution: enabled by default in Spark 3.2+,
                // but pinning here makes the intent explicit.
                .config("spark.sql.adaptive.enabled", "true")
                // Suppress the noisy stage progress bar in console output.
                .config("spark.ui.showConsoleProgress", "false")
                .getOrCreate();

        LOG.info("SparkSession ready (Spark version: {})", spark.version());
        return spark;
    }

    private static void warnIfDriverMemoryIgnored(SparkConfig config) {
        if (config.master() != null && config.master().startsWith("local")) {
            LOG.warn(
                    "Running in local mode: spark.driver.memory='{}' is informational only. "
                            + "The driver heap is fixed by -Xmx on the launching JVM. "
                            + "Update the exec-maven-plugin -Xmx argument (or your java -Xmx flag) "
                            + "to actually change the heap.",
                    config.driverMemory()
            );
        }
    }
}
