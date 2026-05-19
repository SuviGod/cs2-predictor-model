package com.cs2predictor.evaluation;

import com.cs2predictor.config.FeatureColumns;
import com.cs2predictor.config.TrainingConfig;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SaveMode;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import static org.apache.spark.ml.functions.vector_to_array;
import static org.apache.spark.sql.functions.col;
import static org.apache.spark.sql.functions.expr;

/**
 * Optionally writes test-set predictions to a Parquet sidecar for offline
 * analysis (reliability plots, error inspection).
 *
 * <p>Toggled by {@code evaluation.writeReferencePredictions} in config.
 */
public final class ReferencePredictionsWriter {

    private static final Logger LOG = LoggerFactory.getLogger(ReferencePredictionsWriter.class);

    private ReferencePredictionsWriter() {}

    /**
     * Writes {@code predictions} to
     * {@code <output.modelDir>/reference-predictions/} if the config flag is
     * set. Does nothing otherwise.
     *
     * <p>Uses Snappy compression. Respects {@code output.overwriteExisting}:
     * fails if the target directory already exists and overwrite is false.
     */
    public static void maybeWrite(Dataset<Row> predictions, TrainingConfig config) {
        if (!config.evaluation().writeReferencePredictions()) {
            return;
        }

        String path = config.output().modelDir() + "/reference-predictions";
        SaveMode mode = config.output().overwriteExisting()
                ? SaveMode.Overwrite
                : SaveMode.ErrorIfExists;

        Dataset<Row> toWrite = predictions
                .withColumn("prob_ct_win",  vector_to_array(col("probability"), "float64").getItem(1))
                .select(
                        FeatureColumns.MATCH_ID,
                        FeatureColumns.ROUND_NUMBER,
                        FeatureColumns.TICK,
                        FeatureColumns.LABEL,
                        "prob_ct_win",
                        "prediction",
                        FeatureColumns.BOMB_PLANTED,
                        FeatureColumns.CT_ALIVE,
                        FeatureColumns.T_ALIVE,
                        FeatureColumns.REMAINING_TIME
                );

        LOG.info("Writing reference predictions to: {}", path);
        toWrite.write()
                .option("compression", "snappy")
                .mode(mode)
                .parquet(path);
        LOG.info("Reference predictions written ({} rows)", toWrite.count());
    }
}
