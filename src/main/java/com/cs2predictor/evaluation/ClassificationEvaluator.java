package com.cs2predictor.evaluation;

import com.cs2predictor.config.FeatureColumns;
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.sql.Column;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import static org.apache.spark.ml.functions.vector_to_array;
import static org.apache.spark.sql.functions.*;

/**
 * Computes standard binary classification metrics on a predictions DataFrame.
 *
 * <p>The input must contain {@code probability} (ML vector), {@code prediction}
 * (double), and {@code ct_won} (int) columns — all produced by
 * {@code PipelineModel.transform()}.
 */
public final class ClassificationEvaluator {

    private static final Logger LOG = LoggerFactory.getLogger(ClassificationEvaluator.class);

    private ClassificationEvaluator() {}

    /** Immutable snapshot of all classification metrics for one evaluation run. */
    public record Metrics(double auc, double logLoss, double accuracy, double f1) {}

    /**
     * Evaluates AUC, log loss, accuracy and F1 on {@code predictions}.
     * {@code prob_ct_win} (P(ct_won=1)) is extracted internally; the column is
     * not required to be present on input.
     */
    public static Metrics evaluate(Dataset<Row> predictions) {
        Column probabilityArray = vector_to_array(col("probability"), "float64");

        Dataset<Row> df = predictions.withColumn("prob_ct_win",
                probabilityArray.getItem(1));

        double auc = new BinaryClassificationEvaluator()
                .setLabelCol(FeatureColumns.LABEL)
                .setMetricName("areaUnderROC")
                .evaluate(df);

        double logLoss = computeLogLoss(df);

        double accuracy = new MulticlassClassificationEvaluator()
                .setLabelCol(FeatureColumns.LABEL)
                .setPredictionCol("prediction")
                .setMetricName("accuracy")
                .evaluate(df);

        double f1 = new MulticlassClassificationEvaluator()
                .setLabelCol(FeatureColumns.LABEL)
                .setPredictionCol("prediction")
                .setMetricName("f1")
                .evaluate(df);

        LOG.info("Classification — AUC={}, logLoss={}, accuracy={}, F1={}",
                String.format("%.4f", auc), String.format("%.4f", logLoss),
                String.format("%.4f", accuracy), String.format("%.4f", f1));

        return new Metrics(auc, logLoss, accuracy, f1);
    }

    /**
     * Binary cross-entropy with probabilities clipped to (1e-15, 1−1e-15) to
     * guard against log(0).
     */
    private static double computeLogLoss(Dataset<Row> df) {
        Dataset<Row> clipped = df.withColumn("prob_ct_win",
                greatest(least(col("prob_ct_win"), lit(1.0 - 1e-15)), lit(1e-15)));

        return clipped.select(
                mean(when(col(FeatureColumns.LABEL).equalTo(1),
                            lit(-1.0).multiply(log(col("prob_ct_win"))))
                        .otherwise(lit(-1.0).multiply(log(lit(1.0).minus(col("prob_ct_win"))))))
                        .as("log_loss")
        ).first().getDouble(0);
    }
}
