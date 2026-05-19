package com.cs2predictor.evaluation;

import com.cs2predictor.config.EvaluationConfig;
import com.cs2predictor.config.FeatureColumns;
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator;
import org.apache.spark.sql.Column;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.expressions.Window;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.apache.spark.ml.functions.vector_to_array;
import static org.apache.spark.sql.functions.*;

/**
 * Computes calibration quality metrics: Brier score, ECE, reliability table,
 * and per-slice breakdowns over the configured slice dimensions.
 */
public final class CalibrationEvaluator {

    private static final Logger LOG = LoggerFactory.getLogger(CalibrationEvaluator.class);

    private CalibrationEvaluator() {}

    /**
     * One bin in the reliability (calibration) diagram.
     *
     * @param binLower     lower edge of probability bin [0, 1)
     * @param binUpper     upper edge of probability bin (0, 1]
     * @param predictedMean mean predicted probability in this bin
     * @param observedMean  fraction of positive labels in this bin
     * @param count         number of predictions falling in this bin
     */
    public record ReliabilityBin(
            double binLower,
            double binUpper,
            double predictedMean,
            double observedMean,
            long count
    ) {}

    /**
     * Calibration metrics for one evaluation run.
     *
     * @param brierScore  mean squared error between predicted probability and label
     * @param ece         Expected Calibration Error (weighted average of per-bin gaps)
     * @param reliability reliability diagram bins, ordered by probability
     * @param slices      per-dimension, per-value Brier and AUC metrics
     */
    public record Metrics(
            double brierScore,
            double ece,
            List<ReliabilityBin> reliability,
            Map<String, Map<String, Map<String, Double>>> slices
    ) {}

    /**
     * Evaluates calibration on {@code predictions}. {@code prob_ct_win} is
     * extracted internally from the {@code probability} vector.
     */
    public static Metrics evaluate(Dataset<Row> predictions, EvaluationConfig config) {
        Column probabilityArray = vector_to_array(col("probability"), "float64");

        Dataset<Row> df = predictions.withColumn("prob_ct_win",
                probabilityArray.getItem(1));

        double brierScore = computeBrierScore(df);
        List<ReliabilityBin> reliability = computeReliabilityTable(df, config.calibrationBins());
        double ece = computeEce(reliability);
        Map<String, Map<String, Map<String, Double>>> slices =
                computeSlicedMetrics(df, config.sliceBy());

        LOG.info("Calibration — Brier={}, ECE={}",
                String.format("%.4f", brierScore), String.format("%.4f", ece));

        return new Metrics(brierScore, ece, reliability, slices);
    }

    public static double computeBrierScore(Dataset<Row> df) {
        return df.agg(mean(
                pow(col("prob_ct_win").minus(col(FeatureColumns.LABEL).cast("double")), 2))
        ).first().getDouble(0);
    }

    public static List<ReliabilityBin> computeReliabilityTable(Dataset<Row> df, int numBins) {
        double binWidth = 1.0 / numBins;

        List<Row> rows = df
                .withColumn("bin",
                        least(floor(col("prob_ct_win").multiply(numBins)).cast("int"),
                                lit(numBins - 1)))
                .groupBy("bin")
                .agg(
                        count("*").as("cnt"),
                        avg("prob_ct_win").as("pred_mean"),
                        avg(col(FeatureColumns.LABEL).cast("double")).as("obs_mean")
                )
                .orderBy("bin")
                .collectAsList();

        List<ReliabilityBin> table = new ArrayList<>(rows.size());
        for (Row row : rows) {
            int binIdx = row.getInt(0);
            table.add(new ReliabilityBin(
                    binIdx * binWidth,
                    (binIdx + 1) * binWidth,
                    row.getDouble(2),
                    row.getDouble(3),
                    row.getLong(1)
            ));
        }
        return table;
    }

    private static double computeEce(List<ReliabilityBin> table) {
        long total = table.stream().mapToLong(ReliabilityBin::count).sum();
        if (total == 0) return 0.0;
        return table.stream()
                .mapToDouble(b -> (b.count() / (double) total)
                        * Math.abs(b.predictedMean() - b.observedMean()))
                .sum();
    }

    // ---- Sliced metrics ------------------------------------------------

    private static Map<String, Map<String, Map<String, Double>>> computeSlicedMetrics(
            Dataset<Row> df, List<String> sliceBy) {

        BinaryClassificationEvaluator aucEval = new BinaryClassificationEvaluator()
                .setLabelCol(FeatureColumns.LABEL)
                .setMetricName("areaUnderROC");

        Map<String, Map<String, Map<String, Double>>> result = new LinkedHashMap<>();

        for (String dim : sliceBy) {
            Dataset<Row> enriched = addSliceColumn(df, dim);
            if (enriched == null) continue;

            Map<String, Map<String, Double>> dimMetrics = new LinkedHashMap<>();

            List<Row> values = enriched.select(dim).distinct().orderBy(dim).collectAsList();
            for (Row row : values) {
                Object val = row.get(0);
                if (val == null) continue;
                String key = val.toString();

                Dataset<Row> slice = enriched.filter(col(dim).equalTo(val));
                double brier = slice.agg(mean(
                        pow(col("prob_ct_win").minus(col(FeatureColumns.LABEL).cast("double")), 2))
                ).first().getDouble(0);

                double auc;
                try {
                    auc = aucEval.evaluate(slice);
                } catch (Exception e) {
                    LOG.warn("AUC unavailable for slice {}={}: {}", dim, key, e.getMessage());
                    auc = Double.NaN;
                }

                Map<String, Double> metrics = new LinkedHashMap<>();
                metrics.put("brier", brier);
                metrics.put("auc", auc);
                dimMetrics.put(key, metrics);
            }
            result.put(dim, dimMetrics);
        }
        return result;
    }

    /**
     * Adds the derived slice column for {@code dim} if it does not already
     * exist, returns {@code null} (with a warning) for unknown dimensions.
     */
    private static Dataset<Row> addSliceColumn(Dataset<Row> df, String dim) {
        return switch (dim) {
            case "bomb_planted" -> df;  // already a column

            case "alive_diff_bucket" -> df.withColumn("alive_diff_bucket",
                    signum(col(FeatureColumns.CT_ALIVE)
                            .minus(col(FeatureColumns.T_ALIVE))).cast("int"));

            // ntile over the full dataset, ordered by remaining_time → values 1, 2, 3
            case "remaining_time_tertile" -> df.withColumn("remaining_time_tertile",
                    ntile(3).over(Window.orderBy(FeatureColumns.REMAINING_TIME)));

            default -> {
                LOG.warn("Unknown slice dimension '{}' — skipping", dim);
                yield null;
            }
        };
    }
}
