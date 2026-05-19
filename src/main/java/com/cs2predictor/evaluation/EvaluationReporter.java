package com.cs2predictor.evaluation;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Assembles all evaluation metrics into a structured {@link Map} suitable for
 * JSON serialization and logs a compact human-readable summary.
 *
 * <p>The returned map matches the {@code metrics.json} schema:
 * <pre>
 * {
 *   "global":      { "auc", "logLoss", "accuracy", "f1", "brier", "ece" },
 *   "reliability": [ { "binLower", "binUpper", "predicted", "observed", "count" }, ... ],
 *   "slices":      { "bomb_planted": { "0": { "brier", "auc" }, ... }, ... }
 * }
 * </pre>
 *
 * <p>Writing the map to disk is Step 7's responsibility ({@code ModelArtifactWriter}).
 */
public final class EvaluationReporter {

    private static final Logger LOG = LoggerFactory.getLogger(EvaluationReporter.class);

    private EvaluationReporter() {}

    /**
     * Logs a compact evaluation summary and returns a JSON-ready metrics map.
     *
     * @param classMetrics classification metrics from {@link ClassificationEvaluator}
     * @param calibMetrics calibration metrics from {@link CalibrationEvaluator}
     * @return structured map ready for Jackson serialization
     */
    public static Map<String, Object> report(
            ClassificationEvaluator.Metrics classMetrics,
            CalibrationEvaluator.Metrics calibMetrics) {

        logSummary(classMetrics, calibMetrics);

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("global", buildGlobal(classMetrics, calibMetrics));
        root.put("reliability", buildReliability(calibMetrics));
        root.put("slices", calibMetrics.slices());
        return root;
    }

    private static void logSummary(
            ClassificationEvaluator.Metrics cm, CalibrationEvaluator.Metrics cal) {

        LOG.info("╔══════════════════════════════════╗");
        LOG.info("║      Evaluation Summary          ║");
        LOG.info("╠══════════════════════════════════╣");
        LOG.info("║  AUC      = {}                ║", String.format("%-7.4f", cm.auc()));
        LOG.info("║  Log Loss = {}                ║", String.format("%-7.4f", cm.logLoss()));
        LOG.info("║  Accuracy = {}                ║", String.format("%-7.4f", cm.accuracy()));
        LOG.info("║  F1       = {}                ║", String.format("%-7.4f", cm.f1()));
        LOG.info("║  Brier    = {}                ║", String.format("%-7.4f", cal.brierScore()));
        LOG.info("║  ECE      = {}                ║", String.format("%-7.4f", cal.ece()));
        LOG.info("╚══════════════════════════════════╝");

        if (!cal.slices().isEmpty()) {
            LOG.info("Sliced metrics:");
            cal.slices().forEach((dim, values) -> {
                LOG.info("  [{}]", dim);
                values.forEach((key, metrics) ->
                        LOG.info("    {} → brier={}, auc={}",
                                key,
                                String.format("%.4f", metrics.get("brier")),
                                Double.isNaN(metrics.get("auc"))
                                        ? "n/a"
                                        : String.format("%.4f", metrics.get("auc"))));
            });
        }
    }

    private static Map<String, Object> buildGlobal(
            ClassificationEvaluator.Metrics cm, CalibrationEvaluator.Metrics cal) {

        Map<String, Object> global = new LinkedHashMap<>();
        global.put("auc",      cm.auc());
        global.put("logLoss",  cm.logLoss());
        global.put("accuracy", cm.accuracy());
        global.put("f1",       cm.f1());
        global.put("brier",    cal.brierScore());
        global.put("ece",      cal.ece());
        return global;
    }

    private static List<Map<String, Object>> buildReliability(CalibrationEvaluator.Metrics cal) {
        List<Map<String, Object>> list = new ArrayList<>(cal.reliability().size());
        for (CalibrationEvaluator.ReliabilityBin bin : cal.reliability()) {
            Map<String, Object> b = new LinkedHashMap<>();
            b.put("binLower",  bin.binLower());
            b.put("binUpper",  bin.binUpper());
            b.put("predicted", bin.predictedMean());
            b.put("observed",  bin.observedMean());
            b.put("count",     bin.count());
            list.add(b);
        }
        return list;
    }
}
