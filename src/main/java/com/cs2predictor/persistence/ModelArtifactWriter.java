package com.cs2predictor.persistence;

import com.cs2predictor.config.TrainingConfig;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.classification.LogisticRegressionModel;
import org.apache.spark.ml.tuning.CrossValidatorModel;
import org.apache.spark.sql.SparkSession;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Writes all training artifacts to the configured output directory:
 * <ul>
 *   <li>{@code pipeline-model/} — Spark {@link PipelineModel} (deployment artifact)</li>
 *   <li>{@code metrics.json} — evaluation metrics produced by the evaluation step</li>
 *   <li>{@code config.snapshot.yaml} — exact config used in this run (reproducibility)</li>
 *   <li>{@code model-metadata.json} — timestamp, row counts, best hyperparameters</li>
 * </ul>
 *
 * <p>Respects {@code output.overwriteExisting}: fails fast with a clear message if
 * the target directory is non-empty and overwrite is disabled.
 */
public final class ModelArtifactWriter {

    private static final Logger LOG = LoggerFactory.getLogger(ModelArtifactWriter.class);

    private ModelArtifactWriter() {}

    /**
     * Writes all model artifacts to {@code config.output().modelDir()}.
     *
     * @param cvModel     fitted cross-validator model; {@code bestModel()} is the
     *                    {@link PipelineModel} that gets persisted
     * @param config      full training config (provides output paths and flags)
     * @param metricsJson structured metrics map from {@code EvaluationReporter}
     *                    (may be empty if the test split was empty)
     * @param trainRows   row count of the training split
     * @param valRows     row count of the validation split
     * @param testRows    row count of the test split
     * @param spark       active {@link SparkSession} (used to read the Spark version)
     * @throws IOException if any file write fails
     */
    public static void write(
            CrossValidatorModel cvModel,
            TrainingConfig config,
            Map<String, Object> metricsJson,
            long trainRows,
            long valRows,
            long testRows,
            SparkSession spark) throws IOException {

        String modelDir = config.output().modelDir();
        Path outputPath = Path.of(modelDir);

        if (Files.exists(outputPath) && isNonEmpty(outputPath)) {
            if (!config.output().overwriteExisting()) {
                throw new IllegalStateException(String.format(
                        "Output directory '%s' already exists and is non-empty. " +
                        "Set output.overwriteExisting=true to allow overwriting.",
                        modelDir));
            }
            LOG.warn("Output directory '{}' already exists; overwriting as configured.", modelDir);
        }

        Files.createDirectories(outputPath);

        savePipelineModel(cvModel, config, modelDir);
        writeMetricsJson(metricsJson, outputPath);
        writeConfigSnapshot(config, outputPath);
        writeModelMetadata(cvModel, metricsJson, trainRows, valRows, testRows, spark, outputPath);

        LOG.info("All model artifacts written to: {}", modelDir);
    }

    // ---- private helpers ------------------------------------------------

    private static void savePipelineModel(
            CrossValidatorModel cvModel, TrainingConfig config, String modelDir) throws IOException {

        PipelineModel bestModel = (PipelineModel) cvModel.bestModel();
        String pipelinePath = modelDir + "/pipeline-model";
        LOG.info("Saving pipeline model to: {}", pipelinePath);
        if (config.output().overwriteExisting()) {
            bestModel.write().overwrite().save(pipelinePath);
        } else {
            bestModel.save(pipelinePath);
        }
    }

    private static void writeMetricsJson(
            Map<String, Object> metricsJson, Path outputPath) throws IOException {

        Path metricsPath = outputPath.resolve("metrics.json");
        LOG.info("Writing metrics to: {}", metricsPath);
        jsonMapper().writeValue(metricsPath.toFile(), metricsJson);
    }

    private static void writeConfigSnapshot(
            TrainingConfig config, Path outputPath) throws IOException {

        Path snapshotPath = outputPath.resolve("config.snapshot.yaml");
        LOG.info("Writing config snapshot to: {}", snapshotPath);
        new ObjectMapper(new YAMLFactory()).writeValue(snapshotPath.toFile(), config);
    }

    private static void writeModelMetadata(
            CrossValidatorModel cvModel,
            Map<String, Object> metricsJson,
            long trainRows,
            long valRows,
            long testRows,
            SparkSession spark,
            Path outputPath) throws IOException {

        PipelineModel bestModel = (PipelineModel) cvModel.bestModel();
        LogisticRegressionModel bestLr = (LogisticRegressionModel) bestModel.stages()[2];

        Map<String, Object> metadata = new LinkedHashMap<>();
        metadata.put("timestamp",    Instant.now().toString());
        metadata.put("sparkVersion", spark.version());
        metadata.put("trainRows",    trainRows);
        metadata.put("valRows",      valRows);
        metadata.put("testRows",     testRows);
        metadata.put("bestRegParam", bestLr.getRegParam());
        metadata.put("globalAuc",    extractGlobalAuc(metricsJson));

        Path metadataPath = outputPath.resolve("model-metadata.json");
        LOG.info("Writing model metadata to: {}", metadataPath);
        jsonMapper().writeValue(metadataPath.toFile(), metadata);
    }

    private static ObjectMapper jsonMapper() {
        return new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
    }

    private static double extractGlobalAuc(Map<String, Object> metricsJson) {
        Object global = metricsJson.get("global");
        if (global instanceof Map<?, ?> globalMap) {
            Object auc = globalMap.get("auc");
            if (auc instanceof Number n) {
                return n.doubleValue();
            }
        }
        return Double.NaN;
    }

    private static boolean isNonEmpty(Path dir) throws IOException {
        try (DirectoryStream<Path> stream = Files.newDirectoryStream(dir)) {
            return stream.iterator().hasNext();
        }
    }
}
