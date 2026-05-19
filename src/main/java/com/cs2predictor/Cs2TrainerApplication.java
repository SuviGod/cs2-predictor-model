package com.cs2predictor;

import com.cs2predictor.config.ConfigLoader;
import com.cs2predictor.config.ConfigurationException;
import com.cs2predictor.config.TrainingConfig;
import com.cs2predictor.data.DataSplitter;
import com.cs2predictor.data.SchemaValidator;
import com.cs2predictor.data.SnapshotLoader;
import com.cs2predictor.data.SplitDatasets;
import com.cs2predictor.evaluation.CalibrationEvaluator;
import com.cs2predictor.evaluation.ClassificationEvaluator;
import com.cs2predictor.evaluation.EvaluationReporter;
import com.cs2predictor.evaluation.ReferencePredictionsWriter;
import com.cs2predictor.persistence.ModelArtifactWriter;
import com.cs2predictor.pipeline.TrainingPipelineBuilder;
import com.cs2predictor.spark.SparkSessionFactory;
import com.cs2predictor.training.ModelTrainer;
import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.tuning.CrossValidatorModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.file.Path;
import java.util.Map;

/**
 * Entry point for the CS2 round-outcome trainer.
 *
 * <p><b>Step 7 scope:</b> model artifact persistence.
 * Steps 1–6 are preserved; this step adds model artifact writing (pipeline
 * model, metrics.json, config snapshot, model metadata).
 *
 * <p>Run via:
 * <pre>
 *   mvn compile exec:exec
 *   mvn compile exec:exec -Dexec.args="./config/training-config.yaml"
 *   mvn compile exec:exec -Dexec.args="/absolute/path/to/my-config.yaml"
 * </pre>
 */
public class Cs2TrainerApplication {

    private static final Logger LOG = LoggerFactory.getLogger(Cs2TrainerApplication.class);

    private static final String DEFAULT_CONFIG_PATH = "./config/training-config.yaml";

    public static void main(String[] args) {
        String configPath = (args.length > 0 && !args[0].isBlank())
                ? args[0]
                : DEFAULT_CONFIG_PATH;

        LOG.info("=== CS2 Predictor Trainer (Step 7: persistence) ===");

        TrainingConfig config;
        try {
            config = ConfigLoader.load(Path.of(configPath));
        } catch (ConfigurationException e) {
            LOG.error("Configuration error: {}", e.getMessage());
            if (e.getCause() != null) {
                LOG.error("Caused by:", e.getCause());
            }
            System.exit(1);
            return;  // unreachable, but keeps the compiler happy below
        }

        logConfig(config);

        try (SparkSession spark = SparkSessionFactory.create(config.spark())) {
            Dataset<Row> snapshots = SnapshotLoader.load(spark, config.input());

            LOG.info("--- Schema ---");
            snapshots.printSchema();

            SchemaValidator.validate(snapshots);

            SplitDatasets splits = DataSplitter.split(snapshots, config.split());

            Pipeline pipeline = TrainingPipelineBuilder.build(config.model());
            CrossValidatorModel cvModel = ModelTrainer.train(pipeline, splits.train(), config);

            Map<String, Object> metricsJson = Map.of();
            if (splits.test().isEmpty()) {
                LOG.warn("Test split is empty — evaluation skipped. " +
                        "Provide a larger dataset so matches are distributed across splits.");
            } else {
                Dataset<Row> predictions = cvModel.transform(splits.test());

                ClassificationEvaluator.Metrics classMetrics =
                        ClassificationEvaluator.evaluate(predictions);
                CalibrationEvaluator.Metrics calibMetrics =
                        CalibrationEvaluator.evaluate(predictions, config.evaluation());
                metricsJson = EvaluationReporter.report(classMetrics, calibMetrics);

                ReferencePredictionsWriter.maybeWrite(predictions, config);
            }

            long trainRows = splits.train().count();
            long valRows   = splits.val().count();
            long testRows  = splits.test().count();
            ModelArtifactWriter.write(cvModel, config, metricsJson, trainRows, valRows, testRows, spark);

            LOG.info("Step 7 (persistence) completed successfully.");
        } catch (Exception e) {
            LOG.error("Trainer failed", e);
            System.exit(1);
        }
    }

    private static void logConfig(TrainingConfig c) {
        LOG.info("Config loaded successfully:");
        LOG.info("  spark.appName            = {}", c.spark().appName());
        LOG.info("  spark.master             = {}", c.spark().master());
        LOG.info("  spark.shufflePartitions  = {}", c.spark().shufflePartitions());
        LOG.info("  spark.driverMemory       = {}", c.spark().driverMemory());
        LOG.info("  input.parquetPath        = {}", c.input().parquetPath());
        LOG.info("  split (train/val/test)   = {} / {} / {}",
                c.split().trainFraction(),
                c.split().validationFraction(),
                c.split().testFraction());
        LOG.info("  split.seed               = {}", c.split().seed());
        LOG.info("  split.cvFolds            = {}", c.split().cvFolds());
        LOG.info("  model.type               = {}", c.model().type());
        LOG.info("  model.maxIter            = {}", c.model().maxIter());
        LOG.info("  model.regParam grid     = {}", c.model().hyperparameters().regParam());
        LOG.info("  evaluation.calibrationBins         = {}", c.evaluation().calibrationBins());
        LOG.info("  evaluation.sliceBy                 = {}", c.evaluation().sliceBy());
        LOG.info("  evaluation.writeReferencePredictions = {}",
                c.evaluation().writeReferencePredictions());
        LOG.info("  output.modelDir          = {}", c.output().modelDir());
        LOG.info("  output.overwriteExisting = {}", c.output().overwriteExisting());
    }
}
