package com.cs2predictor.training;

import com.cs2predictor.config.FeatureColumns;
import com.cs2predictor.config.TrainingConfig;
import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.classification.LogisticRegression;
import org.apache.spark.ml.classification.LogisticRegressionModel;
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator;
import org.apache.spark.ml.param.ParamMap;
import org.apache.spark.ml.tuning.CrossValidator;
import org.apache.spark.ml.tuning.CrossValidatorModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

/**
 * Wraps the training pipeline in a k-fold {@link CrossValidator} and fits it
 * over the {@code regParam} grid.
 *
 * <p>Fold assignment is match-grouped: the {@code cv_fold} column added by
 * {@code DataSplitter} ensures all snapshots from the same match stay in the
 * same fold, preventing leakage between near-duplicate rows.
 */
public final class ModelTrainer {

    private static final Logger LOG = LoggerFactory.getLogger(ModelTrainer.class);

    private ModelTrainer() {}

    /**
     * Fits a {@link CrossValidatorModel} over the configured {@code regParam} grid.
     *
     * <p>Assumes {@code pipeline.getStages()[2]} is the {@link LogisticRegression}
     * stage (as built by {@code TrainingPipelineBuilder}). {@code trainWithFolds}
     * must contain a {@code cv_fold} integer column and have at least
     * {@code config.split().cvFolds()} distinct matches.
     *
     * @param pipeline       unfit pipeline (assembler → scaler → lr)
     * @param trainWithFolds training DataFrame with {@code cv_fold} column
     * @param config         full training config
     * @return the fitted {@link CrossValidatorModel} containing the best pipeline
     */
    public static CrossValidatorModel train(
            Pipeline pipeline, Dataset<Row> trainWithFolds, TrainingConfig config) {

        LogisticRegression lr = (LogisticRegression) pipeline.getStages()[2];
        ParamMap[] grid = HyperparameterGrid.build(lr, config.model().hyperparameters());

        CrossValidator cv = new CrossValidator()
                .setEstimator(pipeline)
                .setEstimatorParamMaps(grid)
                .setEvaluator(new BinaryClassificationEvaluator()
                        .setLabelCol(FeatureColumns.LABEL)
                        .setMetricName("areaUnderROC"))
                .setNumFolds(config.split().cvFolds())
                .setFoldCol("cv_fold")
                .setSeed(config.split().seed())
                .setParallelism(1);

        checkFoldCoverage(trainWithFolds, config.split().cvFolds());

        List<Double> regParams = config.model().hyperparameters().regParam();
        LOG.info("Starting {}-fold CV over {} regParam values: {}",
                config.split().cvFolds(), regParams.size(), regParams);

        CrossValidatorModel cvModel = cv.fit(trainWithFolds);

        logResults(cvModel, regParams, config.split().cvFolds());

        return cvModel;
    }

    /**
     * Fails fast with a clear message if the training set doesn't have enough
     * populated folds — prevents an obscure Spark internal exception later.
     */
    private static void checkFoldCoverage(Dataset<Row> trainWithFolds, int requiredFolds) {
        long presentFolds = trainWithFolds.select("cv_fold").distinct().count();
        if (presentFolds < requiredFolds) {
            long matchCount = trainWithFolds.select(FeatureColumns.MATCH_ID).distinct().count();
            throw new IllegalArgumentException(String.format(
                    "CrossValidator needs %d populated folds but the training set only has %d " +
                    "(from %d match(es)). Either provide more matches or lower split.cvFolds in config.",
                    requiredFolds, presentFolds, matchCount));
        }
    }

    private static void logResults(
            CrossValidatorModel cvModel, List<Double> regParams, int cvFolds) {

        double[] avgMetrics = cvModel.avgMetrics();
        LOG.info("CV results ({}-fold avg AUC per regParam):", cvFolds);
        for (int i = 0; i < avgMetrics.length; i++) {
            LOG.info("  regParam={} => {}", regParams.get(i), String.format("%.4f", avgMetrics[i]));
        }

        PipelineModel bestPipeline = (PipelineModel) cvModel.bestModel();
        LogisticRegressionModel bestLr = (LogisticRegressionModel) bestPipeline.stages()[2];
        LOG.info("Best regParam = {} (avg CV AUC = {})",
                bestLr.getRegParam(),
                String.format("%.4f", avgMetrics[bestIndex(avgMetrics)]));
    }

    private static int bestIndex(double[] metrics) {
        int best = 0;
        for (int i = 1; i < metrics.length; i++) {
            if (metrics[i] > metrics[best]) best = i;
        }
        return best;
    }
}
