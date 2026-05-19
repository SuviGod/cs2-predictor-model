package com.cs2predictor.pipeline;

import com.cs2predictor.config.FeatureColumns;
import com.cs2predictor.config.ModelConfig;
import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.classification.LogisticRegression;
import org.apache.spark.ml.feature.StandardScaler;
import org.apache.spark.ml.feature.VectorAssembler;

/**
 * Builds the unfit Spark ML pipeline: VectorAssembler → StandardScaler → LogisticRegression.
 */
public final class TrainingPipelineBuilder {

    private TrainingPipelineBuilder() {}

    /**
     * Constructs and returns an <em>unfit</em> {@link Pipeline} ready for fitting or
     * wrapping in a {@code CrossValidator}.
     *
     * <p>Stages (in order):
     * <ol>
     *   <li>{@link VectorAssembler} — combines the 10 feature columns into a dense {@code features} vector.
     *   <li>{@link StandardScaler} — zero-mean, unit-variance scaling into {@code scaled_features};
     *       required for LogReg convergence under L2 regularization.
     *   <li>{@link LogisticRegression} — binary classifier; {@code elasticNetParam} is pinned to
     *       {@code 0.0} (pure L2) and not exposed in config. {@code regParam} is left at its Spark
     *       default — the caller must override it (smoke-test) or let the CV grid supply it (Step 5).
     * </ol>
     *
     * @param modelConfig supplies {@code maxIter}
     * @return an unfit pipeline; stage indices: 0 = assembler, 1 = scaler, 2 = lr
     */
    public static Pipeline build(ModelConfig modelConfig) {
        VectorAssembler vectorAssembler = new VectorAssembler()
                .setInputCols(FeatureColumns.ALL_FEATURES.toArray(new String[0]))
                .setOutputCol("features");

        StandardScaler scaler = new StandardScaler()
                .setInputCol("features")
                .setOutputCol("scaled_features")
                .setWithMean(true)
                .setWithStd(true);

        LogisticRegression lr = new LogisticRegression()
                .setLabelCol(FeatureColumns.LABEL)
                .setFeaturesCol("scaled_features")
                .setProbabilityCol("probability")
                .setMaxIter(modelConfig.maxIter())
                .setElasticNetParam(0.0);  // pinned to pure L2

        return new Pipeline().setStages(new PipelineStage[]{vectorAssembler, scaler, lr});
    }
}