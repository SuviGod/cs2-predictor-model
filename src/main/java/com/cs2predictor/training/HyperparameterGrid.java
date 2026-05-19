package com.cs2predictor.training;

import com.cs2predictor.config.HyperparametersConfig;
import org.apache.spark.ml.classification.LogisticRegression;
import org.apache.spark.ml.param.ParamMap;
import org.apache.spark.ml.tuning.ParamGridBuilder;

/**
 * Builds the hyperparameter search grid for cross-validation.
 *
 * <p>The grid is 1-dimensional: only {@code regParam} (L2 strength) varies.
 * {@code elasticNetParam} is pinned to {@code 0.0} in the pipeline and never
 * added here.
 */
public final class HyperparameterGrid {

    private HyperparameterGrid() {}

    /**
     * Constructs a {@link ParamMap} array over the {@code regParam} values in
     * {@code hp}. One entry per configured value; order matches
     * {@link HyperparametersConfig#regParam()}.
     *
     * @param lr the {@link LogisticRegression} stage whose parameter handle is used
     * @param hp hyperparameter config supplying the {@code regParam} list
     */
    public static ParamMap[] build(LogisticRegression lr, HyperparametersConfig hp) {
        double[] values = hp.regParam().stream().mapToDouble(Double::doubleValue).toArray();
        return new ParamGridBuilder()
                .addGrid(lr.regParam(), values)
                .build();
    }
}
