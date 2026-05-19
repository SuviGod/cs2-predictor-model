package com.cs2predictor.config;

import java.util.List;

/**
 * Grid of values to search over during cross-validation.
 *
 * <p>{@code regParam} is the L2 regularization strength for logistic
 * regression. {@code elasticNetParam} is pinned to {@code 0.0} (pure L2) in
 * the trainer for performance and simplicity, so it is not exposed here.
 */
public record HyperparametersConfig(
        List<Double> regParam
) {
}
