package com.cs2predictor.config;

/**
 * Classifier choice and hyperparameter grid.
 *
 * <p>{@code type} is currently restricted to {@code "logistic_regression"};
 * future model types would extend the validation logic in
 * {@link ConfigLoader}. {@code maxIter} caps the number of LogReg iterations
 * per fit.
 */
public record ModelConfig(
        String type,
        int maxIter,
        HyperparametersConfig hyperparameters
) {
}
