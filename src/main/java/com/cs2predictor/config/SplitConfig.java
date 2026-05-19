package com.cs2predictor.config;

/**
 * Match-grouped train/validation/test split parameters.
 *
 * <p>Fractions must sum to {@code 1.0} (validated at load time). {@code seed}
 * controls the deterministic hash that assigns each {@code match_id} to a
 * partition, so reruns produce identical splits. {@code cvFolds} is the number
 * of cross-validation folds used during hyperparameter search inside the
 * training set (must be ≥ 2).
 */
public record SplitConfig(
        double trainFraction,
        double validationFraction,
        double testFraction,
        long seed,
        int cvFolds
) {
}
