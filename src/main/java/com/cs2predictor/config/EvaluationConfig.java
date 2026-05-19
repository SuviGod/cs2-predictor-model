package com.cs2predictor.config;

import java.util.List;

/**
 * Evaluation parameters.
 *
 * <p>{@code calibrationBins} controls reliability-diagram and ECE binning.
 * {@code sliceBy} is the list of dimensions to compute sliced metrics over
 * (e.g. by {@code bomb_planted}, alive-count differential, round-time
 * tertiles). {@code writeReferencePredictions} toggles persistence of the
 * test-set predictions Parquet, useful for offline reliability plots.
 */
public record EvaluationConfig(
        int calibrationBins,
        List<String> sliceBy,
        boolean writeReferencePredictions
) {
}
