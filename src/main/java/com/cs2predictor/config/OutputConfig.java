package com.cs2predictor.config;

/**
 * Output location for the trained model bundle.
 *
 * <p>{@code modelDir} will contain the {@code pipeline-model/} subdirectory
 * (Spark {@code PipelineModel.save()} format), {@code metrics.json},
 * {@code config.snapshot.yaml}, {@code model-metadata.json}, and (when
 * enabled) {@code reference-predictions/}. {@code overwriteExisting}
 * controls whether the trainer is allowed to clobber an existing directory.
 */
public record OutputConfig(
        String modelDir,
        boolean overwriteExisting
) {
}
