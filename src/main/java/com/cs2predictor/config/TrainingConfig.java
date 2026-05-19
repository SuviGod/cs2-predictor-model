package com.cs2predictor.config;

/**
 * Top-level training configuration loaded from YAML.
 *
 * <p>The structure mirrors the YAML schema directly. Jackson binds YAML keys to
 * record components by name (works because the build compiles with
 * {@code -parameters} and registers {@code ParameterNamesModule}).
 */
public record TrainingConfig(
        SparkConfig spark,
        InputConfig input,
        SplitConfig split,
        ModelConfig model,
        EvaluationConfig evaluation,
        OutputConfig output
) {
}
