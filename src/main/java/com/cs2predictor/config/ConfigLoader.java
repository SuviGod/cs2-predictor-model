package com.cs2predictor.config;

import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory;
import com.fasterxml.jackson.module.paramnames.ParameterNamesModule;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Reads {@link TrainingConfig} from a YAML file (or classpath resource) and
 * runs semantic validation on the loaded values.
 *
 * <p>All failure modes — missing file, malformed YAML, missing fields, invalid
 * values — surface as {@link ConfigurationException} so callers only need one
 * catch block.
 */
public final class ConfigLoader {

    private static final Logger LOG = LoggerFactory.getLogger(ConfigLoader.class);

    private static final ObjectMapper YAML_MAPPER = new ObjectMapper(new YAMLFactory())
            .registerModule(new ParameterNamesModule())
            // Fail loudly if the YAML contains keys the schema doesn't know about,
            // so typos surface immediately rather than silently being ignored.
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, true);

    private ConfigLoader() {
        // utility class
    }

    /** Load and validate a config from the given filesystem path. */
    public static TrainingConfig load(Path configPath) {
        LOG.info("Loading config from: {}", configPath.toAbsolutePath());

        if (!Files.exists(configPath)) {
            throw new ConfigurationException(
                    "Config file not found: " + configPath.toAbsolutePath());
        }
        if (!Files.isRegularFile(configPath)) {
            throw new ConfigurationException(
                    "Config path is not a regular file: " + configPath.toAbsolutePath());
        }

        TrainingConfig config;
        try {
            config = YAML_MAPPER.readValue(configPath.toFile(), TrainingConfig.class);
        } catch (IOException e) {
            throw new ConfigurationException(
                    "Failed to parse YAML config at " + configPath + ": " + e.getMessage(), e);
        }

        validate(config);
        return config;
    }

    /** Load and validate a config from a classpath resource (e.g. for tests). */
    public static TrainingConfig loadFromClasspath(String resourcePath) {
        LOG.info("Loading config from classpath: {}", resourcePath);

        try (InputStream in = ConfigLoader.class.getResourceAsStream(resourcePath)) {
            if (in == null) {
                throw new ConfigurationException(
                        "Config not found on classpath: " + resourcePath);
            }
            TrainingConfig config = YAML_MAPPER.readValue(in, TrainingConfig.class);
            validate(config);
            return config;
        } catch (IOException e) {
            throw new ConfigurationException(
                    "Failed to read config from classpath '" + resourcePath + "': " + e.getMessage(), e);
        }
    }

    // ------------------------------------------------------------------
    // Validation
    // ------------------------------------------------------------------

    private static void validate(TrainingConfig c) {
        require(c != null, "config is null (empty YAML?)");

        validateSpark(c.spark());
        validateInput(c.input());
        validateSplit(c.split());
        validateModel(c.model());
        validateEvaluation(c.evaluation());
        validateOutput(c.output());
    }

    private static void validateSpark(SparkConfig s) {
        require(s != null, "spark: section missing");
        requireNonBlank(s.appName(), "spark.appName");
        requireNonBlank(s.master(), "spark.master");
        require(s.shufflePartitions() > 0,
                "spark.shufflePartitions must be > 0 (got " + s.shufflePartitions() + ")");
        requireNonBlank(s.driverMemory(), "spark.driverMemory");
    }

    private static void validateInput(InputConfig i) {
        require(i != null, "input: section missing");
        requireNonBlank(i.parquetPath(), "input.parquetPath");
    }

    private static void validateSplit(SplitConfig s) {
        require(s != null, "split: section missing");
        require(s.trainFraction() > 0, "split.trainFraction must be > 0");
        require(s.validationFraction() >= 0, "split.validationFraction must be >= 0");
        require(s.testFraction() > 0, "split.testFraction must be > 0");
        double sum = s.trainFraction() + s.validationFraction() + s.testFraction();
        require(Math.abs(sum - 1.0) < 1e-6,
                "split fractions must sum to 1.0 (got " + sum + ")");
        require(s.cvFolds() >= 2, "split.cvFolds must be >= 2 (got " + s.cvFolds() + ")");
    }

    private static void validateModel(ModelConfig m) {
        require(m != null, "model: section missing");
        requireNonBlank(m.type(), "model.type");
        require("logistic_regression".equals(m.type()),
                "model.type must be 'logistic_regression' (got '" + m.type() + "')");
        require(m.maxIter() > 0, "model.maxIter must be > 0 (got " + m.maxIter() + ")");

        require(m.hyperparameters() != null, "model.hyperparameters: section missing");
        require(m.hyperparameters().regParam() != null
                        && !m.hyperparameters().regParam().isEmpty(),
                "model.hyperparameters.regParam must be a non-empty list");
        for (double r : m.hyperparameters().regParam()) {
            require(r >= 0,
                    "model.hyperparameters.regParam values must be >= 0 (got " + r + ")");
        }
    }

    private static void validateEvaluation(EvaluationConfig e) {
        require(e != null, "evaluation: section missing");
        require(e.calibrationBins() >= 2,
                "evaluation.calibrationBins must be >= 2 (got " + e.calibrationBins() + ")");
        // sliceBy is allowed to be empty (means: global metrics only)
    }

    private static void validateOutput(OutputConfig o) {
        require(o != null, "output: section missing");
        requireNonBlank(o.modelDir(), "output.modelDir");
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new ConfigurationException(message);
        }
    }

    private static void requireNonBlank(String value, String fieldName) {
        if (value == null || value.isBlank()) {
            throw new ConfigurationException(fieldName + " is required and must be non-blank");
        }
    }
}
