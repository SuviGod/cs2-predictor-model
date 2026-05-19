package com.cs2predictor.config;

/**
 * Thrown for any configuration-loading or validation failure.
 *
 * <p>Wraps file-not-found, YAML-parse, and semantic-validation errors so
 * {@code main()} can handle all config problems in one catch block.
 */
public class ConfigurationException extends RuntimeException {

    public ConfigurationException(String message) {
        super(message);
    }

    public ConfigurationException(String message, Throwable cause) {
        super(message, cause);
    }
}
