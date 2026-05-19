package com.cs2predictor.data;

import com.cs2predictor.config.FeatureColumns;
import org.apache.spark.sql.Column;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.functions;
import org.apache.spark.sql.types.DataType;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * Validates the Parquet snapshot DataFrame against the expected schema
 * (column presence, types, and absence of nulls).
 */
public final class SchemaValidator {

    private static final Logger LOG = LoggerFactory.getLogger(SchemaValidator.class);

    /**
     * Expected column → DataType mapping, in schema order.
     * Derived entirely from {@link FeatureColumns} and {@code PARQUET_SCHEMA.md}.
     */
    private static final Map<String, DataType> EXPECTED_TYPES = buildExpectedTypes();

    private SchemaValidator() {}

    /**
     * Asserts that {@code df} contains all 14 expected columns with correct types,
     * and that none of those columns contain nulls.
     *
     * @throws IllegalStateException if any check fails
     */
    public static void validate(Dataset<Row> df) {
        checkColumnsAndTypes(df.schema());
        checkNoNulls(df);
        LOG.info("Schema validation passed: all {} columns present with correct types and no nulls",
                EXPECTED_TYPES.size());
    }

    private static void checkColumnsAndTypes(StructType schema) {
        Map<String, DataType> actualTypes = Arrays.stream(schema.fields())
                .collect(Collectors.toMap(StructField::name, StructField::dataType));

        List<String> errors = new ArrayList<>();
        for (Map.Entry<String, DataType> entry : EXPECTED_TYPES.entrySet()) {
            String name = entry.getKey();
            DataType expected = entry.getValue();

            if (!actualTypes.containsKey(name)) {
                errors.add("Missing column: '" + name + "'");
                continue;
            }
            DataType actual = actualTypes.get(name);
            if (!actual.equals(expected)) {
                errors.add("Column '" + name + "': expected " + expected.simpleString()
                        + ", got " + actual.simpleString());
            }
        }

        if (!errors.isEmpty()) {
            throw new IllegalStateException("Schema validation failed:\n  " + String.join("\n  ", errors));
        }
    }

    /**
     * Single-pass null check across all expected columns.
     * Cheap with Parquet column statistics when data is null-free.
     */
    private static void checkNoNulls(Dataset<Row> df) {
        Column anyNull = EXPECTED_TYPES.keySet().stream()
                .map(name -> functions.col(name).isNull())
                .reduce(Column::or)
                .orElseThrow(() -> new IllegalStateException("No columns to check"));

        long rowsWithNulls = df.filter(anyNull).count();
        if (rowsWithNulls > 0) {
            throw new IllegalStateException(
                    "Found " + rowsWithNulls + " row(s) with null values in expected columns");
        }
    }

    private static Map<String, DataType> buildExpectedTypes() {
        Map<String, DataType> m = new LinkedHashMap<>();
        // Meta columns
        m.put(FeatureColumns.MATCH_ID,     DataTypes.StringType);
        m.put(FeatureColumns.ROUND_NUMBER, DataTypes.IntegerType);
        m.put(FeatureColumns.TICK,         DataTypes.LongType);
        // Feature columns (9 × INT32, 1 × FLOAT32)
        m.put(FeatureColumns.CT_ALIVE,                   DataTypes.IntegerType);
        m.put(FeatureColumns.T_ALIVE,                    DataTypes.IntegerType);
        m.put(FeatureColumns.CT_TOTAL_HP,                DataTypes.IntegerType);
        m.put(FeatureColumns.T_TOTAL_HP,                 DataTypes.IntegerType);
        m.put(FeatureColumns.T_ALIVE_KILLS_PREV3_SUM,    DataTypes.IntegerType);
        m.put(FeatureColumns.T_ALIVE_DAMAGE_PREV3_SUM,   DataTypes.IntegerType);
        m.put(FeatureColumns.CT_ALIVE_KILLS_PREV3_SUM,   DataTypes.IntegerType);
        m.put(FeatureColumns.CT_ALIVE_DAMAGE_PREV3_SUM,  DataTypes.IntegerType);
        m.put(FeatureColumns.BOMB_PLANTED,               DataTypes.IntegerType);
        m.put(FeatureColumns.REMAINING_TIME,             DataTypes.FloatType);
        // Label
        m.put(FeatureColumns.LABEL, DataTypes.IntegerType);
        return Collections.unmodifiableMap(m);
    }
}