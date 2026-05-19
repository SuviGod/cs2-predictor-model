package com.cs2predictor.data;

import com.cs2predictor.config.SplitConfig;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Encoders;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.RowFactory;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructType;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

class DataSplitterTest {

    private static SparkSession spark;

    @BeforeAll
    static void setupSpark() {
        spark = SparkSession.builder()
                .master("local[1]")
                .appName("DataSplitterTest")
                .config("spark.sql.shuffle.partitions", "2")
                .config("spark.ui.enabled", "false")
                .getOrCreate();
    }

    @AfterAll
    static void teardownSpark() throws Exception {
        if (spark != null) {
            spark.close();
        }
    }

    /** Creates a DataFrame with only a match_id column; one row per match. */
    private static Dataset<Row> matchDf(int matchCount) {
        StructType schema = new StructType().add("match_id", DataTypes.StringType, false);
        List<Row> rows = new ArrayList<>(matchCount);
        for (int i = 0; i < matchCount; i++) {
            rows.add(RowFactory.create("match_" + i));
        }
        return spark.createDataFrame(rows, schema);
    }

    @Test
    void noMatchIdAppearsInMoreThanOneSplit() {
        Dataset<Row> df = matchDf(120);
        SplitConfig config = new SplitConfig(0.7, 0.15, 0.15, 42L, 5);

        SplitDatasets splits = DataSplitter.split(df, config);

        Set<String> trainIds = collectMatchIds(splits.train());
        Set<String> valIds   = collectMatchIds(splits.val());
        Set<String> testIds  = collectMatchIds(splits.test());

        assertTrue(intersects(trainIds, valIds).isEmpty(),  "train/val overlap");
        assertTrue(intersects(trainIds, testIds).isEmpty(), "train/test overlap");
        assertTrue(intersects(valIds,   testIds).isEmpty(), "val/test overlap");

        // Every match should appear in exactly one split
        int total = trainIds.size() + valIds.size() + testIds.size();
        assertEquals(120, total, "Not all matches are accounted for");
    }

    @Test
    void splitFractionsAreWithinFivePercentTolerance() {
        Dataset<Row> df = matchDf(200);
        SplitConfig config = new SplitConfig(0.7, 0.15, 0.15, 99L, 5);

        SplitDatasets splits = DataSplitter.split(df, config);

        int trainCount = (int) splits.train().select("match_id").distinct().count();
        int valCount   = (int) splits.val().select("match_id").distinct().count();
        int testCount  = (int) splits.test().select("match_id").distinct().count();
        double total   = trainCount + valCount + testCount;

        double tolerance = 0.05;
        assertEquals(0.70, trainCount / total, tolerance, "train fraction out of tolerance");
        assertEquals(0.15, valCount   / total, tolerance, "val fraction out of tolerance");
        assertEquals(0.15, testCount  / total, tolerance, "test fraction out of tolerance");
    }

    @Test
    void sameSeedProducesIdenticalSplits() {
        Dataset<Row> df = matchDf(100);
        SplitConfig config = new SplitConfig(0.7, 0.15, 0.15, 42L, 5);

        SplitDatasets first  = DataSplitter.split(df, config);
        SplitDatasets second = DataSplitter.split(df, config);

        assertEquals(collectMatchIds(first.train()), collectMatchIds(second.train()), "train mismatch");
        assertEquals(collectMatchIds(first.val()),   collectMatchIds(second.val()),   "val mismatch");
        assertEquals(collectMatchIds(first.test()),  collectMatchIds(second.test()),  "test mismatch");
    }

    @Test
    void cvFoldsAreAssignedToAllTrainMatchesInRange() {
        Dataset<Row> df = matchDf(100);
        SplitConfig config = new SplitConfig(0.7, 0.15, 0.15, 7L, 5);

        SplitDatasets splits = DataSplitter.split(df, config);

        // Every training row must have a cv_fold in [0, cvFolds)
        long outOfRange = splits.train()
                .filter(org.apache.spark.sql.functions.col("cv_fold").lt(0)
                        .or(org.apache.spark.sql.functions.col("cv_fold").geq(config.cvFolds())))
                .count();
        assertEquals(0, outOfRange, "cv_fold values out of range [0, cvFolds)");

        // Every training match must have exactly one fold assigned
        long distinctFoldAssignments = splits.train()
                .select("match_id", "cv_fold")
                .distinct()
                .groupBy("match_id")
                .count()
                .filter(org.apache.spark.sql.functions.col("count").notEqual(1))
                .count();
        assertEquals(0, distinctFoldAssignments, "Some matches have more than one cv_fold assigned");
    }

    private static Set<String> collectMatchIds(Dataset<Row> df) {
        return df.select("match_id").distinct()
                .as(Encoders.STRING())
                .collectAsList()
                .stream()
                .collect(Collectors.toSet());
    }

    private static Set<String> intersects(Set<String> a, Set<String> b) {
        return a.stream().filter(b::contains).collect(Collectors.toSet());
    }
}