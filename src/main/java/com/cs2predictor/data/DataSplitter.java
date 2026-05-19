package com.cs2predictor.data;

import com.cs2predictor.config.FeatureColumns;
import com.cs2predictor.config.SplitConfig;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Encoders;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.RowFactory;
import org.apache.spark.sql.functions;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.List;

/**
 * Match-grouped train/validation/test splitter.
 *
 * <p>Each {@code match_id} is deterministically assigned to exactly one partition
 * via {@link #hashToFraction}. This guarantees that all snapshots from the same
 * round stay together, preventing data leakage from near-duplicate snapshots
 * across splits.
 *
 * <p>The training set also receives a {@code cv_fold} column (0 to cvFolds − 1)
 * for use with Spark's {@code CrossValidator.setFoldCol}. Fold assignment uses
 * a bitwise-complemented seed so it is independent of the split assignment.
 */
public final class DataSplitter {

    private static final Logger LOG = LoggerFactory.getLogger(DataSplitter.class);

    private DataSplitter() {}

    /**
     * Splits {@code df} into train/validation/test sets by match_id and adds a
     * {@code cv_fold} column to the training set.
     */
    public static SplitDatasets split(Dataset<Row> df, SplitConfig config) {
        List<String> allMatchIds = df.select(FeatureColumns.MATCH_ID)
                .distinct()
                .as(Encoders.STRING())
                .collectAsList();

        List<String> trainIds = new ArrayList<>();
        List<String> valIds   = new ArrayList<>();
        List<String> testIds  = new ArrayList<>();

        double trainUpper = config.trainFraction();
        double valUpper   = trainUpper + config.validationFraction();

        for (String matchId : allMatchIds) {
            double frac = hashToFraction(matchId, config.seed());
            if (frac < trainUpper)     trainIds.add(matchId);
            else if (frac < valUpper)  valIds.add(matchId);
            else                       testIds.add(matchId);
        }

        LOG.info("Match assignment — train: {}, val: {}, test: {} (total: {})",
                trainIds.size(), valIds.size(), testIds.size(), allMatchIds.size());
        if (valIds.isEmpty()) {
            LOG.warn("Validation split is empty — dataset may be too small to distribute {} match(es) across splits. " +
                    "Smoke-test AUC will be skipped; full CV (Step 5) requires at least cvFolds={} matches in train.",
                    allMatchIds.size(), config.cvFolds());
        }
        if (testIds.isEmpty()) {
            LOG.warn("Test split is empty — all matches ended up in train or val.");
        }

        Dataset<Row> train = df.filter(functions.col(FeatureColumns.MATCH_ID).isin(trainIds.toArray()));
        Dataset<Row> val   = df.filter(functions.col(FeatureColumns.MATCH_ID).isin(valIds.toArray()));
        Dataset<Row> test  = df.filter(functions.col(FeatureColumns.MATCH_ID).isin(testIds.toArray()));

        Dataset<Row> trainWithFolds = attachFolds(train, trainIds, config);

        LOG.info("Row counts — train: {}, val: {}, test: {}",
                trainWithFolds.count(), val.count(), test.count());

        return new SplitDatasets(trainWithFolds, val, test);
    }

    /**
     * Maps {@code matchId} + {@code seed} to a value in {@code [0.0, 1.0)}.
     *
     * <p>Uses {@link String#hashCode()} (spec-defined, stable across JVM runs) as
     * input, then applies the splitmix64 finalizer to spread bits uniformly. The
     * raw string hash alone produces clustered output for sequential IDs like
     * {@code "match_0"}, {@code "match_1"}, … — the finalizer fixes this.
     */
    static double hashToFraction(String matchId, long seed) {
        long h = (long) matchId.hashCode() ^ (seed * 0x9e3779b97f4a7c15L);
        h ^= h >>> 30;
        h *= 0xbf58476d1ce4e5b9L;
        h ^= h >>> 27;
        h *= 0x94d049bb133111ebL;
        h ^= h >>> 31;
        return (h >>> 1) / (double) Long.MAX_VALUE;
    }

    /**
     * Joins a {@code cv_fold} column onto {@code train} by creating a small
     * (matchId → fold) DataFrame and broadcast-joining it.
     */
    private static Dataset<Row> attachFolds(
            Dataset<Row> train, List<String> trainIds, SplitConfig config) {

        List<Row> foldRows = new ArrayList<>(trainIds.size());
        for (String matchId : trainIds) {
            // Bitwise-complement of seed gives a completely different hash space
            // from the split assignment, so fold ↔ split assignments are independent.
            int fold = (int) (hashToFraction(matchId, ~config.seed()) * config.cvFolds());
            foldRows.add(RowFactory.create(matchId, fold));
        }

        StructType foldSchema = new StructType(new StructField[]{
                DataTypes.createStructField(FeatureColumns.MATCH_ID, DataTypes.StringType,  false),
                DataTypes.createStructField("cv_fold",               DataTypes.IntegerType, false)
        });

        Dataset<Row> foldDf = train.sparkSession().createDataFrame(foldRows, foldSchema);
        return train.join(foldDf, FeatureColumns.MATCH_ID);
    }
}