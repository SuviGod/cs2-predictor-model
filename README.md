# CS2 Predictor — Trainer

A Spark MLlib batch job that trains a Logistic Regression model to predict the
probability of a Counter-Terrorist round win in Counter-Strike 2, given a
per-tick snapshot of the round state.

## Stack

| Layer | Choice |
| --- | --- |
| Language | Java 17 |
| Build | Apache Maven |
| ML framework | Apache Spark 4.1.0 (MLlib, DataFrame API, Scala 2.13 binary) |
| Config | YAML via Jackson |
| Logging | log4j2 / SLF4J |
| Testing | JUnit 5 |

## Pipeline

The application runs the following steps end-to-end in a single batch job:

1. **Load** — reads the preprocessed snapshot Parquet
2. **Validate** — asserts all 14 expected columns are present with correct types and no nulls
3. **Split** — assigns each `match_id` to train / val / test using a deterministic hash (match-grouped; prevents leakage from near-duplicate snapshots)
4. **Train** — wraps the pipeline in a `CrossValidator` over a configurable `regParam` grid with match-grouped k-fold CV; selects the best model by average AUC
5. **Evaluate** — computes AUC, log loss, accuracy, F1, Brier score, ECE, reliability diagram, and per-slice breakdowns on the held-out test set
6. **Persist** — writes the model bundle to `output.modelDir`

---

## Prerequisites

| Requirement | Notes |
| --- | --- |
| JDK 17 | Tested with BellSoft Liberica JDK 21; 17+ required |
| Maven 3.9+ | |
| `HADOOP_HOME` (Windows only) | Set to a directory containing `bin\winutils.exe` for Hadoop 3.4.x; add `%HADOOP_HOME%\bin` to `PATH` |
| Preprocessed snapshot Parquet | Produced by the Python preprocessing pipeline. Default path in config: `./data/cs2/snapshots` |

The Parquet must match the schema in `PARQUET_SCHEMA.md` (14 columns: 3 meta +
10 features + 1 label). The validator will fail loudly with a descriptive
message if it does not.

---

## Build

```bash
mvn clean compile
```

To build a self-contained fat-JAR:

```bash
mvn clean package
```

---

## Run

### From Maven (development)

```bash
# Uses ./config/training-config.yaml by default
mvn compile exec:exec

# Point at a different config file
mvn compile exec:exec -Dexec.args="./config/training-config.yaml"
mvn compile exec:exec -Dexec.args="/absolute/path/to/my-config.yaml"
```

### From the shaded JAR

```bash
java \
  -Xmx8g \
  --add-opens=java.base/java.lang=ALL-UNNAMED \
  --add-opens=java.base/java.lang.invoke=ALL-UNNAMED \
  --add-opens=java.base/java.lang.reflect=ALL-UNNAMED \
  --add-opens=java.base/java.io=ALL-UNNAMED \
  --add-opens=java.base/java.net=ALL-UNNAMED \
  --add-opens=java.base/java.nio=ALL-UNNAMED \
  --add-opens=java.base/java.util=ALL-UNNAMED \
  --add-opens=java.base/java.util.concurrent=ALL-UNNAMED \
  --add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED \
  --add-opens=java.base/sun.nio.ch=ALL-UNNAMED \
  --add-opens=java.base/sun.nio.cs=ALL-UNNAMED \
  --add-opens=java.base/sun.security.action=ALL-UNNAMED \
  --add-opens=java.base/sun.util.calendar=ALL-UNNAMED \
  -jar target/cs2-predictor-0.1.0-SNAPSHOT.jar \
  ./config/training-config.yaml
```

> **`-Xmx8g` is required** in local mode. `spark.driverMemory` in the config
> is ignored when running locally — the JVM heap is fixed at process start.

### Tests

```bash
mvn test
```

---

## Configuration

All parameters live in `./config/training-config.yaml`. Key sections:

### `spark`

```yaml
spark:
  appName: "cs2-predictor-trainer"
  master: "local[14]"        # local[N]: leave 1-2 threads free for OS overhead
  shufflePartitions: 32      # ~2× physical core count
  driverMemory: "8g"         # informational in local mode; set -Xmx instead
```

### `input`

```yaml
input:
  parquetPath: "./data/cs2/snapshots"   # file or directory of Parquet files
```

### `split`

```yaml
split:
  trainFraction: 0.70
  validationFraction: 0.15
  testFraction: 0.15
  seed: 42        # change to re-randomise the match assignment
  cvFolds: 5      # k-fold CV inside the training set; requires ≥ cvFolds matches in train
```

Fractions must sum to `1.0`. Splitting is always by `match_id` — never by
row — so all snapshots of a given match stay together.

> **Minimum dataset size:** `cvFolds` distinct matches must land in the training
> split. With the default `cvFolds: 5` and a 70/15/15 split, you need at least
> ~8 matches total. For small test datasets, lower `cvFolds` to `2`.

### `model`

```yaml
model:
  type: "logistic_regression"
  maxIter: 100
  hyperparameters:
    regParam: [0.0, 0.001, 0.01, 0.1, 1.0]   # L2 strengths to grid-search
```

`elasticNetParam` is pinned to `0.0` (pure L2) and not exposed in config.
The best `regParam` is selected by highest average CV AUC across all folds.

### `evaluation`

```yaml
evaluation:
  calibrationBins: 10       # bins for ECE and reliability diagram
  sliceBy:                  # per-slice Brier + AUC breakdowns; empty list = global only
    - bomb_planted
    - alive_diff_bucket
    - remaining_time_tertile
  writeReferencePredictions: true   # write test-set predictions Parquet sidecar
```

### `output`

```yaml
output:
  modelDir: "./models/cs2-predictor"
  overwriteExisting: false   # set true to re-run and overwrite an existing model
```

Unknown keys in the YAML cause a hard failure at startup so typos surface
immediately.

---

## Output artifacts

A successful run produces the following files under `output.modelDir`:

```
models/cs2-predictor/
├── pipeline-model/           # Spark PipelineModel — load this in the inference app
├── metrics.json              # AUC, log loss, Brier, ECE, reliability bins, sliced metrics
├── reference-predictions/    # Parquet with test-set predictions (if enabled)
├── config.snapshot.yaml      # exact config used in this run (reproducibility)
└── model-metadata.json       # timestamp, Spark version, row counts, best regParam, global AUC
```

The `pipeline-model/` directory is the deployment artifact. The future Spark
Streaming inference app loads it once at startup via `PipelineModel.load(path)`
and applies it to streaming DataFrames via `.transform()`.

---

## Expected log output

A successful run produces log lines similar to:

```
INFO  Cs2TrainerApplication - === CS2 Predictor Trainer (Step 7: persistence) ===
INFO  SparkSessionFactory    - SparkSession ready (Spark 4.1.0, master=local[14])
INFO  SnapshotLoader         - Loaded 1234567 rows from ./data/cs2/snapshots
INFO  SchemaValidator        - Schema validation passed: all 14 columns present with correct types and no nulls
INFO  DataSplitter           - Match assignment — train: 245, val: 52, test: 52 (total: 349)
INFO  ModelTrainer           - Starting 5-fold CV over 5 regParam values: [0.0, 0.001, 0.01, 0.1, 1.0]
INFO  ModelTrainer           - Best regParam = 0.01 (avg CV AUC = 0.8421)
INFO  ClassificationEvaluator - Classification — AUC=0.8504, logLoss=0.3812, accuracy=0.7743, F1=0.7701
INFO  CalibrationEvaluator   - Calibration — Brier=0.1623, ECE=0.0214
INFO  EvaluationReporter     -
      ╔══════════════════════════════════╗
      ║      Evaluation Summary          ║
      ╠══════════════════════════════════╣
      ║  AUC      = 0.8504               ║
      ║  Log Loss = 0.3812               ║
      ║  Accuracy = 0.7743               ║
      ║  F1       = 0.7701               ║
      ║  Brier    = 0.1623               ║
      ║  ECE      = 0.0214               ║
      ╚══════════════════════════════════╝
INFO  ModelArtifactWriter    - All model artifacts written to: ./models/cs2-predictor
INFO  Cs2TrainerApplication  - Step 7 (persistence) completed successfully.
```

---

## Project layout

```
cs2-predictor/
├── pom.xml
├── README.md
├── PARQUET_SCHEMA.md                         # input data schema reference
├── CLAUDE.md                                 # developer context (architecture, progress)
├── config/
│   └── training-config.yaml
└── src/
    ├── main/java/com/cs2predictor/
    │   ├── Cs2TrainerApplication.java        # entry point
    │   ├── config/                           # YAML config records + loader
    │   │   ├── TrainingConfig.java
    │   │   ├── SparkConfig.java
    │   │   ├── InputConfig.java
    │   │   ├── SplitConfig.java
    │   │   ├── ModelConfig.java
    │   │   ├── HyperparametersConfig.java
    │   │   ├── EvaluationConfig.java
    │   │   ├── OutputConfig.java
    │   │   ├── ConfigLoader.java
    │   │   ├── ConfigurationException.java
    │   │   └── FeatureColumns.java           # single source of truth for column names
    │   ├── spark/
    │   │   └── SparkSessionFactory.java
    │   ├── data/
    │   │   ├── SnapshotLoader.java           # reads Parquet
    │   │   ├── SchemaValidator.java          # asserts schema + no nulls
    │   │   ├── DataSplitter.java             # match-grouped train/val/test split + cv_fold
    │   │   └── SplitDatasets.java            # result record
    │   ├── pipeline/
    │   │   └── TrainingPipelineBuilder.java  # VectorAssembler → StandardScaler → LogReg
    │   ├── training/
    │   │   ├── HyperparameterGrid.java       # builds regParam ParamMap grid
    │   │   └── ModelTrainer.java             # CrossValidator wrapper + logging
    │   ├── evaluation/
    │   │   ├── ClassificationEvaluator.java  # AUC, log loss, accuracy, F1
    │   │   ├── CalibrationEvaluator.java     # Brier, ECE, reliability, slices
    │   │   ├── EvaluationReporter.java       # formats + assembles metrics map
    │   │   └── ReferencePredictionsWriter.java  # optional test-set predictions Parquet
    │   └── persistence/
    │       └── ModelArtifactWriter.java      # writes all output artifacts
    └── test/java/com/cs2predictor/
        └── data/
            └── DataSplitterTest.java
```
