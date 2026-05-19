# CS2 Round Outcome Predictor — Development Context

> **Purpose of this file:** complete, self-contained context for the
> `cs2-predictor` training application. This file is the source of truth for
> what we are building, why we are building it this way, what is done, and
> what remains. Read this before making any change to the codebase.

---

## 1. Problem statement

We are building a machine-learning system that predicts the **probability of
a Counter-Terrorist team winning a round** in Counter-Strike 2 (CS2), in
real-time, given the current state of the round.

The system has three components:

1. **Preprocessing pipeline** (Python, COMPLETE — separate repo).
   Reads CS2 demo files (`.dem`) via the `awpy` library and produces snapshot-
   level Parquet files (one row per tick sampled every ~2 seconds of live
   action). See `PARQUET_SCHEMA.md` for the full schema.
2. **Training application** (Java + Spark MLlib — THIS REPO, IN PROGRESS).
   Reads the preprocessed Parquet, trains a model with calibrated
   probabilities, saves a deployment-ready model artifact.
3. **Real-time inference application** (Spark Structured Streaming — FUTURE,
   not yet started). Loads the trained `PipelineModel`, receives game state
   from a streaming source, outputs CT win probability continuously.

**Key requirement: calibrated probabilities, not just classification labels.**
A prediction of "73% CT win" must mean that across many such predictions, CT
actually wins ~73% of the time. This shapes every modeling decision below.

---

## 2. Technology stack

### Decided

| Layer | Choice                                                       |
| --- |--------------------------------------------------------------|
| Language | Java 17                                                      |
| Build | Apache Maven                                                 |
| ML framework | Apache Spark 4.1.0 (MLlib, DataFrame API), Scala 2.13 binary |
| Config | YAML via Jackson (`jackson-dataformat-yaml` 2.20.0)          |
| Logging | log4j2 (Spark's native logger); SLF4J API in our code        |
| Testing | JUnit 5                                                      |

### Deliberately rejected

- **Spring Boot.** This is a batch job, not a service. Spring brings classpath
  conflicts with Spark (Jackson, Netty, logging) and startup overhead with
  zero benefit when there are only ~10 components to wire. *May* be revisited
  for the future inference service if it needs HTTP endpoints.
- **Logback.** AvoiF4J binding conflicts with Spark's
  bundled log4j2. We still write `LoggerFactory.getLogger(...)` in our code
  via the SLF4J API; only the underlying binding differs.
- **GPU acceleration.** Spark MLlib is CPU-only. The development workstation
  GPU (RX 9070 XT) is not used.

### Hardware target (local development)

AMD Ryzen 7 5700X (8 cores, 16 threads). Spark is configured for `local[14]`
to leave 2 threads for OS / driver overhead. `spark.sql.shuffle.partitions =
32` (~2× core count). JVM heap is set externally with `-Xmx8g` because
`spark.driver.memory` is ignored in local mode.

---

## 3. Model choice: Logistic Regression (single classifier)

Logistic Regression with **pure L2 regularization** (`elasticNetParam = 0.0`).
Rationale:

- **Natively calibrated.** LogReg outputs are true probabilities by
  construction (sigmoid of a linear combination). No separate calibration
  stage needed.
- **Sub-millisecond inference.** One dot product plus a sigmoid. Critical for
  the future streaming path.
- **Fits the feature shape.** Our features (alive counts, HP, recent form,
  bomb state, remaining time) have largely monotonic, near-linear
  relationships with win probability. LogReg captures this efficiently.
- **Interpretable.** Trained coefficients reveal feature importance directly.

Pure L2 (`elasticNetParam = 0.0` pinned, not exposed in config) keeps the
hyperparameter grid 1-dimensional (`regParam` only), halving CV runtime.

**Fallback** if LogReg metrics turn out inadequate: GBT classifier with
Platt scaling on top for calibration. Not implemented yet; only worth
escalating to if Brier / ECE on the test set is meaningfully worse than
expected.

---

## 4. Input data schema

The preprocessing pipeline produces a Parquet file (or directory of files)
with one row per `(match_id, round_number, tick)` snapshot. Full schema in
`PARQUET_SCHEMA.md`. Summary:

### Meta columns (3)

| Column | Type | Description |
| --- | --- | --- |
| `match_id` | STRING | Unique match identifier. **Used for train/val/test split grouping.** |
| `round_number` | INT32 | Original round number; gaps possible from filtered warmup |
| `tick` | INT64 | Game tick of the snapshot |

### Feature columns (10)

| Column | Type | Description |
| --- | --- | --- |
| `ct_alive` | INT32 | Alive CT players, 0–5 |
| `t_alive` | INT32 | Alive T players, 0–5 |
| `ct_total_hp` | INT32 | Total HP across living CT players, 0–500 |
| `t_total_hp` | INT32 | Total HP across living T players, 0–500 |
| `t_alive_kills_prev3_sum` | INT32 | Sum of kills by currently-alive T players across previous 3 rounds (player-centric; ignores side switches) |
| `t_alive_damage_prev3_sum` | INT32 | Same for damage |
| `ct_alive_kills_prev3_sum` | INT32 | Same for currently-alive CT players |
| `ct_alive_damage_prev3_sum` | INT32 | Same for damage |
| `bomb_planted` | INT32 | 0/1; once 1, stays 1 for the rest of the round |
| `remaining_time` | FLOAT32 | Seconds until timer resolution. Pre-plant: 115s round timer. Post-plant: 40s bomb fuse. |

### Label (1)

| Column | Type | Description |
| --- | --- | --- |
| `ct_won` | INT32 | 0/1. Constant within `(match_id, round_number)`. |

### Guarantees (from the preprocessing side)

- No nulls in any column.
- Snapshots are sampled at consistent ~2-second intervals within each round's
  live phase (`freeze_end ≤ tick ≤ end`).
- Warmup, restart, and incomplete rounds are filtered out.
- Alive counts always in `[0, 5]`.
- `ct_won` is constant within `(match_id, round_number)`.

---

## 5. Architecture

Single-shot batch job: **load → validate → split → train → evaluate → persist → exit.**

### Module layout (target)

```
cs2-predictor/
├── pom.xml
├── README.md
├── CLAUDE.md                                # this file
├── config/
│   └── training-config.yaml                 # default config
├── src/main/
│   ├── java/com/cs2predictor/
│   │   ├── Cs2TrainerApplication.java       # main entry point
│   │   ├── config/                          # ✅ DONE
│   │   │   ├── TrainingConfig.java          # root record
│   │   │   ├── SparkConfig.java
│   │   │   ├── InputConfig.java
│   │   │   ├── SplitConfig.java
│   │   │   ├── ModelConfig.java
│   │   │   ├── HyperparametersConfig.java
│   │   │   ├── EvaluationConfig.java
│   │   │   ├── OutputConfig.java
│   │   │   ├── ConfigLoader.java
│   │   │   ├── ConfigurationException.java
│   │   │   └── FeatureColumns.java          # column-name constants
│   │   ├── spark/                           # ✅ DONE
│   │   │   └── SparkSessionFactory.java
│   │   ├── data/                            # ✅ DONE
│   │   │   ├── SnapshotLoader.java
│   │   │   ├── SchemaValidator.java
│   │   │   ├── DataSplitter.java
│   │   │   └── SplitDatasets.java           # result record for the three splits
│   │   ├── pipeline/                        # ✅ DONE
│   │   │   └── TrainingPipelineBuilder.java
│   │   ├── training/                        # ✅ DONE
│   │   │   ├── HyperparameterGrid.java
│   │   │   └── ModelTrainer.java
│   │   ├── evaluation/                      # ✅ DONE
│   │   │   ├── ClassificationEvaluator.java
│   │   │   ├── CalibrationEvaluator.java
│   │   │   ├── EvaluationReporter.java
│   │   │   └── ReferencePredictionsWriter.java
│   │   └── persistence/                     # ✅ DONE
│   │       └── ModelArtifactWriter.java
│   └── resources/
│       └── log4j2.properties
└── src/test/java/com/cs2predictor/
    └── data/
        └── DataSplitterTest.java            # ✅ DONE
```

### Training pipeline (Spark ML stages, in order)

1. `VectorAssembler` — combines the 10 feature columns into a `features` vector.
2. `StandardScaler` — standardizes features (essential for LogReg convergence
   with regularization).
3. `LogisticRegression` — `labelCol = "ct_won"`,
   `featuresCol = "scaled_features"`, `probabilityCol = "probability"`,
   `elasticNetParam = 0.0` (pinned).

Wrapped in `CrossValidator` with `BinaryClassificationEvaluator` (AUC) and a
1-D grid over `regParam`. **Match-grouped folds** via `setFoldCol("cv_fold")`.

### Output artifact layout

```
models/cs2-predictor/
├── pipeline-model/                # Spark PipelineModel.save() — load in streaming app
├── metrics.json                   # AUC, log loss, Brier, ECE, sliced metrics
├── reference-predictions/         # Parquet with test-set predictions
├── config.snapshot.yaml           # exact config used (reproducibility)
└── model-metadata.json            # timestamp, row counts, best hyperparameters
```

The `PipelineModel` is the deployment artifact. The future Spark Streaming
app loads it once at startup (`PipelineModel.load(path)`) and applies it to
streaming DataFrames via `.transform()`.

---

## 6. Implementation progress

### ✅ Step 1: Spark bootstrap (DONE)

Smallest runnable program: boot Spark, load the Parquet, print schema and
row/match/round counts, shut down. Confirms build and Spark runtime work
end-to-end.

**Files in this step:** `pom.xml`, `Cs2TrainerApplication.java`,
`spark/SparkSessionFactory.java`, `resources/log4j2.properties`, `.gitignore`,
`README.md`.

### ✅ Step 2: YAML configuration (DONE)

All previously-hardcoded values moved to YAML. Validation runs at startup with
`FAIL_ON_UNKNOWN_PROPERTIES = true` so typos fail loud. The full YAML schema
is defined now even though some sections (`model`, `evaluation`, `output`)
aren't consumed at runtime yet — the config layer is "done" so subsequent
steps only consume from it.

**Files added in this step:** all of `config/` plus `config/training-config.yaml`.

### ✅ Step 3: Schema validation & data splitting (DONE)

**Files added in this step:**

- `data/SnapshotLoader.java` — thin wrapper around `spark.read().parquet()`;
  logs row count via `df.count()`.
- `data/SchemaValidator.java` — checks all 14 expected columns exist with
  correct types (built from `FeatureColumns`); single-pass null check across
  all columns via a combined `OR` filter (cheap with Parquet column stats);
  throws `IllegalStateException` with a descriptive message on any failure.
- `data/DataSplitter.java` — match-grouped split using `String.hashCode()` on
  `matchId + "|" + seed`, normalized to `[0.0, 1.0)`; assigns each match to
  train/val/test via threshold comparison; adds `cv_fold` (0 to `cvFolds−1`)
  to the training set using a separate hash salt (`"|cv|"`) so fold assignment
  is independent of the split; uses `isin()` for filtering and a small
  broadcast join for the fold column.
- `data/SplitDatasets.java` — record holding the three split `Dataset<Row>`
  instances (`train`, `val`, `test`).
- `Cs2TrainerApplication.java` updated to call `SnapshotLoader.load` →
  `SchemaValidator.validate` → `DataSplitter.split`.
- `test/.../data/DataSplitterTest.java` — 4 JUnit 5 tests: (a) no match_id in
  more than one split, (b) fractions within 5% of configured values, (c)
  identical splits on re-run with same seed, (d) cv_fold values in `[0, cvFolds)`.

### ✅ Step 4: Training pipeline construction (DONE)

**Files added in this step:**

- `pipeline/TrainingPipelineBuilder.java` — static method
  `Pipeline build(ModelConfig modelConfig)`. Builds three stages:
  `VectorAssembler` (10 features → `features`) → `StandardScaler`
  (`features` → `scaled_features`, with mean and std) → `LogisticRegression`
  (`elasticNetParam = 0.0` pinned to pure L2; `regParam` left at Spark default
  for the caller or CV grid to override). Stage indices: 0 = assembler,
  1 = scaler, 2 = lr.
- `Cs2TrainerApplication.java` updated with a smoke-test: fits the pipeline
  once on `splits.train()` with the first configured `regParam`, evaluates
  AUC on `splits.val()`, logs the result, and discards the model.

### ✅ Step 5: Cross-validation & hyperparameter search (DONE)

**Files added in this step:**

- `training/HyperparameterGrid.java` — static method
  `ParamMap[] build(LogisticRegression lr, HyperparametersConfig hp)`.
  Converts `hp.regParam()` to a `double[]` and builds a 1-D
  `ParamGridBuilder` grid over `lr.regParam()`. One entry per configured
  value.

- `training/ModelTrainer.java` — static method
  `CrossValidatorModel train(Pipeline pipeline, Dataset<Row> trainWithFolds, TrainingConfig config)`.
  Casts `pipeline.getStages()[2]` to `LogisticRegression`, builds the grid
  via `HyperparameterGrid`, wraps in `CrossValidator` with
  `setFoldCol("cv_fold")` (match-grouped, column from `DataSplitter`),
  `setNumFolds(cvFolds)`, `setSeed(seed)`, `setParallelism(1)`. Logs the
  per-`regParam` avg CV AUC table and the chosen best `regParam` (extracted
  via `(PipelineModel) cvModel.bestModel()` → `stages()[2]` →
  `LogisticRegressionModel.getRegParam()`). Returns `CrossValidatorModel`.

- `Cs2TrainerApplication.java` updated: smoke-test replaced by
  `ModelTrainer.train()`; after CV, evaluates best model AUC on
  `splits.val()` (with an empty-split guard) and logs it.

### ✅ Step 6: Evaluation (DONE)

**Files added in this step:**

- `evaluation/ClassificationEvaluator.java` — static method
  `Metrics evaluate(Dataset<Row> predictions)`. Extracts `prob_ct_win` via
  `vector_to_array(probability)[1]`. Computes AUC
  (`BinaryClassificationEvaluator`), log loss (DataFrame aggregation with
  probability clipped to `[1e-15, 1-1e-15]`), accuracy and F1
  (`MulticlassClassificationEvaluator`). Returns inner record `Metrics`.

- `evaluation/CalibrationEvaluator.java` — static method
  `Metrics evaluate(Dataset<Row> predictions, EvaluationConfig config)`.
  Computes Brier score (`mean(pow(prob - label, 2))`), ECE and reliability
  table (equal-width bins, weighted gap), and sliced metrics per dimension
  in `config.sliceBy()`. Slice derivations: `bomb_planted` — direct column;
  `alive_diff_bucket` — `signum(ct_alive - t_alive)`; `remaining_time_tertile`
  — `ntile(3) over (order by remaining_time)`. Returns inner records `Metrics`
  and `ReliabilityBin`.

- `evaluation/ReferencePredictionsWriter.java` — static method
  `maybeWrite(Dataset<Row> predictions, TrainingConfig config)`. Writes 10
  selected columns to `<modelDir>/reference-predictions/` as Snappy Parquet
  when `evaluation.writeReferencePredictions = true`. Respects
  `output.overwriteExisting`.

- `evaluation/EvaluationReporter.java` — static method
  `Map<String, Object> report(ClassificationEvaluator.Metrics, CalibrationEvaluator.Metrics)`.
  Logs a compact box-formatted summary table, then returns a structured
  `LinkedHashMap` matching the `metrics.json` schema (global metrics,
  reliability bins, slices). File writing is Step 7's responsibility.

- `Cs2TrainerApplication.java` updated: runs evaluation on `splits.test()`,
  calling all four evaluators in sequence; `metricsJson` is retained for
  Step 7's persistence call.

### ✅ Step 7: Persistence (DONE)

**Files added in this step:**

- `persistence/ModelArtifactWriter.java` — static method
  `write(CrossValidatorModel, TrainingConfig, Map<String,Object> metricsJson,
  long trainRows, long valRows, long testRows, SparkSession)`.
  Guards against clobbering a non-empty directory when
  `output.overwriteExisting=false` (throws `IllegalStateException`). Then:
  - Saves `((PipelineModel) cvModel.bestModel())` to `<modelDir>/pipeline-model/`
    using `.write().overwrite().save(...)` when overwrite is enabled, plain
    `.save(...)` otherwise.
  - Serializes the `metricsJson` map to `<modelDir>/metrics.json` via Jackson
    JSON (`ObjectMapper` with `INDENT_OUTPUT`).
  - Re-serializes `TrainingConfig` to `<modelDir>/config.snapshot.yaml` via
    `ObjectMapper(new YAMLFactory())` for reproducibility.
  - Writes `<modelDir>/model-metadata.json` containing `timestamp`,
    `sparkVersion`, `trainRows`, `valRows`, `testRows`, `bestRegParam` (from
    `LogisticRegressionModel.getRegParam()`), and `globalAuc` (extracted from
    `metricsJson["global"]["auc"]`; `NaN` if evaluation was skipped).

- `Cs2TrainerApplication.java` updated: `metricsJson` hoisted to outer scope
  (initialized to `Map.of()` so the write call is always reachable even when
  the test split is empty). Row counts computed after evaluation via
  `splits.train/val/test().count()`. `ModelArtifactWriter.write(...)` called
  as the final step before shutdown.

---

## 7. Configuration reference

Full schema with inline comments lives in `config/training-config.yaml`.
Quick reference:

| Key | Purpose / constraint |
| --- | --- |
| `spark.appName` | Spark application name |
| `spark.master` | `local[N]` for local; `spark://...` / `yarn` for cluster |
| `spark.shufflePartitions` | `spark.sql.shuffle.partitions` (int, >0) |
| `spark.driverMemory` | Informational in local mode; functional on `spark-submit` |
| `input.parquetPath` | Input snapshot Parquet path (file or directory) |
| `split.trainFraction` / `validationFraction` / `testFraction` | Must sum to 1.0 ± 1e-6 |
| `split.seed` | RNG seed for deterministic match-grouped splits |
| `split.cvFolds` | k-fold CV inside training set (≥ 2) |
| `model.type` | Currently only `logistic_regression` (validated) |
| `model.maxIter` | LogReg iteration cap (>0) |
| `model.hyperparameters.regParam` | List of L2 strengths (each ≥ 0, non-empty) |
| `evaluation.calibrationBins` | Bins for ECE / reliability (≥ 2) |
| `evaluation.sliceBy` | List of slice dimensions; empty = global only |
| `evaluation.writeReferencePredictions` | Toggle reference predictions Parquet |
| `output.modelDir` | Output directory for the model bundle |
| `output.overwriteExisting` | Allow clobbering an existing non-empty model dir |

---

## 8. Constraints and gotchas

These trip people up regularly. Internalize before extending the code.

### Java 17 module flags
Spark on Java 17+ requires several `--add-opens=...=ALL-UNNAMED` flags. They
are wired into:
- `maven-surefire-plugin` `<argLine>` (for tests)
- `exec-maven-plugin` `<arguments>` (for `mvn exec:exec`)
- The README's `java -jar` example

Use `mvn exec:exec` not `mvn exec:java` — the latter runs in Maven's JVM
where these flags don't apply.

### Maven shade plugin essentials
The fat-JAR build relies on:
- `ServicesResourceTransformer` to merge `META-INF/services/*` files (Spark
  uses these for `DataSource` discovery — without merging, Parquet reads
  break).
- Exclusions for signed-jar metadata (`META-INF/*.SF`, `*.DSA`, `*.RSA`) to
  avoid "Invalid signature" errors.
- Exclusion of `module-info.class` to avoid module-path conflicts.

Do not remove these from `pom.xml`.

### Jackson version compatibility
Pinned to 2.18.2. Spark 4.1 ships its own Jackson (likely 2.18–2.20). If you
ever see `NoSuchMethodError` / `IncompatibleClassChangeError` mentioning
`com.fasterxml.jackson` at runtime: run
`mvn dependency:tree | grep jackson`, then align our `jackson.version`
property to Spark's bundled version.

### `spark.driver.memory` is useless in local mode
The JVM heap is fixed at process start. To actually raise the heap, change
`-Xmx` in `exec-maven-plugin` `<argument>-Xmx8g</argument>` (or your `java
-jar` command). `SparkSessionFactory` emits a WARN about this in local mode.

### Match-grouped split is mandatory
Never use `Dataset.randomSplit` on the snapshot data. Multiple snapshots come
from the same round, and consecutive snapshots are near-duplicates. Random
row splits would let the model memorize specific rounds and inflate test
metrics dramatically. Always split by `match_id`.

The CV folds inside the training set must also be match-grouped. Spark's
`CrossValidator` supports this since 3.1 via `.setFoldCol("cv_fold")` — use
that, not a hand-rolled CV loop.

### Extracting CT win probability from `probability`
The `probability` column is a `Vector` with 2 elements (binary classification):
`[P(ct_won=0), P(ct_won=1)]`. CT win probability is the **second** element.

In SQL: `vector_to_array("probability")[1]`. In a UDF: `(Vector v) -> v.apply(1)`.

### Calibration metrics are not in MLlib
Brier score and ECE are not built-in evaluators. Compute them with plain
DataFrame aggregations (see Step 6 details above). Do not subclass
`Evaluator` for them — it's pointless ceremony.

### `FeatureColumns` is the single source of truth
Every component that names a column reads from `FeatureColumns`. Don't
hardcode strings like `"ct_alive"` elsewhere. If the preprocessing pipeline
renames a column, only `FeatureColumns` should change.

### Future inference path (informs trainer design)
The trained `PipelineModel` will be loaded in a Spark Structured Streaming
app via `PipelineModel.load(path)`. The streaming source must produce rows
matching the snapshot schema. Computing **prev3 features in streaming is
non-trivial** — it requires `flatMapGroupsWithState` for per-player rolling
kill/damage state across rounds.

Implication: **if a feature is too hard to compute in real-time, it shouldn't
be in the trainer either.** When considering future feature additions, check
the streaming feasibility first. Currently all 10 features are reproducible
in streaming (assuming the streaming source supplies per-round event data).

---

## 9. Running the application

### Maven workflow (development)

```bash
mvn clean compile
mvn compile exec:exec                                          # uses ./config/training-config.yaml
mvn compile exec:exec -Dexec.args="./config/my-config.yaml"
```

### Packaged JAR

```bash
mvn clean package
java -Xmx8g \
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

### Tests

```bash
mvn test
```

---

## 10. Working style and conventions

When extending the codebase:

- **Records** for immutable data (configs, result holders); **classes** for
  behavior.
- **SLF4J** via `org.slf4j.LoggerFactory.getLogger(...)` everywhere. Never
  `System.out.println`.
- **Static utility methods** on package-private factories where DI isn't
  needed; constructor injection otherwise. No frameworks for wiring.
- **Validate inputs early, fail loud.** Reuse `ConfigurationException` for
  config-time failures; `IllegalStateException` / `IllegalArgumentException`
  for runtime preconditions.
- **`FeatureColumns` is the source of truth** for any column name reference.
- **Javadoc** on public types and methods. Internal comments only where the
  *why* isn't obvious from the code.
- **JUnit 5** test alongside any non-trivial new component
  (`DataSplitter`, `CalibrationEvaluator` especially benefit from this).
- **Don't introduce new dependencies** without justifying why (size,
  conflict risk with Spark, maintenance burden).
- **Prose comments are fine for design decisions, sparse otherwise.** The
  code should be self-explanatory at the line level.

### Logging conventions

- INFO for high-level milestones ("loaded N rows", "split into A/B/C",
  "best regParam = X").
- WARN for unusual but recoverable conditions (config in local mode setting
  driver memory).
- ERROR only when the application is about to exit non-zero.
- DEBUG is fine but log4j2 will suppress it by default; switch the
  `com.cs2predictor` logger level in `log4j2.properties` if needed during
  development.

### Naming

- Java packages: `com.cs2predictor.<area>` (`config`, `spark`, `data`,
  `pipeline`, `training`, `evaluation`, `persistence`).
- Test classes: `<ClassName>Test`.
- Config field names use camelCase in YAML to match Java record components
  (Jackson maps them 1:1 via the parameter-names module).

---

## 11. Related documents

- `PARQUET_SCHEMA.md` — full schema of the input Parquet snapshots,
  generated by the Python preprocessing pipeline. **Read this before
  changing `FeatureColumns` or `SchemaValidator`.**
- `README.md` — user-facing build and run instructions; keep aligned with
  this document but write for someone running the trainer, not building it.
- `config/training-config.yaml` — the canonical default config with inline
  explanations of every key.
