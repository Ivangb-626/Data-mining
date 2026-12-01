# Flight Delay Prediction: Project Report

Status as of 2026-12-01 (branch `Weather-data`). This report describes what the notebook `flight_prediction.ipynb` does at each step, what each step is still missing, and the professor's five feedback points (`Problems.md`).

> **Note:** the operational features (section 2.1b), the weather features (section 2.1c) and the faster Random Forest tuning were added to the notebook but **have not been run yet**. No results for them are reported here.

---

## 0. Goal and setup

| | |
|---|---|
| **Primary task** | Binary classification: does a flight arrive ≥ 15 min late (`ArrDel15`)? |
| **Secondary task** | Regression: arrival delay in minutes (`ArrDelay`) |
| **Scope** | Domestic flights between the 15 busiest U.S. airports |
| **Prediction time** | T − 2h: every feature must be known 2 hours before scheduled departure |
| **Data** | BTS On-Time Reporting, 13 months (Sep 2025 – Sep 2026), ~1.0M usable hub-to-hub flights; observed airport weather from the IEM ASOS archive (section 2.1c) |
| **Split** | Chronological: first 80% train (to 15 Jul 2026), last 20% test (15 Jul – 30 Sep 2026) |
| **Models** | Route-average baseline; Decision Tree and Random Forest (symbolic); SVM and XGBoost (non-symbolic), each as a classifier and a regressor |
| **Metrics** | Precision, Recall, F1, ROC-AUC (classification); MAE, RMSE (regression) |
| **Hardware** | 12 cores, 6 GB RAM. Memory is the main constraint (see notes in the notebook) |

---

## Main finding so far: more data did not help, better information does

Moving from ~50k to ~1M flights did not improve the models. A quick diagnostic (gradient boosting, same chronological split, test set) shows why:

| Features | Training flights | Test ROC-AUC | Test F1 |
|---|---|---|---|
| Schedule-only features (the notebook's, minus the holiday flag) | 25 000 | 0.689 | 0.524 |
| Schedule-only features | 100 000 | 0.698 | 0.533 |
| Schedule-only features | 400 000 | 0.705 | 0.538 |
| Schedule-only features | 800 000 | 0.707 | 0.541 |
| + 2 operational features (first version) | 800 000 | **0.743** | **0.565** |

The schedule features (airline, airports, distance, time, weekday, holiday) say *which kind* of flight it is, not *what kind of day it is*. Two flights with identical features can be on time on a calm day and late on a stormy one, so the models hit a ceiling around AUC 0.70, close to the route-average baseline (0.68). Hyperparameter tuning and extra rows can only estimate that ceiling more precisely. Information about the current day (incoming aircraft, airport congestion, weather) raises it.

This is a result worth reporting in the thesis in its own right.

---

## 1. Data selection

**What it does**
- Finds the files: monthly BTS files are found automatically and read from the CSV, or straight from the `.zip` if no CSV exists.
- Picks the hubs: the 15 busiest airports (`HUBS`) are taken from origin counts over all months.
- Filters: keeps only flights from a hub to a hub that were neither cancelled nor diverted. Those flights have no arrival delay, so they have no label.
- Caches the result: the filtered data goes to `data/hubs_cache.pkl` and is rebuilt automatically when the file list changes.
- Summarises: prints flights and delay rate per month, which shows the seasonality (21% in Feb → 33% in Jul).

**What it still needs**
- **Route distribution (Problem 4):** count flights per directed route (up to 210), show how uneven they are, and decide (and argue) whether to keep the natural distribution or rebalance training. The test set must keep the natural distribution.
- **Hub choice:** `HUBS` is computed from all months, including the test period. The effect is negligible, since the busiest airports are stable, but it is cleaner to compute it from the training months only, or to state this in the report.
- Small clean-up: cell 1 creates `scheduled_departure_hour` / `scheduled_arrival_hour`, which no later cell uses.

---

## 2. Data preprocessing

### 2.1 Missing values
**Does:** drops unlabelled flights (defensive check, expected 0) and fills the delay-cause columns with 0 (analysis only, they are leakage). Fills `Tail_Number` with `UNKNOWN`.
**Needs:** nothing essential.

### 2.1 Temporal features (Problem 2)
**Does:** adds weekday, departure hour, minutes since midnight and a ±2-day federal holiday flag.
**Needs:**
- `Problems.md` promises **month, day of month and scheduled arrival hour** too, but they are not in `NUMERIC_COLS`. Either add them or update the proposed solution.
- Be careful with `Month`: under the chronological split, the test months (Jul–Sep) are only partly or once seen in training, so the model may learn "July 2026" more than "summer". Test it before keeping it.
- Holiday proximity only uses federal holidays. Peak travel days (e.g. the Sunday after Thanksgiving, school holidays) are not captured.

### 2.1b Operational features: state of the day at T − 2h (**new, not run yet**)
**Does:** builds 11 features from *every* BTS departure (all airports, read once and cached in `data/ops_cache.pkl`), using only flights that had already departed before T − 2h:

| # | Features | Meaning |
|---|---|---|
| 1 | `PrevLegDepDelay`, `MinsSincePrevLeg`, `HasPrevLeg` | Incoming aircraft: delay of the same tail number on its last departure before T − 2h |
| 2 | `OriginRecentDelay`, `OriginRecentLateShare`, `OriginRecentDeps` | Origin congestion in [T − 4h, T − 2h) |
| 3 | `DestRecentDelay`, `DestRecentLateShare`, `DestRecentDeps` | Departures from the destination airport in [T − 4h, T − 2h) |
| 4 | `RouteRecentDelay`, `RouteRecentDeps` | Same route in [T − 8h, T − 2h) |

All times are converted to **UTC** first, because BTS times are local and the previous leg is often in another time zone. Missing values become meaningful constants plus an indicator or count, so nothing is learned from the test set.

**Needs:**
- **Run and verify:** check the coverage printout (`HasPrevLeg` should be well above the 52% of the first hub-only version), the correlations with `ArrDel15`, and the time and memory of the first build of `ops_cache.pkl` (it reads 13 large CSVs once).
- **Ablation:** schedule-only vs. + operational features, to show the gain explicitly in the report.
- **Time zones** come from the airport's state, with a list of exceptions for split states. Small airports in split states that are not listed could be off by 1 h. This only affects the incoming-aircraft feature and can be checked against an airport database if needed.
- **Possible extensions:** a backlog feature (flights scheduled to leave the origin before T − 2h that had *not* yet departed, a strong congestion signal); clipping extreme delays for the SVM.

### 2.1c Weather at the origin airport (**new, not run yet**)

**Source:** the [Iowa Environmental Mesonet (IEM) ASOS/METAR archive](https://mesonet.agron.iastate.edu/request/download.phtml), free and without an API key. These are **observed** reports from the airport weather stations, with UTC timestamps. They are not forecasts.

**Coverage:** the 15 hub airports, from 2 days before the first scheduled departure to 2 days after the last one. The download is cached in `data/weather_cache_compact.pkl` (git-ignored) and repeated only if the hubs or the date range change.

**Variables downloaded and features built:**

| Feature | IEM variable(s) | Meaning | Value if missing |
|---|---|---|---|
| `WxTemp` | `tmpc` | Air temperature (°C) | 15 |
| `WxWind` | `sknt` | Sustained wind speed (knots) | 5 |
| `WxGust` | `gust` | Wind gust (knots); the sustained wind if no gust is reported | sustained wind, else 5 |
| `WxVis` | `vsby` | Visibility (statute miles) | 10 |
| `WxPrecip` | `p01m` | Precipitation in the last hour (mm) | 0 |
| `WxCeiling` | `skyc1`–`skyc3`, `skyl1`–`skyl3` | Height (feet) of the lowest broken (`BKN`), overcast (`OVC`) or vertical-visibility (`VV`) layer | 12 000 (no ceiling) |
| `WxThunder` | `wxcodes` | 1 if a thunderstorm code (`TS`) is reported | 0 |
| `WxSnowIce` | `wxcodes` | 1 if the codes contain `SN`, `PL`, `GR` or `FZ` (snow, ice pellets, hail, freezing) | 0 |
| `WxFog` | `wxcodes` | 1 if the codes contain `FG` or `BR` (fog or mist) | 0 |
| `WxAgeMin` | observation time | Minutes between the observation and T − 2h | 180 |
| `HasWx` | observation time | 1 if an observation was found | 0 |

**Joining rule (no leakage):** each flight gets the last observation at its origin airport **strictly before T − 2h**, no more than 3 hours older than that. The missing values are fixed constants, so nothing is learned from the test set.

**Use in the models:** the 11 columns (`WEATHER_COLS`) are appended to `NUMERIC_COLS` and standardised with the other numeric features.

**Limits**
- Only the **origin** airport is covered. Destination weather is not included.
- The weather is the state at about T − 2h, not the weather expected at departure or arrival. It does not use forecasts.
- Flights from the same airport at about the same time share the same observation, so weather has far fewer independent values than there are flights.

**Needs**
- **Run and verify:** the share of flights with an observation (should be above 95%) and the correlations with `ArrDel15`.
- **Memory:** the first version downloaded every report type, including high-frequency ones (about 1.7M+ observations with text columns), and ran out of memory. The cell now requests only routine and special reports and keeps nine float32 columns per observation. Check that precipitation, gust and weather-code values are not mostly missing.

---

### 2.2 Chronological split and 2.2b time-series CV
**Does:** splits 80/20 by scheduled departure. Tuning uses `TimeSeriesSplit` with **3 folds** (reduced from 5 to make tuning ~40% cheaper; each validation block still holds ~200k flights).
**Needs:** nothing essential. The saved fold tables will update on the next run.

### 2.3 / 2.4 Encoding and normalisation
**Does:** one-hot encodes airline, origin, destination and weekday; standardises the numeric features (including the operational and weather ones); fits on train only; outputs float32 to save memory.
**Needs:** the route (origin × destination) is still not a feature of its own (Problem 4). Trees can combine origin and destination themselves; the SVM cannot easily.

### 2.5 Class imbalance
**Does:** class weights (`class_weight="balanced"`, XGBoost `scale_pos_weight ≈ 3`) instead of SMOTE, with the reasons written in the notebook.
**Needs:**
- Remove *stratified sampling* from the proposal (TODO in the notebook) and update that markdown.
- **Distribution shift:** 25% delayed in train vs. 31% in test (summer). Discuss it in the evaluation; check how much the weather and operational features explain it.

---

## 3. Machine learning

### 3.0 Shared setup and `tune()`
**Does:** shared metric helpers and a results table. `tune()` wraps each model in a `preprocessor → model` pipeline and runs `GridSearchCV` over the time-series folds. It scores classification by **F1** (at a 0.5 threshold) and regression by **MAE**, and optionally refits the winner. `spaced_sample(n)` gives an evenly spaced, chronological subsample for expensive models.
**Needs:**
- **Inconsistent thresholds:** the baseline's threshold is tuned on out-of-fold predictions (≈ 0.21), but the other models use a fixed 0.5 (SVM: 0). This makes the F1 comparison unfair. Choose each model's threshold the same way as the baseline's, on validation predictions, never on the test set.
- Consider `scoring="roc_auc"` for tuning: it does not depend on the threshold and is less noisy than F1 at 0.5.

### 3.1 Baseline: route × 3-hour-window average
**Does:** gives the historical delay rate (or mean delay) of the route and time window, shrunk towards the route and then the global mean.
**Result (test):** F1 0.531, ROC-AUC 0.68, MAE 33.3, RMSE 69.5.
**Needs:** nothing. This is the number to beat.

### 3.2 Symbolic models: Decision Tree and Random Forest
**Does:**
- **Random Forest:** grid (depth × min leaf) searched on the **full training set** by default (`RF_SEARCH_N`, can be lowered to an evenly spaced sample). The winner is refitted on the **full** training set with 300 trees (a forest scales about linearly with rows). Plots of the first levels of one tree.
- **Decision Tree:** grid searched on the full training set with 3 fits in parallel. Plots of the first levels.

**Needs:** re-run with the new features; feature importances (impurity-based and, better, permutation importance on the test set) to support the interpretation section.

### 3.3 Non-symbolic models: SVM and XGBoost
**Does:**
- **SVM (RBF):** grid searched on 40k evenly spaced flights, winner refitted on 80k. It can't use the full set, because cost grows with the square of the rows. It predicts the test set in parallel chunks.
- **XGBoost:** a small grid on the full training set (`hist` trees, all cores).

**Needs:**
- Re-run with the new operational and weather features. The SVM must state clearly that it saw only 80k flights.
- XGBoost is the cheapest strong model and the best one for quickly testing new features.

---

## 4. Model evaluation (**not written yet**)

**Needs:**
- Final results table: all models × both tasks, on the test set, with thresholds chosen on validation.
- ROC and precision–recall curves; confusion matrices at the chosen threshold.
- **Ablation table:** schedule-only → + operational → + weather (→ + aircraft type). This is the clearest way to show what matters.
- Learning curve (rows vs. AUC) to document the "more data did not help" finding.
- Breakdown by month (does the summer shift hurt?), by route and by hub.
- Calibration of predicted probabilities (the test delay rate differs from train).
- Regression: compare MAE with simply predicting the median, since delays are heavy-tailed. Consider reporting MAE on delayed flights only.

## 5. Interpretation (**not written yet**)

**Needs:**
- Which features drive the predictions (permutation importance, tree plots), and whether that matches domain knowledge (late incoming aircraft, congestion, weather).
- Symbolic vs. non-symbolic: how much accuracy the interpretable models give up.
- Limits: what cannot be known at T − 2h, the distribution shift, and the SVM subsample.

---

## Professor's feedback (`Problems.md`)

| # | Problem | Status | What is still needed |
|---|---|---|---|
| 1 | **Weather:** which airports, and are the forecasts really available before the cutoff? | **Partly addressed, not run yet:** observed weather at the origin, taken strictly before T − 2h (section 2.1c) | Destination weather. Forecasts, if required (e.g. the Open-Meteo **Previous Runs API**, which keeps forecasts as issued on earlier days), or an argument for using observations only. Quantify the redundancy between flights that share an observation |
| 2 | **Temporal features** | **Mostly done** | Month, day of month and arrival hour are promised but not used (see 2.1). Align `Problems.md` with the notebook |
| 3 | **Aircraft-specific features** | **Partly addressed:** tail number now feeds the incoming-aircraft feature (2.1b) instead of being one-hot encoded | Aircraft type or model from the FAA registry (map `Tail_Number` → type), as the professor suggested. Expect a small gain. With 1M flights, the "too few observations per aircraft" concern is much weaker than with 50k; say so |
| 4 | **Route distribution** | **Not started** | Flights-per-route table and plot, a decision on natural vs. rebalanced training (with reasons), a test set kept natural, and per-route results in the evaluation |
| 5 | **Regression algorithms** | **Done**: each model has its regression counterpart (DT/RF/SVR/XGB regressors, baseline mean) | Write the choice in `Problems.md` and the report; add the regression evaluation (section 4) |

Also update `Problems.md` and the notebook text that still mention **~50,000 observations**: the data now has ~1M flights.

---

## Recommended order of work

1. **Run the notebook from the top** with the new operational and weather features. Check the coverage and correlation printouts and compare against the baseline.
2. **Fix the threshold inconsistency** in 3.x so the F1 comparison is fair.
3. **Complete weather (Problem 1):** add the destination airport and decide whether forecasts are needed.
4. **Write sections 4 and 5**, centred on the ablation table and the learning curve.
5. **Route distribution (Problem 4)** and **aircraft type (Problem 3)**.
6. Only then, final hyperparameter tuning. It changes results by hundredths; features change them by tenths.
