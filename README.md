# South African Core CPI Inflation Modeling (2013–2026)

This is an end-to-end data cleaning, exploratory analysis, and machine learning project looking at South African inflation between **January 2013 and May 2026**. I built this to see how South Africa's inflation has behaved against low target bands, and to test whether I could use machine learning to estimate **Core CPI inflation** from other major macroeconomic indicators sourced directly from **Stats SA** and the **South African Reserve Bank (SARB)**.

---

## Why I Built This & What I Wanted to Answer

When I started exploring this dataset, I quickly realised that looking at raw summary statistics alone wouldn't give me a defensible conclusion. I set out to answer two main questions:

1. **Historical Behaviour:** How often has South Africa's Headline CPI actually stayed inside low target ranges (`2.5%–3.5%` and `2%–4%`) over the last 13+ years?
2. **Machine Learning:** With a relatively small monthly sample (`161` observations), which algorithm actually performs best at estimating Core CPI without overfitting?

---

## The Data (And Cleaning It)

I pulled four separate raw datasets from Stats SA and the SARB, cleaned each one individually, and merged them into a single monthly table (`cleaned_dataset.csv`) covering **January 2013 – May 2026 (161 observations)**.

At first, the raw Stats SA spreadsheets looked messy because they are formatted to be machine-readable across hundreds of series. Filtering, reshaping, and converting the indices into year-on-year percentage changes took quite a bit of trial and error (and debugging), especially for CPI, before I was able to replicate the logic much more smoothly on PPI and learn daily-to-monthly resampling from scratch.

| Variable | Description | Source | How I Processed It |
| :--- | :--- | :--- | :--- |
| `Headline_CPI_Inflation` | Headline CPI (`CPS00000`), YoY % change | Stats SA (P0141) | Reshaped to monthly, 12-month % change |
| `Core_CPI_Inflation` | Core CPI (`CPS00014`), YoY % change **(Target)** | Stats SA (P0141) | Reshaped to monthly, 12-month % change |
| `Food_CPI_Inflation` | Food & NAB CPI (`CPS01000`), YoY % change | Stats SA (P0141) | Reshaped to monthly, 12-month % change |
| `Fuel_CPI_Inflation` | Fuel CPI (`CPS07221`), YoY % change | Stats SA (P0141) | Reshaped to monthly, 12-month % change |
| `PPI_Inflation` | Final Manufactured Goods PPI (`PPC30000`), YoY % change | Stats SA (P0142.1) | Reshaped to monthly, 12-month % change |
| `Policy_Rate` | SARB Repo Rate (%) | SARB | Daily → Monthly (`last` observation) |
| `USD_ZAR` | Rand per US Dollar exchange rate | SARB | Daily → Monthly (`mean` of the month) |

*I labelled every month using the first day of the month (`MS`) purely to keep a consistent `DatetimeIndex` for merging via an inner join.*

---

## What I Found in Exploratory Analysis

* **The big picture (Jan 2013 – May 2026):**
  * Headline CPI averaged **4.96%** (median: **4.94%**, std: **1.28%**).
  * Core CPI averaged **4.44%** (median: **4.53%**, std: **0.91%**).
  * Fuel CPI was easily the most volatile variable (std: **14.42%**, swinging from **-26.78%** to **56.28%**).
* **Looking at target bands:**
  * **`2.5% – 3.5%` band:** Only reached in **24 out of 161 months (~14.9%)**, though it did hold for two 9-month streaks (Jul 2020 – Mar 2021 and Oct 2024 – Jun 2025).
  * **`2.0% – 4.0%` band:** Reached in **38 out of 161 months (~23.6%)**, including a **19-month consecutive streak** starting in September 2024. That recent stretch definitely made me reconsider some of my earlier assumptions about how achievable a lower target can be.

---

## My Machine Learning Workflow

Because I only have **161 monthly observations** and 6 predictors, I knew overfitting was going to be the biggest risk. Here is how I structured the modelling:

1. **Chronological Split:** I used an 80/20 `train_test_split` with `shuffle=False` so the model never peeks into future months to predict past ones.
2. **Feature Scaling:** I fit `StandardScaler` strictly on `X_train` and only called `.transform()` on `X_test` and unseen data.
3. **Model Comparison (5-Fold Cross-Validation):**
   * Started with a plain `LinearRegression` as my baseline.
   * Ran `ElasticNet` via `GridSearchCV` to see which regularisation path made the most sense—it pointed straight toward **Ridge**.
   * Tuned `Ridge` using `GridSearchCV` across `alpha = [0.01, 0.1, 0.5, 1, 5, 10, 50]`.
   * Tested a shallow `RandomForestRegressor` (`n_estimators=200`, `max_depth=3`) to see if a tree-based approach could beat regression.

---

## Model Results

| Model | Validation / Test | RMSE (percentage points) |
| :--- | :--- | :---: |
| **Linear Regression** (Baseline) | 5-Fold CV | `0.2282` |
| **Ridge Regression** (`alpha=1`) | 5-Fold CV | **`0.2142`** |
| **Random Forest** (`max_depth=3`) | 5-Fold CV | `0.6571` |
| **Ridge Regression** (Final Model) | Untouched Test Set (20%) | **`0.3194`** |

My initial suspicion turned out to be right: on a dataset this small, **Ridge Regression** comfortably beat the shallow **Random Forest** (nearly 3× lower CV RMSE) and nudged past plain Linear Regression.

---

## Final Sanity Check: June 2026 (Completely Unseen Data)

To wrap up the project, I tested my final Ridge model on real-world **June 2026** figures—a month completely outside my May 2026 dataset cutoff:

* **Inputs:** Headline CPI = `5.0%`, Food CPI = `1.6%`, Fuel CPI = `34.3%`, PPI = `7.5%`, Policy Rate = `7.00%`, USD/ZAR = `16.39`
* **My Model's Prediction:** `3.56%`
* **Actual Core CPI:** `4.10%`
* **Error:** `-0.54` percentage points

My model under-predicted June 2026 by **0.54 percentage points**. That makes sense given how sharply **Fuel CPI jumped to 34.3%** that month compared with the calmer periods the model mostly trained on—a good reminder of how linear models behave during sudden shocks.

---

## Note on AI-Assisted Learning

I used AI tools transparently throughout this project as a learning, debugging, and guidance aid—not as a shortcut to skip the work. I generally attempted each step myself first and turned to AI when I got stuck on unfamiliar Pandas or scikit-learn concepts, syntax, or errors. Looking back across the three notebooks, the biggest win for me was being able to take what I learned fixing the CPI dataset and apply it much more independently as the project went on.

---

## Repository Structure

```text
├── 01-data-cleanining-and-feature-engineering.ipynb  # Raw extraction, resampling, YoY % calc & merge
├── 02-basic-data-analysis.ipynb                      # Summary stats, target bands & barplot check
├── 03-modelling-&-evaluation.ipynb                   # Split, scaling, CV, tuning & June 2026 test
├── cleaned_dataset.csv                               # Final merged dataset (161 rows × 7 columns), the original datasets have also been uploaded
└── README.md
