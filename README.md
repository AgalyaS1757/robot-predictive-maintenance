# Predictive Maintenance for Robotic Equipment

A machine-learning model that predicts equipment failures from sensor readings
(torque, rotational speed, temperature, tool wear), plus a Power BI dashboard
showing machine risk levels.

## Problem
Unplanned downtime is expensive. This project flags machines likely to fail so
maintenance can be scheduled before a breakdown. Failures are rare (about 3.4%
of records), so accuracy alone is misleading: a model that never predicts
failure would score about 97%. The goal is to catch most failures without
flooding maintenance teams with false alarms.

## Dataset
AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository):
10,000 records with sensor and process features and a binary machine-failure label.

## Approach
1. **EDA and cleaning:** no missing values; severe class imbalance identified
2. **Feature engineering:** temperature difference, mechanical power
   (torque x speed), and tool wear x torque
3. **Split:** stratified 80/20 train/test; failure-cause columns (TWF, HDF, PWF,
   OSF, RNF) excluded to prevent label leakage
4. **Models:** Logistic Regression (baseline), Random Forest, Gradient Boosting
5. **Tuning:** RandomizedSearchCV with 5-fold stratified CV, scored on PR-AUC
6. **Threshold selection:** chosen to minimize total cost, assuming a missed
   failure costs 10,000 and a false alarm costs 500 (illustrative values)
7. **Explainability:** SHAP values to identify what drives failure predictions

## Results (2,000 held-out test machines, 68 real failures)

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | [FILL] | 0.18 | 0.88 | 0.30 |
| Random Forest (tuned) | [FILL] | 0.43 | 0.93 | 0.59 |

Decision threshold: **[FILL]**

| Outcome | Count |
|---|---|
| Failures caught | 63 |
| Failures missed | 5 |
| False alarms | 84 |
| Correct no-alert | 1,848 |

Compared with the baseline, the tuned model catches more failures and cuts
false alarms by roughly two thirds. Under the assumed costs, total cost drops
from about 215,000 to 92,000.

**Top drivers of failure (SHAP):** [FILL feature 1], [FILL feature 2],
[FILL feature 3]. [FILL one sentence, e.g. "High torque combined with heavy
tool wear is the strongest failure signal."]

## Dashboard
![Overview](dashboard/overview.png)

## How to run
1. Open `notebook.ipynb` in Google Colab (or locally)
2. `pip install -r requirements.txt`
3. Run all cells

## Limitations
- The dataset is synthetic, so real-world performance may differ.
- Cost values are assumptions; real maintenance costs would change the
  optimal threshold.
- Records are independent snapshots, not time series. A production system
  would use rolling features and a time-based train/test split.

## Next steps
- Validate on real robot-arm data (e.g., UR3 CobotOps)
- Add time-series features and remaining-useful-life prediction
- Deploy as a Streamlit app

## Author
Agalya | [LinkedIn](https://linkedin.com/in/agalya-sathishkumar-900283245) | [GitHub](https://github.com/AgalyaS1757)
