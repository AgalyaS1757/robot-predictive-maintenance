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

## Results (2,000 held-out test machines, 68 real failures)

**Model comparison (default 0.5 threshold)**

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.434 | 0.178 | 0.882 | 0.296 |
| Random Forest | 0.872 | 0.966 | 0.824 | 0.889 |
| Gradient Boosting | 0.903 | 1.000 | 0.794 | 0.885 |
| Random Forest (tuned) | 0.878 | n/a | n/a | n/a |

Tree models far outperform the linear baseline on PR-AUC, which suggests failures
depend on non-linear combinations of torque, speed and wear.

**Cost-optimised operating point (tuned Random Forest, threshold = 0.10)**

Assuming a missed failure costs 10,000 and a false alarm costs 500
(illustrative values), the cost-minimising threshold is 0.10.

| Outcome | Count |
|---|---|
| Failures caught | 63 |
| Failures missed | 5 |
| False alarms | 84 |
| Correct no-alert | 1,848 |

At this threshold: recall 0.93, precision 0.43, total cost 92,000. A higher
threshold gives fewer false alarms but misses more failures; the right balance
depends on real downtime and inspection costs.

![Cost vs threshold](images/cost_vs_threshold.png)

**Top drivers of failure (Random Forest feature importance):**
rotational speed (0.215), torque (0.199) and mechanical power (0.172), followed
by tool wear (0.142). Failures are driven mainly by the operating load on the
machine, with wear as an additional factor.

![Feature importance](images/feature_importance.png)
![SHAP summary](images/shap_summary.png)

## Dashboard
Screenshots coming soon.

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
