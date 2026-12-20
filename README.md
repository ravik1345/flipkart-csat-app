# Flipkart Customer Dissatisfaction Risk Predictor

**Live App:** [Flipkart CSAT Risk Predictor on Streamlit Community Cloud](https://flipkart-csat-app-dcv7r4pnnhfuxsrzn6yzn8.streamlit.app "Flipkart Customer Dissatisfaction Risk Predictor Streamlit app")

An end-to-end machine learning project that analyzes **85,907** Flipkart customer support tickets to uncover what drives low satisfaction scores (`CSAT 1–3`) and flags at-risk tickets in real time before survey dispatch.

## Business Problem

Across **85,907** support interactions, customer ratings polarize toward the extremes:

- **Satisfied (`CSAT 4–5`):** **70,836 tickets (82.5%)** — `59,617` rated `5` and `11,219` rated `4`.
- **Dissatisfied (`CSAT 1–3`):** **15,071 tickets (17.5%)** — `11,230` rated `1`, `2,558` rated `3`, and `1,283` rated `2`.

On the raw 5-class split, Logistic Regression hit `0.696` accuracy by predicting `5` almost every time and missed `94%` of `1`-star ratings. Oversampling all 5 classes with `SMOTE` dropped test accuracy to `0.349` by flooding rare classes with false alarms. Reframing the task as **binary dissatisfaction risk detection** (`1` = `CSAT 1–3`, `0` = `CSAT 4–5`) aligns predictions directly with customer retention.

## Feature Engineering & Preprocessing

- **`response_time_mins`:** Computed from `issue_responded - Issue_reported at`, clipped at `0` minutes to fix negative timestamp entries, log-transformed with `np.log1p`, and scaled with `StandardScaler`. Half of tickets receive a reply within **5.0 minutes** and 75% within **35.0 minutes**, while tail delays reach **5,758 minutes (~4 days)** (mean: **169.65 minutes**; linear correlation with CSAT: **`-0.15`**).
- **`reported_hours`:** Extracted hour (`0–23`) from `Issue_reported at` and scaled alongside log response time.
- **Categorical Encoding:** Applied `OneHotEncoder(handle_unknown="ignore")` to `channel_name`, `category`, `Sub-category`, `Supervisor`, `Manager`, `Tenure Bucket`, and `Agent Shift`.
- **Excluded Fields:** Omitted identifiers, raw timestamps, free-text `Customer Remarks`, and columns missing more than 79% of rows (`connected_handling_time`, `Customer_City`, `Product_category`, `Item_price`, and `order_date_time`).
- **Validation Setup:** Stratified 80/20 split (`17,182` unseen test tickets: `14,168` Satisfied, `3,014` Dissatisfied) with class imbalance handled via `class_weight="balanced"` / `scale_pos_weight`.

## Model Comparison (`17,182` Unseen Test Tickets)

| Model | Test ROC-AUC | Dissatisfied Recall | Dissatisfied Precision | Dissatisfied F1 | Satisfied Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned XGBoost** *(Deployed)* | **0.7074** | **0.6384** | 0.2951 | **0.4037** | **0.90** |
| **Baseline XGBoost** | 0.7068 | 0.63 | 0.29 | 0.40 | 0.90 |
| **Random Forest** | 0.7019 | 0.60 | **0.30** | 0.40 | 0.89 |
| **Logistic Regression** | 0.6999 | 0.63 | 0.29 | 0.39 | 0.89 |

Tuned XGBoost (`learning_rate=0.1`, `max_depth=4`, `n_estimators=200`) achieved **`0.6996`** 3-fold CV ROC-AUC, **`0.7300`** Train ROC-AUC (`0.0226` overfit gap), **`0.3408`** PR-AUC (nearly double the `0.175` random baseline), and **`0.6166`** Test Log-Loss at the `0.50` cutoff.

### Threshold Tuning (Tuned XGBoost on Test Set)

| Threshold | Flagged Tickets | Flagged % | Caught (`CSAT 1–3`) | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.45` | 8,240 | 48.0% | 2,193 | 0.2661 | 0.7276 | 0.3897 |
| `0.50` | 6,519 | 37.9% | 1,924 | 0.2951 | 0.6384 | 0.4037 |
| **`0.55`** | **5,212** | **30.3%** | **1,665** | **0.3195** | **0.5524** | **0.4048** |
| `0.60` | 4,056 | 23.6% | 1,383 | 0.3410 | 0.4589 | 0.3912 |
| `0.65` | 2,635 | 15.3% | 970 | 0.3681 | 0.3218 | 0.3434 |
| `0.70` | 1,411 | 8.2% | 615 | 0.4359 | 0.2040 | 0.2780 |

## Key Insights & Operational Actions

- **Returns & Reverse Pickups:** `Sub-category_Return request`, `Sub-category_Reverse Pickup Enquiry`, and `category_Returns` ranked #1, #2, and #3 in tuned XGBoost split gain. Adding live pickup-slot tracking and proactive refund-stage updates addresses the top friction point.
- **High-Trust Disputes:** `Sub-category_Fraudulent User` (#4), `Sub-category_Missing` (#6), `Sub-category_Seller Cancelled Order` (#9), and `Sub-category_Wrong` (#13) should skip scripted responses and route directly to tenured agents (`>90` days) empowered to resolve replacements or refunds.
- **35-Minute Escalation Alert:** `response_time_mins` ranked #5 overall. Triggering queue alerts at the 75th-percentile mark (**35 minutes**) prevents routine tickets from drifting into multi-day delays.
- **Supervisor & Onboarding Calibration:** `Tenure Bucket_On Job Training` ranked #8. Among the **40** supervisors with `>= 200` tickets, dissatisfaction spans **`12.6%` to `36.9%`** around the `17.5%` average even with similar median reply speeds (`4–7` minutes), showing real coaching and workflow opportunities across comparable high-volume pods.

## Repository Files & Local Run

- `deployment.py` — Streamlit web interface with dataset-populated dropdowns and an adjustable escalation threshold slider.
- `artifacts/flipkart_xgb_csat.pkl` — Bundled `scaler`, `encoder`, trained XGBoost model, column lists, dropdown options, and default threshold.
- `requirements.txt` — Python dependencies (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `xgboost`, `joblib`).

```bash
pip install -r requirements.txt
streamlit run deployment.py
```

## Next Iteration

- Add `TfidfVectorizer` or sentiment features from populated `Customer Remarks` rows to push precision on flagged alerts higher.
