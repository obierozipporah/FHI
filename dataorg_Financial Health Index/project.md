# Project: SME Financial Health Predictor (Southern Africa)

## 1. Objective
Build a robust machine learning classifier to predict the **Financial Health Index (FHI)**—categorized as **Low, Medium, or High**—for Small and Medium Enterprises (SMEs) in Eswatini, Lesotho, Zimbabwe, and Malawi. The goal is to move beyond simple profit metrics to a holistic measure of resilience and financial inclusion.

## 2. Problem Statement
Traditional financial metrics fail to capture the fragility of SMEs in developing economies. Factors like climate shocks, informal credit access, and savings habits are better predictors of long-term viability. This project uses socio-economic and operational data to quantify business "wellness" to assist policy-makers and financial institutions in targeting support.

## 3. Data Inventory
The following local files are available for this project:

| File Name | Description |
| :--- | :--- |
| `Train.csv` | Training data with features and the `Target` label (FHI category). |
| `Test.csv` | Test data for generating predictions. |
| `VariableDefinitions.csv` | Metadata describing all 38 columns (attitudes, habits, etc.). |
| `Starter Notebook.ipynb` | Baseline code for data loading and submission formatting. |
| `SampleSubmission.csv` | Template for final output (ID and Target columns). |

## 4. Feature Dimensions (Contextual)
* **Demographics:** Owner age, sex, and geographic country.
* **Financial Habits:** Mobile money usage, internet banking, debit card ownership, and informal borrowing (friends/family).
* **Business Operations:** Turnover, expenses, years in business, and record-keeping habits.
* **Resilience & Perceptions:** Insurance status (medical, funeral, motor), worry regarding shutdown, and ability to handle shocks.

## 5. Technical Strategy

### Phase 1: Preprocessing & Cleaning
* **Currency Handling:** `personal_income`, `business_expenses`, and `business_turnover` are in local currencies (ZAR, LSL, MWK, ZWG). These must be treated as country-specific features or normalized.
* **Categorical Encoding:** Convert survey strings (e.g., "Yes, sometimes", "Never had", "Don't know") into numerical formats. Use **Ordinal Encoding** for Likert-scale attitudes and **One-Hot Encoding** for nominal data like `country`.
* **Missing Values:** Many columns contain "Don't know" or empty values. These should be treated as a distinct category rather than just imputed with the mean, as a "Don't know" response in finance is often a signal of low financial literacy.

### Phase 2: Feature Engineering
* **Survival Ratio:** `business_turnover` / `business_expenses`.
* **Financial Inclusion Score:** A composite score based on having mobile money, a bank account, and a debit card.
* **Risk Exposure:** Interaction feature between `future_risk_theft_stock` and `has_insurance`.

### Phase 3: Modeling
* **Algorithm:** Gradient Boosted Decision Trees (XGBoost, CatBoost, or LightGBM).
* **Validation:** Stratified K-Fold cross-validation to maintain the distribution of the three FHI classes across folds.
* **Metric:** F1-Score (Macro) as per challenge requirements.

## 6. Execution Steps for Agent
1.  **Analyze** `VariableDefinitions.csv` to map ordinal vs. nominal features.
2.  **Load** `Train.csv` and perform a distribution check on the `Target`.
3.  **Process** the data: Handle the categorical survey responses.
4.  **Train** a baseline model (XGBoost) and evaluate using the F1-Score.
5.  **Predict** on `Test.csv` and format the output to match `SampleSubmission.csv`.

