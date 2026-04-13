import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
import lightgbm as lgb
import xgboost as xgb
import warnings
import joblib
warnings.filterwarnings('ignore')

TRAIN_PATH = 'data/raw/Train.csv'
TEST_PATH = 'data/raw/Test.csv'
OUTPUT_DIR = 'outputs'
MODEL_DIR = 'models'

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, test_df

def preprocess_data_enhanced(train_df, test_df):
    X_train = train_df.drop('Target', axis=1).copy()
    y_train = train_df['Target']
    X_test = test_df.copy()
    
    # 1. Logical Inconsistency Features
    X_train['expenses_gt_turnover'] = (X_train['business_expenses'] > X_train['business_turnover']).astype(int)
    X_test['expenses_gt_turnover'] = (X_test['business_expenses'] > X_test['business_turnover']).astype(int)
    
    X_train['very_old_owner'] = (X_train['owner_age'] > 80).astype(int)
    X_test['very_old_owner'] = (X_test['owner_age'] > 80).astype(int)
    
    X_train['biz_age_gt_owner_age'] = (X_train['business_age_years'] >= X_train['owner_age']).astype(int)
    X_test['biz_age_gt_owner_age'] = (X_test['business_age_years'] >= X_test['owner_age']).astype(int)
    
    X_train['zero_turnover_with_expenses'] = ((X_train['business_turnover'] == 0) & (X_train['business_expenses'] > 0)).astype(int)
    X_test['zero_turnover_with_expenses'] = ((X_test['business_turnover'] == 0) & (X_test['business_expenses'] > 0)).astype(int)
    
    X_train['zero_income_expenses'] = ((X_train['personal_income'] == 0) & (X_train['business_expenses'] == 0)).astype(int)
    X_test['zero_income_expenses'] = ((X_test['personal_income'] == 0) & (X_test['business_expenses'] == 0)).astype(int)
    
    # 2. Missingness as Signal
    high_missing_cols = ['uses_informal_lender', 'uses_friends_family_savings', 'motivation_make_more_money',
                        'funeral_insurance', 'medical_insurance', 'business_age_months', 'future_risk_theft_stock',
                        'has_debit_card', 'has_internet_banking', 'has_loan_account']
    
    X_train['missing_count'] = X_train[high_missing_cols].isnull().sum(axis=1)
    X_test['missing_count'] = X_test[high_missing_cols].isnull().sum(axis=1)
    
    X_train['dont_know_count'] = 0
    X_test['dont_know_count'] = 0
    dont_know_cols = ['perception_insurance_doesnt_cover_losses', 'perception_cannot_afford_insurance',
                     'perception_insurance_companies_dont_insure_businesses_like_yours', 'covid_essential_service',
                     'attitude_more_successful_next_year']
    for col in dont_know_cols:
        if col in X_train.columns:
            X_train['dont_know_count'] += (X_train[col].astype(str).str.contains("Don't know|Don.t know", na=False)).astype(int)
            X_test['dont_know_count'] += (X_test[col].astype(str).str.contains("Don't know|Don.t know", na=False)).astype(int)
    
    # 3. Currency Normalization
    currency_cols = ['personal_income', 'business_expenses', 'business_turnover']
    
    country_stats = {}
    for country in X_train['country'].unique():
        country_mask = X_train['country'] == country
        country_stats[country] = {}
        for col in currency_cols:
            median_val = X_train.loc[country_mask, col].median()
            std_val = X_train.loc[country_mask, col].std() + 1e-8
            country_stats[country][col] = {'median': median_val, 'std': std_val}
    
    def normalize_currency(df, stats):
        df_norm = df.copy()
        for country in df['country'].unique():
            country_mask = df['country'] == country
            for col in currency_cols:
                if col in df.columns and country in stats:
                    median_val = stats[country][col]['median']
                    std_val = stats[country][col]['std']
                    df_norm.loc[country_mask, col] = (df.loc[country_mask, col] - median_val) / std_val
        return df_norm
    
    X_train = normalize_currency(X_train, country_stats)
    X_test = normalize_currency(X_test, country_stats)
    
    for col in currency_cols:
        if col in X_train.columns:
            X_train = X_train.rename(columns={col: col + '_norm'})
            X_test = X_test.rename(columns={col: col + '_norm'})
    
    # 4. Financial ratios
    X_train['survival_ratio'] = X_train['business_turnover_norm'] / (X_train['business_expenses_norm'] + 1e-8)
    X_test['survival_ratio'] = X_test['business_turnover_norm'] / (X_test['business_expenses_norm'] + 1e-8)
    
    X_train['profit_margin'] = X_train['business_turnover_norm'] - X_train['business_expenses_norm']
    X_test['profit_margin'] = X_test['business_turnover_norm'] - X_test['business_expenses_norm']
    
    X_train['income_to_turnover'] = X_train['personal_income_norm'] / (X_train['business_turnover_norm'] + 1e-8)
    X_test['income_to_turnover'] = X_test['personal_income_norm'] / (X_test['business_turnover_norm'] + 1e-8)
    
    # Log transforms
    for col in ['personal_income_norm', 'business_expenses_norm', 'business_turnover_norm']:
        X_train[col + '_log'] = np.log1p(X_train[col].clip(lower=0))
        X_test[col + '_log'] = np.log1p(X_test[col].clip(lower=0))
    
    # 5. Financial Inclusion
    service_cols = ['has_mobile_money', 'has_internet_banking', 'has_debit_card']
    for col in service_cols:
        X_train[col] = X_train[col].fillna('Unknown')
        X_test[col] = X_test[col].fillna('Unknown')
        X_train[col + '_binary'] = (X_train[col] == 'Have now').astype(int)
        X_test[col + '_binary'] = (X_test[col] == 'Have now').astype(int)
    
    X_train['financial_inclusion_score'] = X_train['has_mobile_money_binary'] + X_train['has_internet_banking_binary'] + X_train['has_debit_card_binary']
    X_test['financial_inclusion_score'] = X_test['has_mobile_money_binary'] + X_test['has_internet_banking_binary'] + X_test['has_debit_card_binary']
    
    # 6. Risk Features
    risk_cols = ['future_risk_theft_stock', 'has_insurance']
    for col in risk_cols:
        X_train[col] = X_train[col].fillna('Unknown')
        X_test[col] = X_test[col].fillna('Unknown')
        X_train[col + '_binary'] = (X_train[col] == 'Yes').astype(int)
        X_test[col + '_binary'] = (X_test[col] == 'Yes').astype(int)
    
    X_train['risk_exposure'] = X_train['future_risk_theft_stock_binary'] * (1 - X_train['has_insurance_binary'])
    X_test['risk_exposure'] = X_test['future_risk_theft_stock_binary'] * (1 - X_test['has_insurance_binary'])
    
    # 7. Strong Signal Features
    X_train['keeps_financial_records'] = X_train['keeps_financial_records'].fillna('Unknown')
    X_test['keeps_financial_records'] = X_test['keeps_financial_records'].fillna('Unknown')
    financial_records_map = {'No': 0, 'Yes, sometimes': 1, 'Yes, always': 2, 'Unknown': -1}
    X_train['financial_records_ordinal'] = X_train['keeps_financial_records'].map(financial_records_map).fillna(-1)
    X_test['financial_records_ordinal'] = X_test['keeps_financial_records'].map(financial_records_map).fillna(-1)
    
    X_train['has_insurance_ordinal'] = (X_train['has_insurance'] == 'Yes').astype(int)
    X_test['has_insurance_ordinal'] = (X_test['has_insurance'] == 'Yes').astype(int)
    
    X_train['has_loan_account_ordinal'] = (X_train['has_loan_account'] == 'Have now').astype(int)
    X_test['has_loan_account_ordinal'] = (X_test['has_loan_account'] == 'Have now').astype(int)
    
    X_train['income_tax_compliant'] = (X_train['compliance_income_tax'] == 'Yes').astype(int)
    X_test['income_tax_compliant'] = (X_test['compliance_income_tax'] == 'Yes').astype(int)
    
    country_map = {'eswatini': 3, 'malawi': 2, 'zimbabwe': 1, 'lesotho': 0}
    X_train['country_ordinal'] = X_train['country'].map(country_map).fillna(0)
    X_test['country_ordinal'] = X_test['country'].map(country_map).fillna(0)
    
    X_train['financial_health_score'] = (
        X_train['financial_records_ordinal'] + 
        X_train['has_insurance_ordinal'] * 3 + 
        X_train['has_loan_account_ordinal'] * 3 + 
        X_train['income_tax_compliant'] * 2 +
        X_train['financial_inclusion_score']
    )
    X_test['financial_health_score'] = (
        X_test['financial_records_ordinal'] + 
        X_test['has_insurance_ordinal'] * 3 + 
        X_test['has_loan_account_ordinal'] * 3 + 
        X_test['income_tax_compliant'] * 2 +
        X_test['financial_inclusion_score']
    )
    
    # Age Features
    X_train['owner_age_ordinal'] = pd.cut(X_train['owner_age'], bins=[0, 25, 35, 45, 55, 120], labels=[0, 1, 2, 3, 4]).astype(float)
    X_test['owner_age_ordinal'] = pd.cut(X_test['owner_age'], bins=[0, 25, 35, 45, 55, 120], labels=[0, 1, 2, 3, 4]).astype(float)
    
    X_train['biz_age_ordinal'] = pd.cut(X_train['business_age_years'], bins=[-1, 1, 3, 5, 10, 100], labels=[0, 1, 2, 3, 4]).astype(float)
    X_test['biz_age_ordinal'] = pd.cut(X_test['business_age_years'], bins=[-1, 1, 3, 5, 10, 100], labels=[0, 1, 2, 3, 4]).astype(float)
    
    # Feature lists
    num_cols_norm = [col + '_norm' for col in currency_cols] + ['owner_age', 'business_age_years', 'business_age_months']
    
    num_features = num_cols_norm + [
        'survival_ratio', 'profit_margin', 'income_to_turnover',
        'financial_inclusion_score', 'risk_exposure',
        'financial_records_ordinal', 'has_insurance_ordinal', 'has_loan_account_ordinal',
        'income_tax_compliant', 'country_ordinal', 'financial_health_score',
        'owner_age_ordinal', 'biz_age_ordinal',
        'expenses_gt_turnover', 'very_old_owner', 'biz_age_gt_owner_age',
        'zero_turnover_with_expenses', 'zero_income_expenses',
        'missing_count', 'dont_know_count'
    ] + [col + '_log' for col in ['personal_income_norm', 'business_expenses_norm', 'business_turnover_norm']]
    
    cat_features = [col for col in X_train.columns if 
                   col not in num_features + ['ID', 'Target'] + service_cols + risk_cols + 
                   [col + '_binary' for col in service_cols] + [col + '_binary' for col in risk_cols] +
                   ['keeps_financial_records', 'has_insurance', 'has_loan_account', 'compliance_income_tax', 'country']]
    
    for col in cat_features:
        X_train[col] = X_train[col].astype(str).fillna('Unknown')
        X_test[col] = X_test[col].astype(str).fillna('Unknown')
    
    numerical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median'))])
    categorical_transformer = Pipeline(steps=[('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))])
    
    preprocessor = ColumnTransformer(
        transformers=[('num', numerical_transformer, num_features), ('cat', categorical_transformer, cat_features)],
        remainder='drop'
    )
    
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    print(f"Total features: {X_train_processed.shape[1]}")
    
    return X_train_processed, y_train, X_test_processed, preprocessor

def train_ensemble(X_train, y_train):
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_train)
    
    class_counts = np.bincount(y_encoded)
    total_samples = len(y_encoded)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights[0] *= 4.0
    weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("\n--- Training XGBoost ---")
    xgb_oof = np.zeros((len(X_train), 3))
    xgb_models = []
    xgb_f1_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_encoded)):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        y_fold_train, y_fold_val = y_encoded[train_idx], y_encoded[val_idx]
        
        model = xgb.XGBClassifier(
            objective='multi:softprob', num_class=3, n_estimators=600, max_depth=8,
            learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.15, reg_lambda=0.15, min_child_weight=3,
            random_state=42, n_jobs=-1, eval_metric='mlogloss'
        )
        model.fit(X_fold_train, y_fold_train, verbose=False)
        
        xgb_oof[val_idx] = model.predict_proba(X_fold_val)
        y_pred = model.predict(X_fold_val)
        f1 = f1_score(y_fold_val, y_pred, average='macro')
        xgb_f1_scores.append(f1)
        xgb_models.append(model)
        print(f'XGBoost Fold {fold+1} F1: {f1:.4f}')
    
    print(f'XGBoost Average F1: {np.mean(xgb_f1_scores):.4f}')
    
    print("\n--- Training LightGBM ---")
    lgb_oof = np.zeros((len(X_train), 3))
    lgb_models = []
    lgb_f1_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_encoded)):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        y_fold_train, y_fold_val = y_encoded[train_idx], y_encoded[val_idx]
        
        model = lgb.LGBMClassifier(
            objective='multiclass', num_class=3, metric='multi_logloss', boosting_type='gbdt',
            n_estimators=1200, max_depth=12, learning_rate=0.025, subsample=0.85,
            colsample_bytree=0.85, reg_alpha=0.15, reg_lambda=0.15, min_split_gain=0.0,
            min_child_weight=3, min_child_samples=15, class_weight=weight_dict,
            random_state=42, n_jobs=-1, verbose=-1
        )
        model.fit(X_fold_train, y_fold_train)
        
        lgb_oof[val_idx] = model.predict_proba(X_fold_val)
        y_pred = model.predict(X_fold_val)
        f1 = f1_score(y_fold_val, y_pred, average='macro')
        lgb_f1_scores.append(f1)
        lgb_models.append(model)
        print(f'LightGBM Fold {fold+1} F1: {f1:.4f}')
    
    print(f'LightGBM Average F1: {np.mean(lgb_f1_scores):.4f}')
    
    return xgb_models, lgb_models, xgb_oof, lgb_oof, label_encoder

def optimize_and_predict(xgb_models, lgb_models, xgb_oof, lgb_oof, X_test, y_train, label_encoder):
    y_encoded = label_encoder.transform(y_train)
    
    print("\n--- Optimizing Ensemble ---")
    best_f1 = 0
    best_weights = (0.5, 0.5)
    best_threshold = 0.5
    
    for w_xgb in np.arange(0.2, 0.8, 0.05):
        w_lgb = 1 - w_xgb
        ensemble_proba = w_xgb * xgb_oof + w_lgb * lgb_oof
        
        for threshold in np.arange(0.3, 0.8, 0.02):
            modified_proba = ensemble_proba.copy()
            high_idx = list(label_encoder.classes_).index('High')
            high_probs = modified_proba[:, high_idx]
            mask = high_probs < threshold
            modified_proba[mask, high_idx] = 0
            row_sums = modified_proba.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            modified_proba = modified_proba / row_sums
            y_pred = np.argmax(modified_proba, axis=1)
            f1 = f1_score(y_encoded, y_pred, average='macro')
            
            if f1 > best_f1:
                best_f1 = f1
                best_weights = (w_xgb, w_lgb)
                best_threshold = threshold
    
    print(f"Best ensemble: XGB={best_weights[0]:.2f}, LGB={best_weights[1]:.2f}, threshold={best_threshold:.2f}")
    print(f"Best CV F1: {best_f1:.4f}")
    
    xgb_test_proba = np.mean([m.predict_proba(X_test) for m in xgb_models], axis=0)
    lgb_test_proba = np.mean([m.predict_proba(X_test) for m in lgb_models], axis=0)
    
    final_proba = best_weights[0] * xgb_test_proba + best_weights[1] * lgb_test_proba
    
    modified_proba = final_proba.copy()
    high_idx = list(label_encoder.classes_).index('High')
    mask = modified_proba[:, high_idx] < best_threshold
    modified_proba[mask, high_idx] = 0
    row_sums = modified_proba.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    modified_proba = modified_proba / row_sums
    y_pred = np.argmax(modified_proba, axis=1)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    return y_pred_labels, best_f1

def main():
    print("Loading data...")
    train_df, test_df = load_data()
    
    print("\nPreprocessing with enhanced features...")
    X_train, y_train, X_test, preprocessor = preprocess_data_enhanced(train_df, test_df)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    
    xgb_models, lgb_models, xgb_oof, lgb_oof, label_encoder = train_ensemble(X_train, y_train)
    
    predictions, best_f1 = optimize_and_predict(xgb_models, lgb_models, xgb_oof, lgb_oof, X_test, y_train, label_encoder)
    
    submission = pd.DataFrame({'ID': test_df['ID'], 'Target': predictions})
    submission.to_csv(os.path.join(OUTPUT_DIR, 'submission_enhanced.csv'), index=False)
    print(f"\nSubmission saved!")
    print(f"\nPrediction distribution:")
    print(pd.Series(predictions).value_counts())
    
    print(f"\n*** FINAL CV F1: {best_f1:.4f} ***")
    
    joblib.dump(xgb_models, os.path.join(MODEL_DIR, 'xgb_enhanced_models.pkl'))
    joblib.dump(lgb_models, os.path.join(MODEL_DIR, 'lgb_enhanced_models.pkl'))
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, 'preprocessor_enhanced.pkl'))

if __name__ == "__main__":
    main()
