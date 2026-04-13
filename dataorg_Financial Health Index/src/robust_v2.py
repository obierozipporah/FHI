import pandas as pd
import numpy as np
import os
import re
import unicodedata
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

TRAIN_PATH = 'data/raw/Train.csv'
TEST_PATH = 'data/raw/Test.csv'
OUTPUT_DIR = 'outputs'
MODEL_DIR = 'models'

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

SEEDS = [1, 78, 93, 225]

def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, test_df

def canonize_text(text):
    if pd.isna(text):
        return 'Unknown'
    text = str(text)
    text = unicodedata.normalize('NFKC', text)
    text = text.lower().replace("don't", "dont").replace("dont", "dontknow")
    text = re.sub(r"  +", " ", text).strip()
    return text if text else 'Unknown'

def preprocess_with_nfkc(train_df, test_df):
    X_train = train_df.drop('Target', axis=1).copy()
    y_train = train_df['Target']
    X_test = test_df.copy()
    
    cat_cols = X_train.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        X_train[col] = X_train[col].apply(canonize_text)
        X_test[col] = X_test[col].apply(canonize_text)
    
    return X_train, y_train, X_test

def create_features(X_train, X_test):
    X_train['expenses_gt_turnover'] = (X_train['business_expenses'] > X_train['business_turnover']).astype(int)
    X_test['expenses_gt_turnover'] = (X_test['business_expenses'] > X_test['business_turnover']).astype(int)
    
    X_train['very_old_owner'] = (X_train['owner_age'] > 80).astype(int)
    X_test['very_old_owner'] = (X_test['owner_age'] > 80).astype(int)
    
    X_train['zero_turnover_with_expenses'] = ((X_train['business_turnover'] == 0) & (X_train['business_expenses'] > 0)).astype(int)
    X_test['zero_turnover_with_expenses'] = ((X_test['business_turnover'] == 0) & (X_test['business_expenses'] > 0)).astype(int)
    
    high_missing_cols = ['uses_informal_lender', 'uses_friends_family_savings', 'motivation_make_more_money',
                        'funeral_insurance', 'medical_insurance', 'business_age_months', 'future_risk_theft_stock',
                        'has_debit_card', 'has_internet_banking', 'has_loan_account']
    X_train['missing_count'] = X_train[high_missing_cols].isnull().sum(axis=1)
    X_test['missing_count'] = X_test[high_missing_cols].isnull().sum(axis=1)
    
    currency_cols = ['personal_income', 'business_expenses', 'business_turnover']
    country_stats = {}
    for country in X_train['country'].unique():
        country_mask = X_train['country'] == country
        country_stats[country] = {}
        for col in currency_cols:
            median_val = X_train.loc[country_mask, col].median()
            std_val = X_train.loc[country_mask, col].std() + 1e-8
            country_stats[country][col] = {'median': median_val, 'std': std_val}
    
    for country in X_train['country'].unique():
        for col in currency_cols:
            mask_train = X_train['country'] == country
            mask_test = X_test['country'] == country
            median_val = country_stats[country][col]['median']
            std_val = country_stats[country][col]['std']
            X_train.loc[mask_train, col] = (X_train.loc[mask_train, col] - median_val) / std_val
            X_test.loc[mask_test, col] = (X_test.loc[mask_test, col] - median_val) / std_val
    
    for col in currency_cols:
        X_train = X_train.rename(columns={col: col + '_norm'})
        X_test = X_test.rename(columns={col: col + '_norm'})
    
    X_train['survival_ratio'] = X_train['business_turnover_norm'] / (X_train['business_expenses_norm'] + 1e-8)
    X_test['survival_ratio'] = X_test['business_turnover_norm'] / (X_test['business_expenses_norm'] + 1e-8)
    
    X_train['profit_margin'] = X_train['business_turnover_norm'] - X_train['business_expenses_norm']
    X_test['profit_margin'] = X_test['business_turnover_norm'] - X_test['business_expenses_norm']
    
    for col in ['personal_income_norm', 'business_expenses_norm', 'business_turnover_norm']:
        X_train[col + '_log'] = np.log1p(X_train[col].clip(lower=0))
        X_test[col + '_log'] = np.log1p(X_test[col].clip(lower=0))
    
    for col in ['has_mobile_money', 'has_internet_banking', 'has_debit_card']:
        X_train[col] = X_train[col].fillna('Unknown')
        X_test[col] = X_test[col].fillna('Unknown')
        X_train[col + '_binary'] = (X_train[col].str.contains('have now', na=False)).astype(int)
        X_test[col + '_binary'] = (X_test[col].str.contains('have now', na=False)).astype(int)
    
    X_train['financial_inclusion_score'] = X_train['has_mobile_money_binary'] + X_train['has_internet_banking_binary'] + X_train['has_debit_card_binary']
    X_test['financial_inclusion_score'] = X_test['has_mobile_money_binary'] + X_test['has_internet_banking_binary'] + X_test['has_debit_card_binary']
    
    X_train['keeps_financial_records'] = X_train['keeps_financial_records'].fillna('unknown')
    X_test['keeps_financial_records'] = X_test['keeps_financial_records'].fillna('unknown')
    financial_records_map = {'no': 0, 'yes, sometimes': 1, 'yes, always': 2, 'unknown': -1}
    X_train['financial_records_ordinal'] = X_train['keeps_financial_records'].map(financial_records_map).fillna(-1)
    X_test['financial_records_ordinal'] = X_test['keeps_financial_records'].map(financial_records_map).fillna(-1)
    
    X_train['has_insurance_ordinal'] = (X_train['has_insurance'].str.lower() == 'yes').astype(int)
    X_test['has_insurance_ordinal'] = (X_test['has_insurance'].str.lower() == 'yes').astype(int)
    
    X_train['has_loan_now'] = (X_train['has_loan_account'].str.lower() == 'have now').astype(int)
    X_test['has_loan_now'] = (X_test['has_loan_account'].str.lower() == 'have now').astype(int)
    
    X_train['income_tax_compliant'] = (X_train['compliance_income_tax'].str.lower() == 'yes').astype(int)
    X_test['income_tax_compliant'] = (X_test['compliance_income_tax'].str.lower() == 'yes').astype(int)
    
    country_map = {'eswatini': 3, 'malawi': 2, 'zimbabwe': 1, 'lesotho': 0}
    X_train['country_ordinal'] = X_train['country'].map(country_map).fillna(0)
    X_test['country_ordinal'] = X_test['country'].map(country_map).fillna(0)
    
    X_train['financial_health_score'] = (
        X_train['financial_records_ordinal'] + 
        X_train['has_insurance_ordinal'] * 3 + 
        X_train['has_loan_now'] * 3 + 
        X_train['income_tax_compliant'] * 2 +
        X_train['financial_inclusion_score']
    )
    X_test['financial_health_score'] = (
        X_test['financial_records_ordinal'] + 
        X_test['has_insurance_ordinal'] * 3 + 
        X_test['has_loan_now'] * 3 + 
        X_test['income_tax_compliant'] * 2 +
        X_test['financial_inclusion_score']
    )
    
    return X_train, X_test

def optimize_threshold(proba, y_true, label_encoder):
    y_encoded = label_encoder.transform(y_true)
    
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in np.arange(0.3, 0.85, 0.02):
        modified_proba = proba.copy()
        high_idx = list(label_encoder.classes_).index('High')
        mask = modified_proba[:, high_idx] < threshold
        modified_proba[mask, high_idx] = 0
        row_sums = modified_proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        modified_proba = modified_proba / row_sums
        preds = np.argmax(modified_proba, axis=1)
        f1 = f1_score(y_encoded, preds, average='macro')
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1

def train_models(X_train, y_train, X_test, seed):
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_train)
    
    class_counts = np.bincount(y_encoded)
    total_samples = len(y_encoded)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights[0] *= 4.0
    weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    lgb_oof = np.zeros((len(X_train), 3))
    lgb_models = []
    
    cat_oof = np.zeros((len(X_train), 3))
    cat_models = []
    
    print(f"  Seed {seed}:")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_encoded)):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_encoded[train_idx], y_encoded[val_idx]
        
        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            objective='multiclass', num_class=3, metric='multi_logloss',
            n_estimators=800, max_depth=10, learning_rate=0.03, subsample=0.85,
            colsample_bytree=0.85, reg_alpha=0.15, reg_lambda=0.15,
            min_child_weight=3, min_child_samples=15, class_weight=weight_dict,
            random_state=seed, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_tr, y_tr)
        lgb_oof[val_idx] = lgb_model.predict_proba(X_val)
        lgb_models.append(lgb_model)
        
        # CatBoost
        X_tr_cat = X_tr.copy()
        X_val_cat = X_val.copy()
        for col in X_tr_cat.columns:
            if X_tr_cat[col].dtype == 'object':
                X_tr_cat[col] = X_tr_cat[col].fillna('missing').astype(str)
                X_val_cat[col] = X_val_cat[col].fillna('missing').astype(str)
        
        cat_model = CatBoostClassifier(
            iterations=500, depth=8, learning_rate=0.04,
            loss_function='MultiClass',
            class_weights=[class_weights[0], class_weights[1], class_weights[2]],
            random_seed=seed, verbose=False, thread_count=-1
        )
        cat_cols = [col for col in X_tr_cat.columns if X_tr_cat[col].dtype == 'object']
        cat_model.fit(X_tr_cat, y_tr, cat_features=cat_cols, verbose=False)
        cat_oof[val_idx] = cat_model.predict_proba(X_val_cat)
        cat_models.append(cat_model)
    
    lgb_f1 = f1_score(y_encoded, np.argmax(lgb_oof, axis=1), average='macro')
    cat_f1 = f1_score(y_encoded, np.argmax(cat_oof, axis=1), average='macro')
    print(f"    LGB: {lgb_f1:.4f}, CAT: {cat_f1:.4f}")
    
    # Test predictions
    lgb_test = np.mean([m.predict_proba(X_test) for m in lgb_models], axis=0)
    
    X_test_cat = X_test.copy()
    for col in X_test_cat.columns:
        if X_test_cat[col].dtype == 'object':
            X_test_cat[col] = X_test_cat[col].fillna('missing').astype(str)
    cat_test = np.mean([m.predict_proba(X_test_cat) for m in cat_models], axis=0)
    
    return lgb_oof, cat_oof, lgb_test, cat_test, label_encoder

def main():
    print("="*60)
    print("ROBUST ENSEMBLE MODEL v2")
    print("="*60)
    
    train_df, test_df = load_data()
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
    
    # Preprocess with NFKC
    print("\n1. Unicode normalization...")
    X_train, y_train, X_test = preprocess_with_nfkc(train_df, test_df)
    
    # Feature engineering
    print("2. Feature engineering...")
    X_train, X_test = create_features(X_train, X_test)
    
    # Prepare features
    num_cols_norm = ['personal_income_norm', 'business_expenses_norm', 'business_turnover_norm', 
                     'owner_age', 'business_age_years', 'business_age_months']
    
    num_features = num_cols_norm + [
        'survival_ratio', 'profit_margin', 'financial_inclusion_score',
        'financial_records_ordinal', 'has_insurance_ordinal', 'has_loan_now',
        'income_tax_compliant', 'country_ordinal', 'financial_health_score',
        'expenses_gt_turnover', 'very_old_owner', 'zero_turnover_with_expenses',
        'missing_count'
    ] + [col + '_log' for col in ['personal_income_norm', 'business_expenses_norm', 'business_turnover_norm']]
    
    cat_cols = ['has_mobile_money', 'has_internet_banking', 'has_debit_card', 'future_risk_theft_stock', 'has_insurance',
                'keeps_financial_records', 'has_loan_account', 'compliance_income_tax', 'country']
    
    cat_features = [col for col in cat_cols if col in X_train.columns]
    
    for col in cat_features:
        X_train[col] = X_train[col].astype(str).fillna('unknown')
        X_test[col] = X_test[col].astype(str).fillna('unknown')
    
    numerical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median'))])
    categorical_transformer = Pipeline(steps=[('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))])
    
    preprocessor = ColumnTransformer(
        transformers=[('num', numerical_transformer, num_features), ('cat', categorical_transformer, cat_features)],
        remainder='drop'
    )
    
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    X_train_proc = pd.DataFrame(X_train_proc)
    X_test_proc = pd.DataFrame(X_test_proc)
    
    print(f"Features: {X_train_proc.shape[1]}")
    
    # Multi-seed training
    print("\n3. Multi-seed training...")
    all_lgb_oof = []
    all_cat_oof = []
    all_lgb_test = []
    all_cat_test = []
    
    for seed in SEEDS:
        lgb_oof, cat_oof, lgb_test, cat_test, label_encoder = train_models(
            X_train_proc, y_train, X_test_proc, seed
        )
        all_lgb_oof.append(lgb_oof)
        all_cat_oof.append(cat_oof)
        all_lgb_test.append(lgb_test)
        all_cat_test.append(cat_test)
    
    # Average across seeds
    print("\n4. Averaging predictions...")
    avg_lgb_oof = np.mean(all_lgb_oof, axis=0)
    avg_cat_oof = np.mean(all_cat_oof, axis=0)
    avg_lgb_test = np.mean(all_lgb_test, axis=0)
    avg_cat_test = np.mean(all_cat_test, axis=0)
    
    # Find best ensemble weights
    print("\n5. Optimizing ensemble weights...")
    best_f1 = 0
    best_w = 0.5
    best_th = 0.5
    
    for w in np.arange(0.1, 0.9, 0.1):
        ens_oof = w * avg_lgb_oof + (1-w) * avg_cat_oof
        th, f1 = optimize_threshold(ens_oof, y_train, label_encoder)
        if f1 > best_f1:
            best_f1 = f1
            best_w = w
            best_th = th
    
    print(f"Best: LGB={best_w:.1f}, CAT={1-best_w:.1f}, th={best_th:.2f}, F1={best_f1:.4f}")
    
    # Final predictions
    print("\n6. Generating predictions...")
    final_proba = best_w * avg_lgb_test + (1-best_w) * avg_cat_test
    
    modified = final_proba.copy()
    high_idx = list(label_encoder.classes_).index('High')
    mask = modified[:, high_idx] < best_th
    modified[mask, high_idx] = 0
    row_sums = modified.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    modified = modified / row_sums
    
    predictions = label_encoder.inverse_transform(np.argmax(modified, axis=1))
    
    # Save
    submission = pd.DataFrame({'ID': test_df['ID'], 'Target': predictions})
    submission.to_csv(os.path.join(OUTPUT_DIR, 'submission_robust.csv'), index=False)
    
    print(f"\nPrediction distribution:")
    print(pd.Series(predictions).value_counts())
    print(f"\n*** FINAL CV F1: {best_f1:.4f} ***")

if __name__ == "__main__":
    main()
