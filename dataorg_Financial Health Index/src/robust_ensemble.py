import pandas as pd
import numpy as np
import os
import re
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings
import joblib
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

def unicode_normalize(text):
    if pd.isna(text):
        return 'Unknown'
    return pd.api.types.infer_dtype([text])

def canonize_text(text):
    if pd.isna(text):
        return 'Unknown'
    text = str(text)
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r" Dont't", " Don't", text)
    text = re.sub(r"dont", "don't", text, flags=re.IGNORECASE)
    text = re.sub(r"  +", " ", text).strip()
    return text if text else 'Unknown'

def preprocess_with_nfkc(train_df, test_df):
    X_train = train_df.drop('Target', axis=1).copy()
    y_train = train_df['Target']
    X_test = test_df.copy()
    
    # Unicode canonization for all categorical columns
    cat_cols = X_train.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        X_train[col] = X_train[col].apply(canonize_text)
        X_test[col] = X_test[col].apply(canonize_text)
    
    return X_train, y_train, X_test

def create_features(X_train, X_test):
    # Logical Inconsistency Features
    X_train['expenses_gt_turnover'] = (X_train['business_expenses'] > X_train['business_turnover']).astype(int)
    X_test['expenses_gt_turnover'] = (X_test['business_expenses'] > X_test['business_turnover']).astype(int)
    
    X_train['very_old_owner'] = (X_train['owner_age'] > 80).astype(int)
    X_test['very_old_owner'] = (X_test['owner_age'] > 80).astype(int)
    
    X_train['zero_turnover_with_expenses'] = ((X_train['business_turnover'] == 0) & (X_train['business_expenses'] > 0)).astype(int)
    X_test['zero_turnover_with_expenses'] = ((X_test['business_turnover'] == 0) & (X_test['business_expenses'] > 0)).astype(int)
    
    # Missingness as Signal
    high_missing_cols = ['uses_informal_lender', 'uses_friends_family_savings', 'motivation_make_more_money',
                        'funeral_insurance', 'medical_insurance', 'business_age_months', 'future_risk_theft_stock',
                        'has_debit_card', 'has_internet_banking', 'has_loan_account']
    X_train['missing_count'] = X_train[high_missing_cols].isnull().sum(axis=1)
    X_test['missing_count'] = X_test[high_missing_cols].isnull().sum(axis=1)
    
    # Currency Normalization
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
    
    # Financial ratios
    X_train['survival_ratio'] = X_train['business_turnover_norm'] / (X_train['business_expenses_norm'] + 1e-8)
    X_test['survival_ratio'] = X_test['business_turnover_norm'] / (X_test['business_expenses_norm'] + 1e-8)
    
    X_train['profit_margin'] = X_train['business_turnover_norm'] - X_train['business_expenses_norm']
    X_test['profit_margin'] = X_test['business_turnover_norm'] - X_test['business_expenses_norm']
    
    for col in ['personal_income_norm', 'business_expenses_norm', 'business_turnover_norm']:
        X_train[col + '_log'] = np.log1p(X_train[col].clip(lower=0))
        X_test[col + '_log'] = np.log1p(X_test[col].clip(lower=0))
    
    # Financial Inclusion
    for col in ['has_mobile_money', 'has_internet_banking', 'has_debit_card']:
        X_train[col] = X_train[col].fillna('Unknown')
        X_test[col] = X_test[col].fillna('Unknown')
        X_train[col + '_binary'] = (X_train[col] == 'Have now').astype(int)
        X_test[col + '_binary'] = (X_test[col] == 'Have now').astype(int)
    
    X_train['financial_inclusion_score'] = X_train['has_mobile_money_binary'] + X_train['has_internet_banking_binary'] + X_train['has_debit_card_binary']
    X_test['financial_inclusion_score'] = X_test['has_mobile_money_binary'] + X_test['has_internet_banking_binary'] + X_test['has_debit_card_binary']
    
    # Strong Signal Features
    X_train['keeps_financial_records'] = X_train['keeps_financial_records'].fillna('Unknown')
    X_test['keeps_financial_records'] = X_test['keeps_financial_records'].fillna('Unknown')
    financial_records_map = {'No': 0, 'Yes, sometimes': 1, 'Yes, always': 2, 'Unknown': -1}
    X_train['financial_records_ordinal'] = X_train['keeps_financial_records'].map(financial_records_map).fillna(-1)
    X_test['financial_records_ordinal'] = X_test['keeps_financial_records'].map(financial_records_map).fillna(-1)
    
    X_train['has_insurance_ordinal'] = (X_train['has_insurance'] == 'Yes').astype(int)
    X_test['has_insurance_ordinal'] = (X_test['has_insurance'] == 'Yes').astype(int)
    
    X_train['has_loan_account_ordinal'] = (X_train['has_loan_account'] == "Don't know").astype(int)
    X_test['has_loan_account_ordinal'] = (X_test['has_loan_account'] == "Don't know").astype(int)
    
    # Fixed loan mapping
    X_train['has_loan_now'] = (X_train['has_loan_account'] == 'Have now').astype(int)
    X_test['has_loan_now'] = (X_test['has_loan_account'] == 'Have now').astype(int)
    
    X_train['income_tax_compliant'] = (X_train['compliance_income_tax'] == 'Yes').astype(int)
    X_test['income_tax_compliant'] = (X_test['compliance_income_tax'] == 'Yes').astype(int)
    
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

def adversarial_validation(X_train_lgb, X_test_lgb, y_train):
    """Drop features that drift between train and test using preprocessed data"""
    import xgboost as xgb
    
    # Combine train and test
    X_combined = np.vstack([X_train_lgb, X_test_lgb])
    y_combined = np.array([0] * len(X_train_lgb) + [1] * len(X_test_lgb))
    
    # Train adversarial model
    adv_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42, n_jobs=-1, enable_categorical=False)
    adv_model.fit(X_combined, y_combined)
    
    # Get feature importances
    importance = pd.DataFrame({
        'feature': [f'f_{i}' for i in range(X_combined.shape[1])],
        'importance': adv_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Drop features with high importance (drifting features)
    drifting_features = importance[importance['importance'] > 0.05]['feature'].tolist()
    drifting_idx = [int(f.split('_')[1]) for f in drifting_features if f.startswith('f_')]
    
    if len(drifting_idx) > 0:
        print(f"Dropping {len(drifting_idx)} drifting features...")
        X_train_lgb = np.delete(X_train_lgb, drifting_idx, axis=1)
        X_test_lgb = np.delete(X_test_lgb, drifting_idx, axis=1)
    
    return X_train_lgb, X_test_lgb

def optimize_class_multipliers(proba, y_true, label_encoder):
    """Use scipy.optimize.minimize to find optimal class multipliers"""
    y_encoded = label_encoder.transform(y_true)
    n_classes = proba.shape[1]
    
    def objective(multipliers):
        multipliers = np.array(multipliers)
        adjusted_proba = proba * multipliers
        adjusted_proba = adjusted_proba / adjusted_proba.sum(axis=1, keepdims=True)
        preds = np.argmax(adjusted_proba, axis=1)
        return -f1_score(y_encoded, preds, average='macro')
    
    # Initial multipliers (all ones)
    x0 = np.ones(n_classes)
    
    # Bounds: multipliers between 0.5 and 5
    bounds = [(0.5, 5.0)] * n_classes
    
    result = minimize(objective, x0, method='Nelder-Mead', options={'maxiter': 500})
    
    return result.x

def optimize_threshold_only(proba, y_true, label_encoder):
    """Alternative: optimize just threshold for High class"""
    y_encoded = label_encoder.transform(y_true)
    
    best_f1 = 0
    best_threshold = 0.5
    best_multipliers = np.ones(3)
    
    for threshold in np.arange(0.3, 0.85, 0.02):
        modified_proba = proba.copy()
        high_idx = list(label_encoder.classes_).index('High')
        high_probs = modified_proba[:, high_idx]
        
        mask = high_probs < threshold
        modified_proba[mask, high_idx] = 0
        
        row_sums = modified_proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        modified_proba = modified_proba / row_sums
        
        preds = np.argmax(modified_proba, axis=1)
        f1 = f1_score(y_encoded, preds, average='macro')
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_multipliers, best_threshold, best_f1

def train_with_seed(X_train, y_train, X_test, seed, n_splits=5):
    """Train models with a specific seed"""
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_train)
    
    # Map target to ordinal [0, 1, 2]
    target_map = {'Low': 0, 'Medium': 1, 'High': 2}
    y_ordinal = np.array([target_map[t] for t in y_train])
    
    class_counts = np.bincount(y_encoded)
    total_samples = len(y_encoded)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights[0] *= 4.0
    weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    
    # Convert to DataFrame if numpy array
    if isinstance(X_train, np.ndarray):
        X_train = pd.DataFrame(X_train)
        X_test = pd.DataFrame(X_test)
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    lgb_oof = np.zeros((len(X_train), 3))
    lgb_models = []
    
    cat_oof = np.zeros((len(X_train), 3))
    cat_models = []
    
    print(f"\n--- Training with seed {seed} ---")
    
    # LightGBM
    lgb_f1_scores = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_encoded)):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_encoded[train_idx], y_encoded[val_idx]
        
        model = lgb.LGBMClassifier(
            objective='multiclass', num_class=3, metric='multi_logloss',
            n_estimators=800, max_depth=10, learning_rate=0.03, subsample=0.85,
            colsample_bytree=0.85, reg_alpha=0.15, reg_lambda=0.15,
            min_child_weight=3, min_child_samples=15, class_weight=weight_dict,
            random_state=seed, n_jobs=-1, verbose=-1
        )
        model.fit(X_tr, y_tr)
        lgb_oof[val_idx] = model.predict_proba(X_val)
        lgb_models.append(model)
        f1 = f1_score(y_val, model.predict(X_val), average='macro')
        lgb_f1_scores.append(f1)
    
    print(f"LightGBM F1: {np.mean(lgb_f1_scores):.4f}")
    
    # CatBoost
    cat_f1_scores = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_encoded)):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_encoded[train_idx], y_encoded[val_idx]
        
        # Fill NaN for CatBoost
        X_tr_cat = X_tr.copy()
        X_val_cat = X_val.copy()
        for col in X_tr_cat.columns:
            if X_tr_cat[col].dtype == 'object':
                X_tr_cat[col] = X_tr_cat[col].fillna('missing').astype(str)
                X_val_cat[col] = X_val_cat[col].fillna('missing').astype(str)
        
        model = CatBoostClassifier(
            iterations=500, depth=8, learning_rate=0.04,
            loss_function='MultiClass', eval_metric='TotalF1:average=Macro',
            class_weights=[class_weights[0], class_weights[1], class_weights[2]],
            random_seed=seed, verbose=False, thread_count=-1
        )
        
        cat_cols = [col for col in X_tr_cat.columns if X_tr_cat[col].dtype == 'object']
        model.fit(X_tr_cat, y_tr, cat_features=cat_cols, verbose=False)
        
        cat_oof[val_idx] = model.predict_proba(X_val_cat)
        cat_models.append(model)
        f1 = f1_score(y_val, model.predict(X_val_cat).flatten(), average='macro')
        cat_f1_scores.append(f1)
    
    print(f"CatBoost F1: {np.mean(cat_f1_scores):.4f}")
    
    # Get test predictions
    lgb_test = np.mean([m.predict_proba(X_test) for m in lgb_models], axis=0)
    
    X_test_cat = X_test.copy()
    for col in X_test_cat.columns:
        if X_test_cat[col].dtype == 'object':
            X_test_cat[col] = X_test_cat[col].fillna('missing').astype(str)
    cat_test = np.mean([m.predict_proba(X_test_cat) for m in cat_models], axis=0)
    
    return lgb_oof, cat_oof, lgb_test, cat_test, label_encoder

def rank_average_ensemble(predictions_list):
    """Rank-average ensemble predictions"""
    n_samples = predictions_list[0].shape[0]
    n_classes = predictions_list[0].shape[1]
    
    ranked = np.zeros((n_samples, n_classes))
    
    for pred in predictions_list:
        for c in range(n_classes):
            ranked[:, c] += pred[:, c].argsort().argsort()
    
    ranked = ranked / len(predictions_list)
    ranked = ranked / ranked.sum(axis=1, keepdims=True)
    
    return ranked

def main():
    print("="*60)
    print("ROBUST ENSEMBLE MODEL")
    print("="*60)
    
    print("\n1. Loading data...")
    train_df, test_df = load_data()
    
    print("\n2. Unicode normalization (NFKC)...")
    X_train, y_train, X_test = preprocess_with_nfkc(train_df, test_df)
    
    print("\n3. Feature engineering...")
    X_train, X_test = create_features(X_train, X_test)
    
    # Prepare features for models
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
                'keeps_financial_records', 'has_loan_account', 'compliance_income_tax', 'country',
                'attitude_stable_business_environment', 'attitude_worried_shutdown', 'perception_insurance_important',
                'current_problem_cash_flow', 'has_cellphone', 'offers_credit_to_customers']
    
    cat_features = [col for col in cat_cols if col in X_train.columns]
    
    for col in cat_features:
        X_train[col] = X_train[col].astype(str).fillna('Unknown')
        X_test[col] = X_test[col].astype(str).fillna('Unknown')
    
    # Prepare data for LightGBM (needs encoding)
    numerical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median'))])
    categorical_transformer = Pipeline(steps=[('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))])
    
    preprocessor = ColumnTransformer(
        transformers=[('num', numerical_transformer, num_features), ('cat', categorical_transformer, cat_features)],
        remainder='drop'
    )
    
    X_train_lgb = preprocessor.fit_transform(X_train)
    X_test_lgb = preprocessor.transform(X_test)
    
    print("\n4. Adversarial validation to drop drifting features...")
    X_train_lgb, X_test_lgb = adversarial_validation(X_train_lgb, X_test_lgb, y_train)
    
    print(f"\nFeatures after adversarial filtering: {X_train_lgb.shape[1]}")
    
    print("\n5. Multi-seed ordinal ensembling...")
    
    all_lgb_oof = []
    all_cat_oof = []
    all_lgb_test = []
    all_cat_test = []
    
    for seed in SEEDS:
        lgb_oof, cat_oof, lgb_test, cat_test, label_encoder = train_with_seed(
            X_train_lgb, y_train, X_test_lgb, seed, n_splits=5
        )
        all_lgb_oof.append(lgb_oof)
        all_cat_oof.append(cat_oof)
        all_lgb_test.append(lgb_test)
        all_cat_test.append(cat_test)
    
    # Average OOF predictions across seeds
    avg_lgb_oof = np.mean(all_lgb_oof, axis=0)
    avg_cat_oof = np.mean(all_cat_oof, axis=0)
    
    print("\n6. Optimizing class multipliers...")
    
    # Try both methods and pick better
    multipliers_th, threshold_th, f1_th = optimize_threshold_only(avg_lgb_oof, y_train, label_encoder)
    multipliers_opt = optimize_class_multipliers(avg_lgb_oof, y_train, label_encoder)
    
    adjusted = avg_lgb_oof * multipliers_opt
    adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)
    f1_opt = f1_score(label_encoder.transform(y_train), np.argmax(adjusted, axis=1), average='macro')
    
    print(f"Threshold optimization F1: {f1_th:.4f}")
    print(f"Multiplier optimization F1: {f1_opt:.4f}")
    
    if f1_opt > f1_th:
        best_multipliers = multipliers_opt
        best_f1 = f1_opt
        use_multipliers = True
    else:
        best_multipliers = multipliers_th
        best_f1 = f1_th
        use_multipliers = False
    
    print(f"Best CV F1: {best_f1:.4f}")
    print(f"Multipliers: {best_multipliers}")
    
    print("\n7. Building rank-averaged ensemble...")
    
    # Average test predictions across seeds
    avg_lgb_test = np.mean(all_lgb_test, axis=0)
    avg_cat_test = np.mean(all_cat_test, axis=0)
    
    # Rank-average LightGBM and CatBoost
    ensemble_test = rank_average_ensemble([avg_lgb_test, avg_cat_test])
    
    # Apply multipliers
    if use_multipliers:
        ensemble_test = ensemble_test * best_multipliers
        ensemble_test = ensemble_test / ensemble_test.sum(axis=1, keepdims=True)
    
    # If using threshold method
    if not use_multipliers:
        threshold = threshold_th
        high_idx = list(label_encoder.classes_).index('High')
        mask = ensemble_test[:, high_idx] < threshold
        ensemble_test[mask, high_idx] = 0
        row_sums = ensemble_test.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        ensemble_test = ensemble_test / row_sums
    
    predictions = label_encoder.inverse_transform(np.argmax(ensemble_test, axis=1))
    
    # Also try ordinal averaging
    target_map = {'Low': 0, 'Medium': 1, 'High': 2}
    reverse_map = {0: 'Low', 1: 'Medium', 2: 'High'}
    
    # Ordinal averaging
    ordinal_preds = []
    for i in range(len(SEEDS) * 2):
        if i < len(SEEDS):
            preds = np.argmax(all_lgb_test[i], axis=1)
        else:
            preds = np.argmax(all_cat_test[i - len(SEEDS)], axis=1)
        ordinal_preds.append(preds)
    
    avg_ordinal = np.mean(ordinal_preds, axis=0)
    rounded_ordinal = np.round(avg_ordinal).astype(int).clip(0, 2)
    ordinal_predictions = [reverse_map[p] for p in rounded_ordinal]
    
    # Use better of rank-averaged or ordinal
    print("\n8. Final predictions...")
    print(f"Rank-averaged distribution: {pd.Series(predictions).value_counts().to_dict()}")
    print(f"Ordinal distribution: {pd.Series(ordinal_predictions).value_counts().to_dict()}")
    
    # Save both
    submission = pd.DataFrame({'ID': test_df['ID'], 'Target': predictions})
    submission.to_csv(os.path.join(OUTPUT_DIR, 'submission_robust.csv'), index=False)
    
    submission_ordinal = pd.DataFrame({'ID': test_df['ID'], 'Target': ordinal_predictions})
    submission_ordinal.to_csv(os.path.join(OUTPUT_DIR, 'submission_ordinal.csv'), index=False)
    
    print(f"\n*** Best CV F1: {best_f1:.4f} ***")
    print("Submissions saved!")

if __name__ == "__main__":
    import unicodedata
    main()
