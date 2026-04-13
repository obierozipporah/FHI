import joblib
import numpy as np

# Load the preprocessor
preprocessor = joblib.load('models/preprocessor.pkl')

print("Preprocessor type:", type(preprocessor))
print("Preprocessor:", preprocessor)

# Check transformers
if hasattr(preprocessor, 'transformers_'):
    print("\nTransformers:")
    for i, (name, trans, columns) in enumerate(preprocessor.transformers_):
        print(f"  {i}: {name}")
        print(f"      Columns: {columns}")
        print(f"      Transformer: {trans}")

# Check if it's fitted
if hasattr(preprocessor, 'fit_transform'):
    print("\nPreprocessor appears to be fitted")

# Let's see what feature names it expects
try:
    # Try to get feature names out
    if hasattr(preprocessor, 'get_feature_names_out'):
        feature_names = preprocessor.get_feature_names_out()
        print(f"\nFeature names out ({len(feature_names)}):")
        for i, name in enumerate(feature_names[:20]):
            print(f"  {i}: {name}")
        if len(feature_names) > 20:
            print("  ...")
            for i, name in enumerate(feature_names[-5:], start=len(feature_names)-5):
                print(f"  {i}: {name}")
    else:
        print("\nNo get_feature_names_out method")
except Exception as e:
    print(f"\nError getting feature names: {e}")

# Let's see what the preprocessor was fitted on by checking the columns in transformers
print("\n=== EXPECTED INPUT COLUMNS ===")
expected_columns = []
for name, trans, columns in preprocessor.transformers_:
    expected_columns.extend(columns)
    print(f"{name}: {columns}")

print(f"\nTotal expected columns: {len(expected_columns)}")
print("Expected columns:", expected_columns)

# Now let's check what columns we have in the training data after our manual processing
import pandas as pd
train_df = pd.read_csv('data/raw/Train.csv')
X = train_df.drop(['ID', 'Target'], axis=1)
print(f"\nTraining data features shape: {X.shape}")
print(f"Training data columns: {list(X.columns)}")