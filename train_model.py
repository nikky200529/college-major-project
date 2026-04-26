"""
One-time script to train the model and save MIPML.pkl
Run this ONCE before launching the Streamlit app:
    python train_model.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle as pkl

# Load data
ins_data = pd.read_csv('insurance.csv')

# Encode categorical columns (same mapping as the notebook)
ins_data.replace({'sex':    {'female': 0, 'male': 1}},   inplace=True)
ins_data.replace({'smoker': {'no': 0, 'yes': 1}},        inplace=True)
ins_data.replace({'region': {'southeast': 0, 'southwest': 1,
                             'northeast': 2, 'northwest': 3}}, inplace=True)

# Split features / target
input_data  = ins_data.drop(columns='charges')
output_data = ins_data['charges']

# Train / test split
input_train, input_test, output_train, output_test = \
    train_test_split(input_data, output_data, test_size=0.2, random_state=42)

# Train model (same hyper-params as the notebook)
model = RandomForestRegressor(n_estimators=100, max_depth=7, random_state=42)
model.fit(input_train, output_train)

# Evaluate
from sklearn.metrics import r2_score
preds = model.predict(input_test)
print(f"R² score on test set: {r2_score(output_test, preds):.4f}")

# Save
pkl.dump(model, open('MIPML.pkl', 'wb'))
print("✅ Model saved to MIPML.pkl")
