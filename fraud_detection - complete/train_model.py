import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# 1. Load your dataset
df = pd.read_csv('dataset.csv')

# 2. Encode categorical data
label_encoder = LabelEncoder()
df['type'] = label_encoder.fit_transform(df['type'])

# Drop non-numeric columns like 'nameOrig' and 'nameDest'
df = df.drop(columns=['nameOrig', 'nameDest'])

# 3. Define feature columns and target column
feature_columns = [
     'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
    'oldbalanceDest', 'newbalanceDest'
]

X = df[feature_columns]  # Features
y = df['isFraud']        # Target

# Handle missing values if any
X = X.fillna(X.mean())

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Standardize the data 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 6A. Train & Evaluate XGBoost
# ==========================================
print("--- Training XGBoost ---")
xgb_model = XGBClassifier(n_estimators=100, random_state=42)
xgb_model.fit(X_train_scaled, y_train)

# Calculate Accuracies
xgb_train_acc = xgb_model.score(X_train_scaled, y_train)
xgb_test_acc = xgb_model.score(X_test_scaled, y_test)

# Predict on test set for deeper metrics
xgb_y_pred = xgb_model.predict(X_test_scaled)

print(f'XGBoost Training Accuracy: {xgb_train_acc:.4f}')
print(f'XGBoost Test Accuracy: {xgb_test_acc:.4f}')
print("\nXGBoost Detailed Metrics:")
print(classification_report(y_test, xgb_y_pred, digits=4))
print("="*40)

# ==========================================
# 6B. Train & Evaluate LightGBM
# ==========================================
print("--- Training LightGBM ---")
lgb_model = LGBMClassifier(n_estimators=100, random_state=42)
lgb_model.fit(X_train_scaled, y_train)

# Calculate Accuracies
lgb_train_acc = lgb_model.score(X_train_scaled, y_train)
lgb_test_acc = lgb_model.score(X_test_scaled, y_test)

# Predict on test set for deeper metrics
lgb_y_pred = lgb_model.predict(X_test_scaled)

print(f'LightGBM Training Accuracy: {lgb_train_acc:.4f}')
print(f'LightGBM Test Accuracy: {lgb_test_acc:.4f}')
print("\nLightGBM Detailed Metrics:")
print(classification_report(y_test, lgb_y_pred, digits=4))
print("="*40)

# ==========================================
# 7. Generate and Save Accuracy Graph
# ==========================================
print("Generating accuracy comparison graph...")

models = ['XGBoost', 'LightGBM']
train_accuracies = [xgb_train_acc, lgb_train_acc]
test_accuracies = [xgb_test_acc, lgb_test_acc]

x = np.arange(len(models))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots(figsize=(8, 6))
rects1 = ax.bar(x - width/2, train_accuracies, width, label='Train Accuracy', color='#3b82f6')
rects2 = ax.bar(x + width/2, test_accuracies, width, label='Test Accuracy', color='#10b981')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Accuracy Scores')
ax.set_title('Model Accuracy Comparison: XGBoost vs LightGBM')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim([0, 1.1]) # Set y-axis to go a bit above 1.0 for visual breathing room
ax.legend(loc='lower right')

# Attach a text label above each bar, displaying its height
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# Save the graph as a PNG file in your project folder
plt.savefig('model_accuracy_comparison.png')
print("Graph saved as 'model_accuracy_comparison.png'")

# Display the graph (optional, comment out if running on a server without a display)
plt.show()

# ==========================================
# 8. Save Models and Components
# ==========================================
joblib.dump(xgb_model, 'model/xgboost_fraud_model.pkl')
joblib.dump(lgb_model, 'model/lightgbm_fraud_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(label_encoder, 'model/type_encoder.pkl')

print("\nModels and necessary components have been saved successfully!")