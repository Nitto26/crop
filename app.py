import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Load Data
df = pd.read_csv('Crop.csv') # Double check your actual filename!

# 2. MATCHING YOUR IMAGE HEADERS EXACTLY
# I am using the exact names from your screenshot
features = ['Nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 'ph', 'rainfall']
target = 'label' 

X = df[features]
y = df[target]

# 3. Encoding and Scaling
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train the Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y_encoded)

# 5. Updated Prediction Function
def suggest_crop(N, P, K, temp, hum, ph, rain):
    # Prepare the input data with updated names
    input_data = pd.DataFrame([[N, P, K, temp, hum, ph, rain]], columns=features)
    input_scaled = scaler.transform(input_data)
    
    prediction_id = model.predict(input_scaled)
    crop_name = label_encoder.inverse_transform(prediction_id)
    return crop_name[0]

# Test it
print("Model trained! Recommended crop for sample data:", suggest_crop(90, 40, 40, 25, 80, 6.5, 200))

import joblib
joblib.dump(model, 'crop_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoder, 'encoder.pkl')

# --- TALK TO THE MODEL ---
print("\n--- 🌱 Crop Recommendation Assistant ---")
print("Please enter the following soil and weather details:")

# Using the exact names from your CSV headers
val_n = float(input("Enter Nitrogen: "))
val_p = float(input("Enter phosphorus: "))
val_k = float(input("Enter potassium: "))
val_t = float(input("Enter temperature: "))
val_h = float(input("Enter humidity: "))
val_ph = float(input("Enter ph: "))
val_r = float(input("Enter rainfall: "))

# Make the prediction
prediction = suggest_crop(val_n, val_p, val_k, val_t, val_h, val_ph, val_r)

print("-" * 30)
print(f"✅ SUCCESS: The best crop for your land is: {prediction.upper()}")
print("-" * 30)