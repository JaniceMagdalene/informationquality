import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# Load dataset
file_path = "amazon_10000.csv"  # Replace with actual file path
df = pd.read_csv(file_path, delimiter=",", on_bad_lines='skip', engine='python')

# Define required input features
input_features = [
    'Informativeness', 'Reliability', 'Readability', 'Understandability', 
    'Authority', 'Verifiability', 'Maturity', 'Expertise', 'Trustworthiness', 
    'Security', 'Usability', 'Intrusion_Detection'
]

# Ensure required columns exist
missing_cols = [col for col in input_features + ['IQ'] if col not in df.columns]
if missing_cols:
    raise KeyError(f"Missing columns in dataset: {missing_cols}")

# Select only required columns & drop missing values
df = df[input_features + ['IQ']].dropna()

# Normalize input features
scaler = StandardScaler()
X = scaler.fit_transform(df[input_features])

# Define target variable
y = df['IQ'].values

# Split dataset into training & validation sets
X_train, X_val, Y_train, Y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape input for CNN & RNN (samples, timesteps, features)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)

# Callbacks: Reduce Learning Rate & Early Stopping
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
es = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)

# Build Optimized CNN + RNN Model
model = Sequential([
    # CNN Layers
    Conv1D(filters=128, kernel_size=3, activation="relu", input_shape=(len(input_features), 1)),
    BatchNormalization(),
    Dropout(0.3),
    Conv1D(filters=64, kernel_size=3, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),

    # RNN Layers
    LSTM(128, return_sequences=True),
    Dropout(0.2),
    LSTM(64),
    Dropout(0.2),

    # Fully Connected Layers
    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.1),
    Dense(32, activation="relu"),
    Dropout(0.1),
    Dense(1, activation="linear")  # Linear activation for regression
])

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.0001), loss="mse", metrics=["mae"])

# Train the model & Track MAE at Each Epoch
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=200,
    verbose=1,
    batch_size=32,
    callbacks=[lr, es]
)

# Print MAE at Each Epoch
for i, mae in enumerate(history.history['mae']):
    val_mae = history.history['val_mae'][i]
    print(f"Epoch {i+1}: Training MAE = {mae:.4f}, Validation MAE = {val_mae:.4f}")

# Predictions
y_pred = model.predict(X_val)

# Final Model Evaluation
_, mae = model.evaluate(X_val, Y_val, verbose=1)
print(f"\n Final Model MAE: {mae:.4f}")