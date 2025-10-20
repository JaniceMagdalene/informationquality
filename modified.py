import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# Load the dataset
df = pd.read_csv('high_accuracy_dataset.csv')

# Define input features and target variable
input_features = ['Security', 'Usability', 'Intrusion_Detection']
X = df[input_features].values
y = df['IQ'].values

# Normalize input features and target variable
scaler_X = StandardScaler()
X = scaler_X.fit_transform(X)

scaler_y = StandardScaler()
y = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

# Split dataset into training and validation sets
X_train, X_val, Y_train, Y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape input for CNN & LSTM (samples, timesteps, features)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)

# Callbacks
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)

# Build a simpler model
model = Sequential([
    Conv1D(filters=64, kernel_size=2, activation="relu", input_shape=(len(input_features), 1)),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(64, return_sequences=True),
    LSTM(32),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(1, activation="linear")  # Linear activation for regression
])

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])

# Train the model
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=100,
    batch_size=32,
    verbose=1,
    callbacks=[lr, es]
)

# Evaluate the model
Y_pred = model.predict(X_val)
Y_pred = scaler_y.inverse_transform(Y_pred)  # Rescale predictions
Y_val = scaler_y.inverse_transform(Y_val.reshape(-1, 1))  # Rescale true values

mae = mean_absolute_error(Y_val, Y_pred)
r2 = r2_score(Y_val, Y_pred)

print(f"\n Final Model MAE: {mae:.4f}")
print(f"\n Final Model R² Score: {r2:.4f}")