import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# Load the high-accuracy dataset
df = pd.read_csv('high_accuracy_dataset.csv')

# Define input features and target variable
input_features = [ 
    'Security', 'Usability', 'Intrusion_Detection'
]
X = df[input_features].values
y = df['IQ'].values

# Normalize input features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split dataset into training and validation sets
X_train, X_val, Y_train, Y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape input for CNN & RNN (samples, timesteps, features)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)

# Callbacks: Reduce Learning Rate & Early Stopping
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)

# Build a simple model (since the dataset is deterministic, a simple model will suffice)
model = Sequential([
    Dense(64, activation="relu", input_shape=(len(input_features), 1)),
    Dense(32, activation="relu"),
    Dense(1, activation="linear")  # Linear activation for regression
])

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])

# Train the model
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=50,
    verbose=1,
    batch_size=32,
    callbacks=[lr, es]
)

# Evaluate the model
_, mae = model.evaluate(X_val, Y_val, verbose=1)
print(f"\n Final Model MAE: {mae:.4f}")