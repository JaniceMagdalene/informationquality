import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten

# Load your synthetic dataset
file_path = "amazon_synthetic.csv"
df = pd.read_csv(file_path)

# Print column names to verify
print("Columns in the dataset:", df.columns)

# Replace 'Target' with the correct target column name
target_column = 'IQ'  # Update this to the correct column name

# Drop non-numeric columns that are not relevant for modeling
# Example: Drop 'Name', 'Title', 'Description', etc.
non_numeric_columns = ['Name', 'Title', 'Date', 'Description', 'Keywords', 'Cleaned_Description', 'Parsed_Date']
df = df.drop(columns=non_numeric_columns)

# Verify remaining columns
print("Columns after dropping non-numeric columns:", df.columns)

# Prepare features and target
X = df.drop(columns=[target_column]).values  # Features
y = df[target_column].values  # Target

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Reshape data for CNN (samples, timesteps, features)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build the CNN model
model = Sequential()
model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
model.add(Dense(50, activation='relu'))
model.add(Dense(1))  # No activation for regression

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')  # Use MSE for regression

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# Evaluate the model
loss = model.evaluate(X_test, y_test)
print(f"Test Loss (MSE): {loss:.4f}")