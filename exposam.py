import pandas as pd
import numpy as np

# Load your data
file_path = "amazon_reviews_with_third_order_eat.csv"
df = pd.read_csv(file_path)

# Set the target number of samples
target_samples = 10000

# Generate synthetic data using bootstrapping
synthetic_data = df.sample(n=target_samples, replace=True).reset_index(drop=True)

# Add small noise to numerical columns to create variability
numerical_columns = df.select_dtypes(include=[np.number]).columns
for col in numerical_columns:
    noise = np.random.normal(loc=0, scale=df[col].std() * 0.05, size=target_samples)
    synthetic_data[col] += noise

# Define the columns to apply exponential distribution
input_features = ['Security', 'Usability', 'Intrusion_Detection']

# Simulate exponential distribution for the specified columns
for col in input_features:
    if col in df.columns:  # Check if the column exists in the dataset
        # Calculate the scale parameter (mean of the original column)
        scale = df[col].mean()
        # Generate exponential distribution values
        exponential_values = np.random.exponential(scale, size=target_samples)
        # Replace the original column values with the simulated exponential values
        synthetic_data[col] = exponential_values
    else:
        print(f"Column '{col}' not found in the dataset. Skipping exponential simulation for this column.")

# Save the new dataset
synthetic_data.to_csv("amazon_synthetic.csv", index=False)

print("Synthetic dataset with exponential distribution for specified columns generated successfully!")