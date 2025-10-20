import pandas as pd
import numpy as np

# Load your data
file_path =  r"C:\Users\janic\OneDrive\Desktop\FinalProject\amazon_reviews_with_third_order_eat.csv"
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

# Save the new dataset
synthetic_data.to_csv("amazon_synthetic.csv", index=False)

print("Synthetic dataset generated successfully!")
