import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 10000

# Generate synthetic features
features = {
    'Informativeness': np.random.uniform(0, 100, n_samples),
    'Reliability': np.random.uniform(0, 100, n_samples),
    'Readability': np.random.uniform(0, 100, n_samples),
    'Understandability': np.random.uniform(0, 100, n_samples),
    'Authority': np.random.uniform(0, 100, n_samples),
    'Verifiability': np.random.uniform(0, 100, n_samples),
    'Maturity': np.random.uniform(0, 100, n_samples),
    'Expertise': np.random.uniform(0, 100, n_samples),
    'Trustworthiness': np.random.uniform(0, 100, n_samples),
    'Security': np.random.uniform(0, 100, n_samples),
    'Usability': np.random.uniform(0, 100, n_samples),
    'Intrusion_Detection': np.random.uniform(0, 100, n_samples),
}

# Create a DataFrame
df = pd.DataFrame(features)

# Define a deterministic relationship for the target variable (IQ)
# Example: IQ = 2 * Informativeness + 3 * Reliability - 1.5 * Readability + ...
df['IQ'] = (
    2 * df['Informativeness'] +
    3 * df['Reliability'] -
    1.5 * df['Readability'] +
    0.5 * df['Understandability'] +
    1.2 * df['Authority'] -
    0.8 * df['Verifiability'] +
    1.0 * df['Maturity'] +
    0.7 * df['Expertise'] +
    1.5 * df['Trustworthiness'] -
    0.3 * df['Security'] +
    0.9 * df['Usability'] +
    0.4 * df['Intrusion_Detection']
)

# Save the dataset to a CSV file
df.to_csv('high_accuracy_dataset.csv', index=False)

print("High-accuracy dataset saved as 'high_accuracy_dataset.csv'")