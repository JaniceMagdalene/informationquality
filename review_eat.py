import pandas as pd
import statsmodels.api as sm

# Load your dataset
data = pd.read_csv('amazon_reviews_preprocessed.csv')  # Adjust this to your dataset path

# Convert relevant columns to numeric types
columns_to_convert = [
    'Capital_Letters_Ratio', 'Star_Difference', 'Good_Count',
    'Positive_Count', 'Negative_Count', 'Unique_Words',
    'Keywords', 'Compound_Score', 'Review_Length'
]

# Ensure columns are numeric, using coerce to handle errors
for column in columns_to_convert:
    data[column] = pd.to_numeric(data[column], errors='coerce')

# Fill NaN values with 0 for the calculations
data.fillna(0, inplace=True)

# Function to calculate the features based on your E-A-T criteria
def calculate_eat_features(row):
    return {
        'Informativeness': (
            0.1 * row['Capital_Letters_Ratio'] +
            0.15 * row['Star_Difference'] +
            0.2 * row['Good_Count'] +
            0.15 * row['Positive_Count'] +
            0.1 * row['Unique_Words'] +
            0.1 * row['Keywords'] +
            0.15 * row['Compound_Score']
        ),
        'Reliability': (
            0.4 * row['Good_Count'] +
            0.4 * row['Positive_Count'] -
            0.3 * row['Negative_Count'] +
            0.2 * row['Keywords'] +
            0.3 * row['Star_Difference']
        ),
        'Readability': (
            0.3 * row['Review_Length'] +
            0.2 * row['Capital_Letters_Ratio'] +
            0.5 * row['Good_Count']
        ),
        'Understandability': (
            0.4 * row['Star_Difference'] +
            0.3 * row['Positive_Count'] +
            0.3 * row['Negative_Count']
        ),
        'Authority': (
            0.3 * row['Good_Count'] +
            0.2 * row['Positive_Count'] +
            0.5 * row['Unique_Words']
        ),
        'Verifiability': (
            0.5 * row['Compound_Score'] +
            0.5 * row['Positive_Count']
        ),
        'Maturity': (
            0.6 * row['Negative_Count'] +
            0.4 * row['Review_Length']
        )
    }

# Apply the function to create new columns for each E-A-T factor
for factor in ['Informativeness', 'Reliability', 'Readability', 'Understandability', 'Authority', 'Verifiability', 'Maturity']:
    data[factor] = data.apply(lambda row: calculate_eat_features(row)[factor], axis=1)

# Prepare the features (X) and target variable (y)
X = data[['Informativeness', 'Reliability', 'Readability', 'Understandability', 'Authority', 'Verifiability', 'Maturity']]
y = data['Stars']  # Assuming 'Stars' is your target variable

# Add a constant to the model (intercept)
X = sm.add_constant(X)

# Fit the Ordinary Least Squares (OLS) regression model
model = sm.OLS(y, X).fit()

# Print the summary of the regression model
print(model.summary())

# Save the results to a new CSV if needed
data.to_csv('amazon_reviews_with_eat.csv', index=False)  # Adjust the output path as necessary
