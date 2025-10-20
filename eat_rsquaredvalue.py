import pandas as pd
import statsmodels.api as sm
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

# Load your dataset
data = pd.read_csv('amazon_reviews_preprocessed.csv')

# Convert relevant columns to numeric types
columns_to_convert = [
    'Capital_Letters_Ratio', 'Star_Difference', 'Good_Count',
    'Positive_Count', 'Negative_Count', 'Unique_Words',
    'Keywords', 'Compound_Score', 'Review_Length'
]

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

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Hyperparameter tuning for SVR
param_grid = {
    'C': [0.1, 1, 10, 100],
    'epsilon': [0.01, 0.1, 0.2],
    'kernel': ['linear', 'rbf', 'poly']
}
grid_search = GridSearchCV(SVR(), param_grid, cv=5, scoring='r2')
grid_search.fit(X_train_scaled, y_train)


# Initialize other models
models = {
    'OLS': sm.OLS(y_train, sm.add_constant(X_train)).fit(),
    'Random Forest': RandomForestRegressor(random_state=42),
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'KNN': KNeighborsRegressor()
}

# Fit models and calculate R² scores
for name, model in models.items():
    if name == 'OLS':
        r2 = model.rsquared  # R^2 for OLS from statsmodels
    else:
        model.fit(X_train, y_train)  # Fit the model
        y_pred = model.predict(X_test)  # Make predictions
        r2 = r2_score(y_test, y_pred)  # Calculate R^2 for other models
    print(f"{name} R² Score: {r2:.4f}")

# Save the results to a new CSV if needed
data.to_csv('amazon_reviews_with_eat.csv', index=False)  # Adjust the output path as necessary
