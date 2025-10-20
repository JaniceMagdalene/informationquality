import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import PolynomialFeatures

# Load your dataset with second-order E-A-T features
data = pd.read_csv('amazon_reviews_with_second_order_eat.csv')

# Ensure the second-order features exist in your DataFrame
second_order_features = ['Expertise', 'Authority', 'Trustworthiness']
if not all(feature in data.columns for feature in second_order_features):
    raise ValueError("One or more second-order E-A-T features are missing in the DataFrame.")

# Calculate third-order features based on your problem statement
data['Security'] = 0.4 * data['Trustworthiness'] + 0.3 * data['Expertise']  # Placeholder coefficients
data['Usability'] = 0.5 * data['Authority'] + 0.5 * data['Expertise']  # Placeholder coefficients
data['Intrusion_Detection'] = 0.6 * data['Expertise'] + 0.4 * data['Trustworthiness']  # Placeholder coefficients

# Prepare the features (X) and target variable (y)
X = data[['Expertise', 'Authority', 'Trustworthiness', 'Security', 'Usability', 'Intrusion_Detection']]
y = data['Stars']  # Assuming 'Stars' is your target variable

# Polynomial Features
poly = PolynomialFeatures(degree=2)  # Change degree as needed
X_poly = poly.fit_transform(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Hyperparameter tuning for Random Forest using RandomizedSearchCV
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_features': [None, 'sqrt', 'log2'],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
}
grid_search = RandomizedSearchCV(RandomForestRegressor(random_state=42), param_grid, n_iter=100, cv=5, scoring='r2', random_state=42)
grid_search.fit(X_train_scaled, y_train)

# Best model
best_rf_model = grid_search.best_estimator_

# Fit models and calculate R² scores
models = {
    'OLS': sm.OLS(y_train, sm.add_constant(X_train)).fit(),
    'Random Forest': best_rf_model,
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'KNN': KNeighborsRegressor()
}

# Calculate and print R² scores
for name, model in models.items():
    if name == 'OLS':
        r2 = model.rsquared
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
    print(f"{name} R² Score: {r2:.4f}")

# Save the updated DataFrame if needed
data.to_csv('amazon_reviews_with_third_order_eat.csv', index=False)  # Adjust the output path as necessary


