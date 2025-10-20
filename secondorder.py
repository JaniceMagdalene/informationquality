import pandas as pd
import statsmodels.api as sm
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

# Load your dataset with first-order E-A-T features
data = pd.read_csv('amazon_reviews_with_eat.csv')

# Ensure the first-order features exist in your DataFrame
first_order_features = ['Informativeness', 'Reliability', 'Readability', 'Understandability', 'Authority', 'Verifiability', 'Maturity']
if not all(feature in data.columns for feature in first_order_features):
    raise ValueError("One or more first-order E-A-T features are missing in the DataFrame.")

# Calculate second-order E-A-T features
data['Expertise'] = 0.255 * data['Informativeness'] + 0.654 * data['Readability'] + 0.557 * data['Understandability']
data['Authority'] = 0.37 * data['Authority']  # Assuming this refers to the first-order Authority feature
data['Trustworthiness'] = 0.362 * data['Reliability'] + 0.369 * data['Maturity'] - 0.846 * data['Verifiability']

# Prepare the features (X) and target variable (y)
X = data[['Expertise', 'Authority', 'Trustworthiness']]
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
# Hyperparameter tuning for Random Forest using RandomizedSearchCV
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_features': [None, 'sqrt', 'log2'],  # Changed from 'auto' to None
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

for name, model in models.items():
    if name == 'OLS':
        r2 = model.rsquared
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
    print(f"{name} R² Score: {r2:.4f}")

data.to_csv('amazon_reviews_with_second_order_eat.csv', index=False)
print("Updated DataFrame saved to 'amazon_reviews_with_second_order_eat.csv'")