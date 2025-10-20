import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Load the data
data = pd.read_csv('amazon_reviews_preprocessed.csv')

# Convert categorical columns to numeric
data['Sentiment'] = data['Sentiment'].map({'positive': 1, 'negative': 0})
data['Verified_Purchase'] = data['Verified_Purchase'].map({'Yes': 1, 'No': 0})

# Convert other categorical string columns using one-hot encoding if necessary
data = pd.get_dummies(data, drop_first=True)

# Drop columns with all NaN values
data = data.dropna(axis=1, how='all')

# Define features (X) and target (y)
X = data.drop(columns=['Stars'])
y = data['Stars']

# Use SimpleImputer to fill NaN values
imputer = SimpleImputer(strategy='mean') 
X_imputed = imputer.fit_transform(X)

# Convert the result back to a DataFrame
X = pd.DataFrame(X_imputed, columns=X.columns)

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Fit and evaluate Random Forest Regressor
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_predictions)
print(f"Random Forest R² Score: {rf_r2}")

# Fit and evaluate Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)
lr_r2 = r2_score(y_test, lr_predictions)
print(f"Linear Regression R² Score: {lr_r2}")

# Fit and evaluate Decision Tree Regressor
dt_model = DecisionTreeRegressor(random_state=42)
dt_model.fit(X_train, y_train)
dt_predictions = dt_model.predict(X_test)
dt_r2 = r2_score(y_test, dt_predictions)
print(f"Decision Tree R² Score: {dt_r2}")

# Fit and evaluate K-Nearest Neighbors Regressor
knn_model = KNeighborsRegressor()
knn_model.fit(X_train, y_train)
knn_predictions = knn_model.predict(X_test)
knn_r2 = r2_score(y_test, knn_predictions)
print(f"KNN R² Score: {knn_r2}")
