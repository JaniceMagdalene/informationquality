import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression

# Load the dataset
data = pd.read_csv('amazon_reviews_with_third_order_eat.csv')

# Extract independent and dependent variables
X = data[['Trustworthiness', 'Expertise']]
y = data['Security']

# Initialize and fit the linear regression model
model = LinearRegression()
model.fit(X, y)

# Create a mesh grid for Trustworthiness and Expertise
trust_grid, expertise_grid = np.meshgrid(
    np.linspace(X['Trustworthiness'].min(), X['Trustworthiness'].max(), 20),
    np.linspace(X['Expertise'].min(), X['Expertise'].max(), 20)
)

# Predict Security over the grid
security_grid = model.predict(np.c_[trust_grid.ravel(), expertise_grid.ravel()]).reshape(trust_grid.shape)

# Create a 3D plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot of actual data
scatter = ax.scatter(
    data['Trustworthiness'],
    data['Expertise'],
    data['Security'],
    color='blue',
    label='Data Points',
    alpha=0.6
)

# Plot the regression plane
plane = ax.plot_surface(
    trust_grid,
    expertise_grid,
    security_grid,
    color='red',
    alpha=0.3,
    linewidth=0,
    antialiased=False
)

# Labels and title
ax.set_xlabel('Trustworthiness', fontsize=12)
ax.set_ylabel('Expertise', fontsize=12)
ax.set_zlabel('Security', fontsize=12)
ax.set_title('3D Regression Fit: Security vs Trustworthiness & Expertise', fontsize=15)

# Create a legend
scatter_proxy = plt.Line2D([0], [0], linestyle="none", marker='o', color='blue')
plane_proxy = plt.Line2D([0], [0], linestyle="none", marker='s', color='red', alpha=0.3)
ax.legend([scatter_proxy, plane_proxy], ['Data Points', 'Regression Plane'])

plt.show()