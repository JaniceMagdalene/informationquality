import pandas as pd
import matplotlib.pyplot as plt
df_reviews = pd.read_csv('amazon_reviews_with_attributes.csv')
# Automatically get numerical columns from the DataFrame
#numerical_columns = df_reviews.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_columns = [
    'Review_Length',
    'Unique_Words'
]
plt.figure(figsize=(15, 10))  # Adjust the figure size as needed
for i, col in enumerate(numerical_columns):
    plt.subplot(4, 4, i + 1)  # Change grid size to 4x4
    df_reviews[col].hist(bins=30, edgecolor='black')
    plt.title(col)
    plt.xlabel(col)
    plt.ylabel('Frequency')
plt.tight_layout()
plt.show()
