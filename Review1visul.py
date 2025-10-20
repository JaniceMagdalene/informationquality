import pandas as pd


import seaborn as sns
import matplotlib.pyplot as plt
df_reviews = pd.read_csv('amazon_reviews_with_attributes.csv')

# Inspect the first few rows of the dataframe
# Example: Scatter plot between 'Review_Length' and 'Helpful_Votes'
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Sentiment', y='Stars', data=df_reviews)
plt.title('Review Length vs Helpful Votes')
plt.show()
