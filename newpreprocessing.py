import pandas as pd

# Load the CSV file
df = pd.read_csv('amazon_reviews_with_attributes.csv')

# Display the first few rows
print(df.head())
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as sklearn_stopwords
import re

# Initialize spaCy English model
nlp = spacy.load('en_core_web_sm')

# Initialize VADER sentiment analyzer
sid = SentimentIntensityAnalyzer()

# Define stopwords
stopwords = set(sklearn_stopwords)
def clean_text(text):
    """
    Clean the input text by removing non-alphabetic characters and extra spaces.
    """
    # Remove non-alphabetic characters except spaces
    text = re.sub(r'[^A-Za-z\s]', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def preprocess_description(text):
    """
    Preprocess the description by cleaning, tokenizing, removing stopwords, and lemmatizing.
    """
    # Clean the text
    text = clean_text(text)
    
    # Process the text with spaCy
    doc = nlp(text.lower())
    
    # Tokenize, remove stopwords and punctuation, and lemmatize
    tokens = [token.lemma_ for token in doc if token.lemma_ not in stopwords and not token.is_punct]
    
    # Join tokens back to string
    return ' '.join(tokens)

def analyze_sentiment(text):
    """
    Analyze the sentiment of the text using VADER.
    Returns polarity scores and a sentiment category.
    """
    scores = sid.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        sentiment = 'positive'
    elif compound <= -0.05:
        sentiment = 'negative'
    else:
        sentiment = 'neutral'
    return compound, sentiment
# Apply preprocessing to the Description column
df['Cleaned_Description'] = df['Description'].apply(lambda x: preprocess_description(x) if isinstance(x, str) else '')

# Analyze sentiment
df[['Compound_Score', 'VADER_Sentiment']] = df['Cleaned_Description'].apply(
    lambda x: pd.Series(analyze_sentiment(x))
)

# Display the updated DataFrame
print(df[['Description', 'Cleaned_Description', 'Compound_Score', 'VADER_Sentiment']].head())
# Convert the Date column to datetime objects
df['Parsed_Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce')

# Check for any parsing errors
print(df['Parsed_Date'].isnull().sum(), "rows have invalid dates.")
# Extract year, month, day, and day of the week from the Parsed_Date
df['Year'] = df['Parsed_Date'].dt.year
df['Month'] = df['Parsed_Date'].dt.month
df['Day'] = df['Parsed_Date'].dt.day
df['Day_of_Week'] = df['Parsed_Date'].dt.dayofweek  # Monday=0, Sunday=6

# Display the updated DataFrame
print(df[['Date', 'Parsed_Date', 'Year', 'Month', 'Day', 'Day_of_Week']].head())
# Select the relevant columns to save
processed_df = df.copy()

# Optionally, drop the original Date column if not needed
# processed_df.drop(['Date'], axis=1, inplace=True)

# Save to a new CSV file
processed_df.to_csv('amazon_reviews_preprocessed.csv', index=False)

print("Preprocessed data has been saved to 'amazon_reviews_preprocessed.csv'.")
