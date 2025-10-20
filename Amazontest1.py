import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime
from textblob import TextBlob
from nltk.tokenize import word_tokenize
import re
 # or any preferred directory path


# Headers for the request
headers = {
    'authority': 'www.amazon.com',
    'accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.9',
    'accept-language': 'en-US,en;q=0.9,bn;q=0.8',
    'sec-ch-ua': '" Not A;Brand";v="99", "Chromium";v="102", "Google Chrome";v="102"',
    'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/102.0.0.0 Safari/537.36'
}

# URL for the reviews page
reviews_url = 'https://www.amazon.com/Legendary-Whitetails-Journeyman-Jacket-Tarmac/product-reviews/B013KW38RQ/'
len_page = 4

# Function to get HTML of reviews
def reviewsHtml(url, len_page):
    soups = []
    for page_no in range(1, len_page + 1):
        params = {
            'ie': 'UTF8',
            'reviewerType': 'all_reviews',
            'filterByStar': 'critical',
            'pageNumber': page_no,
        }
        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.text, 'lxml')
        soups.append(soup)
    return soups

def clean_text(text):
    # Remove non-alphabetic characters except for spaces
    return re.sub(r'[^a-zA-Z\s]', '', text)

def count_good_occurrences(text):
    # Convert text to lowercase to ensure the count is case-insensitive
    return text.lower().count('good')

def count_good_occurrences1(text):
    # Convert text to lowercase to ensure the count is case-insensitive
    return text.lower().count('soft')

def count_good_occurrences2(text):
    # Convert text to lowercase to ensure the count is case-insensitive
    return text.lower().count('colour')

def count_good_occurrences3(text):
    # Convert text to lowercase to ensure the count is case-insensitive
    return text.lower().count('quality')

# Function to extract reviews and additional attributes
def extract_helpful_votes(text):
    # Regular expression to find numeric values
    match = re.search(r'\d+', text)
    if match:
        return int(match.group(0))  # Return the number as an integer
    return 0  

def getReviews(html_data):
    data_dicts = []
    boxes = html_data.select('div[data-hook="review"]')

    avg_rating = 4.5  # Assume a hypothetical average rating of the product

    for box in boxes:
        try:
            name = box.select_one('[class="a-profile-name"]').text.strip()
        except Exception as e:
            name = 'N/A'

        try:
            stars = box.select_one('[data-hook="review-star-rating"]').text.strip().split(' out')[0]
        except Exception as e:
            stars = 'N/A'   

        try:
            title = box.select_one('[data-hook="review-title"]').text.strip()
        except Exception as e:
            title = 'N/A'

        try:
            datetime_str = box.select_one('[data-hook="review-date"]').text.strip().split(' on ')[-1]
            date = datetime.strptime(datetime_str, '%B %d, %Y').strftime("%d/%m/%Y")
        except Exception as e:
            date = 'N/A'

        try:
            description = box.select_one('[data-hook="review-body"]').text.strip()
        except Exception as e:
            description = 'N/A'

        try:
    # Assuming `box.select_one('[data-hook="helpful-vote-statement"]').text.strip()` returns the text
             helpful_votes_text = box.select_one('[data-hook="helpful-vote-statement"]').text.strip()
             helpful_votes = extract_helpful_votes(helpful_votes_text)
        except Exception as e:
            helpful_votes = 0 

        verified_purchase = 'Yes' if box.select_one('[data-hook="avp-badge"]') else 'No'

        sentiment = TextBlob(description).sentiment.polarity
        capital_letters_ratio = sum(1 for c in description if c.isupper()) / len(description) if len(description) > 0 else 0
        star_difference = float(stars) - avg_rating if stars != 'N/A' else 'N/A'
        is_critical = 1 if stars != 'N/A' and float(stars) <= 2 else 0
        good_count = count_good_occurrences(description)
        good_count1 = count_good_occurrences1(description)
        good_count2 = count_good_occurrences2(description)
        good_count3 = count_good_occurrences3(description)
        keywords = ['excellent', 'bad']
        keyword_presence = {keyword: keyword in description.lower() for keyword in keywords}
        clean_description = clean_text(description)
        longest_word = max(clean_description.split(), key=len, default='')
        positive_words = ['good', 'great', 'excellent', 'fantastic']
        negative_words = ['bad', 'poor', 'terrible', 'awful']
        positive_count = sum(word in description.lower() for word in positive_words)
        negative_count = sum(word in description.lower() for word in negative_words)
        unique_words = len(set(description.lower().split()))

        data_dict = {
            'Name': name,
            'Stars': stars,
            'Title': title,
            'Date': date,
            'Description': description,
            'Review_Length': len(description),
            'Helpful_Votes': helpful_votes,
            'Verified_Purchase': verified_purchase,
            'Sentiment': sentiment,
            'Capital_Letters_Ratio': capital_letters_ratio,
            'Star_Difference': star_difference,
            'Is_Critical': is_critical,
            'Good_Count': good_count,
            'Good_Count1': good_count1,
            'Good_Count2': good_count2,
            'Good_Count3': good_count3,
            'Longest_Word': longest_word,
            'Positive_Count': positive_count,
            'Negative_Count': negative_count,
            'Unique_Words': unique_words,
            'Keywords':  keyword_presence
        }

        data_dicts.append(data_dict)

    return data_dicts

# Get the HTML data
html_datas = reviewsHtml(reviews_url, len_page)

# Initialize the list for holding reviews data
reviews = []

# Extract the reviews and their attributes
for html_data in html_datas:
    review = getReviews(html_data)
    reviews += review

# Create a dataframe with the review data
df_reviews = pd.DataFrame(reviews)

# Save the dataframe to a CSV file
df_reviews.to_csv('amazon_reviews_with_attributes.csv', index=False)

print("Data has been saved to 'amazon_reviews_with_attributes.csv'.")
