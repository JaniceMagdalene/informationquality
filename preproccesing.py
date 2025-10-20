import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from datetime import datetime
import re
import spacy
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as sklearn_stopwords

# Initialize sentiment analyzer
sid = SentimentIntensityAnalyzer()

# Initialize spaCy model
nlp = spacy.load('en_core_web_sm')

# Define stopwords using scikit-learn's built-in list
stopwords = set(sklearn_stopwords)

# URL and number of pages to scrape
reviews_url = 'https://www.amazon.in/Apple-iPhone-15-128-GB/product-reviews/B0CHX1W1XY/'
len_page = 4  # Number of pages to scrape

async def get_page_html(page, url):
    """
    Navigate to the URL and return the page content.
    """
    try:
        await page.goto(url, timeout=60000)  # Increased timeout for slower pages
        await page.wait_for_load_state('networkidle')
        return await page.content()
    except Exception as e:
        print(f"Error fetching page {url}: {e}")
        return ""

async def get_reviews(page, len_page):
    """
    Scrape reviews from the specified number of pages.
    """
    reviews = []
    for page_no in range(1, len_page + 1):
        params = f'?ie=UTF8&reviewerType=all_reviews&filterByStar=critical&pageNumber={page_no}'
        full_url = reviews_url + params
        print(f"Scraping Page {page_no}: {full_url}")

        html = await get_page_html(page, full_url)
        if not html:
            continue

        soup = BeautifulSoup(html, 'lxml')
        boxes = soup.select('div[data-hook="review"]')

        for box in boxes:
            # Extract Name
            name = box.select_one('.a-profile-name')
            name = name.text.strip() if name else 'N/A'

            # Extract Stars
            stars_text = box.select_one('[data-hook="review-star-rating"]')
            if stars_text:
                try:
                    stars = float(stars_text.text.strip().split(' out')[0])
                except ValueError:
                    stars = None
            else:
                stars = None

            # Extract Title
            title = box.select_one('[data-hook="review-title"]')
            title = title.text.strip() if title else 'N/A'

            # Extract Date
            date_text = box.select_one('[data-hook="review-date"]')
            if date_text:
                try:
                    datetime_str = date_text.text.strip().split(' on ')[-1]
                    date = datetime.strptime(datetime_str, '%B %d, %Y').strftime("%d/%m/%Y")
                except ValueError:
                    date = 'N/A'
            else:
                date = 'N/A'

            # Extract Description
            description = box.select_one('[data-hook="review-body"]')
            description = description.text.strip() if description else 'N/A'

            # Calculate Review Length
            review_length = len(description.split())

            # Extract Helpful Votes
            helpful_votes_text = box.select_one('span[data-hook="helpful-vote-statement"]')
            if helpful_votes_text:
                if 'one person found this helpful' in helpful_votes_text.text.lower():
                    helpful_votes = 1
                else:
                    match = re.search(r'(\d+)', helpful_votes_text.text.replace(',', ''))
                    helpful_votes = int(match.group(1)) if match else 0
            else:
                helpful_votes = 0

            # Check Verified Purchase
            verified = 'Verified Purchase' in box.text

            # Sentiment Analysis using VADER
            sentiment_score = sid.polarity_scores(description)
            if sentiment_score['compound'] >= 0.05:
                sentiment = 'positive'
            elif sentiment_score['compound'] <= -0.05:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'

            # Capital Letters Ratio
            total_letters = len(re.findall(r'[A-Za-z]', description))
            capital_letters = len(re.findall(r'[A-Z]', description))
            capital_ratio = capital_letters / total_letters if total_letters > 0 else 0

            # Star Difference (assuming maximum stars is 5)
            star_difference = 5 - stars if stars else None

            # Is Critical
            is_critical = stars <= 2 if stars else False

            # Good Counts (count occurrences of specific positive words)
            good_words = ['good', 'great', 'excellent', 'amazing', 'perfect']
            good_counts = sum(description.lower().count(word) for word in good_words)

            # Longest Word
            words = re.findall(r'\w+', description)
            longest_word = max(words, key=len) if words else ''

            # Positive and Negative Counts using VADER
            doc = nlp(description)
            positive_count = 0
            negative_count = 0
            for sent in doc.sents:
                vs = sid.polarity_scores(sent.text)
                if vs['compound'] >= 0.05:
                    positive_count += 1
                elif vs['compound'] <= -0.05:
                    negative_count += 1

            # Unique Words
            unique_words = len(set(words))

            # Keywords (top 5 most common words excluding stopwords)
            filtered_words = [word.lower() for word in words if word.lower() not in stopwords]
            word_counts = Counter(filtered_words)
            keywords = ', '.join([word for word, count in word_counts.most_common(5)])

            # Compile Data
            data_dict = {
                'Name': name,
                'Stars': stars,
                'Title': title,
                'Date': date,
                'Description': description,
                'Review_Length': review_length,
                'Helpful_Votes': helpful_votes,
                'Verified_Purchase': verified,
                'Sentiment': sentiment,
                'Capital_Letters_Ratio': capital_ratio,
                'Star_Difference': star_difference,
                'Is_Critical': is_critical,
                'Good_Count': good_counts,
                'Longest_Word': longest_word,
                'Positive_Count': positive_count,
                'Negative_Count': negative_count,
                'Unique_Words': unique_words,
                'Keywords': keywords
            }
            reviews.append(data_dict)
    return reviews

async def main():
    """
    Main function to execute the scraping and preprocessing.
    """
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        # Set user agent using extra HTTP headers
        await page.set_extra_http_headers({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) ' +
                          'AppleWebKit/537.36 (KHTML, like Gecko) ' +
                          'Chrome/102.0.0.0 Safari/537.36'
        })

        # Scrape reviews
        reviews = await get_reviews(page, len_page)

        # Create DataFrame
        df_reviews = pd.DataFrame(reviews)

        # Display the first few rows
        print(df_reviews.head())

        # Save DataFrame to CSV
        df_reviews.to_csv('amazon_reviews_playwright_preprocessed.csv', index=False)
        print("Data has been saved to 'amazon_reviews_playwright_preprocessed.csv'")

        # Close the browser
        await browser.close()

# Run the main function
if __name__ == "__main__":
    asyncio.run(main())
