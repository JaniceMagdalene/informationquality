import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from datetime import datetime

reviews_url = 'https://www.amazon.in/Apple-iPhone-15-128-GB/product-reviews/B0CHX1W1XY/'
len_page = 4

async def get_page_html(page, url):
    await page.goto(url)
    return await page.content()

async def get_reviews(page, len_page):
    reviews = []
    for page_no in range(1, len_page + 1):
        params = f'?ie=UTF8&reviewerType=all_reviews&filterByStar=critical&pageNumber={page_no}'
        full_url = reviews_url + params
        
        html = await get_page_html(page, full_url)
        soup = BeautifulSoup(html, 'lxml')
        
        boxes = soup.select('div[data-hook="review"]')
        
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

            data_dict = {
                'Name' : name,
                'Stars' : stars,
                'Title' : title,
                'Date' : date,
                'Description' : description
            }
            reviews.append(data_dict)
    return reviews

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        # Set user agent using extra HTTP headers
        await page.set_extra_http_headers({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/102.0.0.0 Safari/537.36'
        })

        reviews = await get_reviews(page, len_page)
        
        # Create DataFrame
        df_reviews = pd.DataFrame(reviews)

        # Save DataFrame to CSV
        df_reviews.to_csv('amazon_reviews_playwright.csv', index=False)

        # Close the browser
        await browser.close()

asyncio.run(main())
