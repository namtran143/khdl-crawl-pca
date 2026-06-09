import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from bs4 import BeautifulSoup

RAW_DATA_DIR = "data/raw"
OUTPUT_FILE = os.path.join(RAW_DATA_DIR, "quotes_raw.csv")
BASE_URL = "http://quotes.toscrape.com/page/{}/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def get_quotes_from_page(page_num: int):
    """Scrape quote records from a single page."""
    url = BASE_URL.format(page_num)

    try:
        response = requests.get(url, headers=HEADERS, timeout=10)

        if response.status_code == 404:
            return "LAST_PAGE_REACHED"

        if response.status_code != 200:
            print(f"Page {page_num}: HTTP {response.status_code}")
            return []

        try:
            soup = BeautifulSoup(response.text, "lxml")
        except Exception:
            soup = BeautifulSoup(response.text, "html.parser")

        quotes = soup.find_all("div", class_="quote")
        if not quotes:
            return "LAST_PAGE_REACHED"

        rating_map = {
            "love": 5,
            "inspirational": 4,
            "life": 3,
            "books": 2,
            "sad": 1,
            "world": 3,
            "truth": 4,
        }

        records = []
        for quote in quotes:
            text_elem = quote.find("span", class_="text")
            quote_text = text_elem.text.strip() if text_elem else "N/A"
            quote_text = re.sub(r"\s+", " ", quote_text)

            author_elem = quote.find("small", class_="author")
            author = author_elem.text.strip() if author_elem else "Unknown"

            tags_elem = quote.find("div", class_="tags")
            tags = [tag.text.strip() for tag in tags_elem.find_all("a", class_="tag")] if tags_elem else []
            tags_text = ", ".join(tags)

            rating = 3
            for tag in tags:
                if tag.lower() in rating_map:
                    rating = rating_map[tag.lower()]
                    break

            records.append(
                {
                    "Quote": quote_text,
                    "Author": author,
                    "Tags": tags_text,
                    "Length": len(quote_text),
                    "Rating": rating,
                }
            )

        print(f"Page {page_num}: scraped {len(records)} quotes.")
        time.sleep(0.5)
        return records

    except Exception as exc:
        print(f"Page {page_num}: {exc}")
        return []


def main():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    all_records = []
    max_pages = 20

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = executor.map(get_quotes_from_page, range(1, max_pages + 1))

        for result in results:
            if result == "LAST_PAGE_REACHED":
                break
            if isinstance(result, list):
                all_records.extend(result)

    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"Saved {len(df)} records to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
