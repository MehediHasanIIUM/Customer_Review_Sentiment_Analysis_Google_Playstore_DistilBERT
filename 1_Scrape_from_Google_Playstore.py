from google_play_scraper import reviews, Sort
import pandas as pd
import time

# Scraping Parameters

APP_ID = "com.duolingo"
LANG = "en"                    # UI language only
COUNTRY = "my"                 # Malaysia
BATCH_SIZE = 200
MAX_BATCHES = 100000           # safety cap
SAVE_EVERY_N_REVIEWS = 1000
OUTPUT_PATH = "/Users/USERNAME/Desktop/Duolingo_Gapp_reviews.csv"


all_reviews = []
seen_reviews = set()

continuation_token = None
batch_number = 1
last_saved_count = 0

print("Starting Google Play review scraping...")

try:
    while batch_number <= MAX_BATCHES:
        print(f"\nFetching batch {batch_number}...")

        result, continuation_token = reviews(
            APP_ID,
            lang=LANG,
            country=COUNTRY,
            sort=Sort.NEWEST,
            count=BATCH_SIZE,
            continuation_token=continuation_token
        )

        # If Google server stopped responding
        if not result:
            print("No reviews returned by server. Stopping.")
            break

        new_unique = 0

        for r in result:
            review_key = (
                r.get("userName"),
                r.get("content"),
                r.get("score"),
                r.get("at")
            )

            if review_key not in seen_reviews:
                seen_reviews.add(review_key)
                all_reviews.append({
                    "reviewer_name": r.get("userName"),
                    "stars": r.get("score"),
                    "review_text": r.get("content"),
                    "review_date": r.get("at"),
                    "thumbs_up": r.get("thumbsUpCount"),
                    "app_version": r.get("reviewCreatedVersion")
                })
                new_unique += 1

        print(f"New unique reviews this batch: {new_unique}")
        print(f"Total unique reviews collected: {len(all_reviews)}")

        # Save every N unique reviews
        if len(all_reviews) - last_saved_count >= SAVE_EVERY_N_REVIEWS:
            pd.DataFrame(all_reviews).to_csv(
                OUTPUT_PATH,
                index=False,
                encoding="utf-8-sig"
            )
            last_saved_count = len(all_reviews)
            print(f"Intermediate save at {last_saved_count} reviews")

        # If pagination exhausted
        if continuation_token is None:
            print("Continuation token exhausted. Stopping.")
            break

        batch_number += 1
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nScraping interrupted by user (Ctrl+C).")

except Exception as e:
    print(f"\nUnexpected error occurred: {e}")

finally:

    if all_reviews:
        pd.DataFrame(all_reviews).to_csv(
            OUTPUT_PATH,
            index=False,
            encoding="utf-8-sig"
        )
        print("\n Saved")
        print(f"Total unique reviews saved: {len(all_reviews)}")
        print(f"File saved at: {OUTPUT_PATH}")
    else:
        print("\n No reviews collected.")
