"""
X (Twitter) Content & Engagement Analytics
===========================================

Pulls recent posts matching a search query (e.g. "young adult science fiction")
via X's official API v2 and produces analytics on:
  - Keyword / hashtag frequency
  - Sentiment (positive / negative / neutral)
  - Posting time patterns (hour-of-day, day-of-week)
  - Engagement stats (likes, retweets, replies, quotes)
  - Language distribution (self-reported, from the API's `lang` field)
  - Self-reported location strings from author profiles (NOT inferred)

Requirements:
  pip install tweepy pandas matplotlib textblob
  python -m textblob.download_corpora   # one-time, for sentiment

You need an X Developer account and a Bearer Token (free/basic tiers both
work for recent search): https://developer.x.com/en/portal/dashboard

IMPORTANT — scope and ethics:
  - This script only uses X's official API, which returns data users have
    chosen to make public, under X's Developer Agreement & Policy.
  - It does NOT scrape pages, bypass auth, or evade rate limits.
  - It does NOT attempt to infer private attributes (age, gender, ethnicity,
    political affiliation, etc.) about individual users. Demographic signals
    here are limited to what's explicitly public: self-reported profile
    location strings and the post's detected language.
  - Store any exported data per your own org's data retention / privacy
    policy, and respect takedown/deletion requests from users.
"""

import os
import re
import time
from collections import Counter
from datetime import datetime

import pandas as pd
import tweepy
from textblob import TextBlob

# ---------------------------------------------------------------------------
# 1. Auth
# ---------------------------------------------------------------------------
# Set this as an environment variable, never hardcode it in the script:
#   export X_BEARER_TOKEN="your_token_here"
BEARER_TOKEN = os.environ.get("X_BEARER_TOKEN")

if not BEARER_TOKEN:
    raise SystemExit(
        "Missing X_BEARER_TOKEN environment variable.\n"
        "Get one from https://developer.x.com/en/portal/dashboard "
        "and run: export X_BEARER_TOKEN='your_token_here'"
    )

client = tweepy.Client(bearer_token=BEARER_TOKEN, wait_on_rate_limit=True)


# ---------------------------------------------------------------------------
# 2. Fetch posts matching a query
# ---------------------------------------------------------------------------
def fetch_posts(query: str, max_results: int = 100, total_limit: int = 500):
    """
    Fetch recent public posts matching `query` using X API v2 recent search.
    `query` supports X's search operators, e.g.:
        '"young adult science fiction" lang:en -is:retweet'
    """
    tweets = []
    paginator = tweepy.Paginator(
        client.search_recent_tweets,
        query=query,
        max_results=max_results,
        tweet_fields=["created_at", "public_metrics", "lang", "author_id"],
        user_fields=["location", "public_metrics", "verified"],
        expansions=["author_id"],
        limit=(total_limit // max_results) + 1,
    )

    users_by_id = {}
    for page in paginator:
        if page.includes and "users" in page.includes:
            for u in page.includes["users"]:
                users_by_id[u.id] = u
        if page.data:
            for t in page.data:
                tweets.append(t)
        if len(tweets) >= total_limit:
            break
        time.sleep(1)  # be polite even within rate limits

    return tweets[:total_limit], users_by_id


# ---------------------------------------------------------------------------
# 3. Build a DataFrame of posts + public author fields
# ---------------------------------------------------------------------------
def build_dataframe(tweets, users_by_id):
    rows = []
    for t in tweets:
        user = users_by_id.get(t.author_id)
        metrics = t.public_metrics or {}
        rows.append({
            "id": t.id,
            "created_at": t.created_at,
            "text": t.text,
            "lang": t.lang,
            "like_count": metrics.get("like_count", 0),
            "retweet_count": metrics.get("retweet_count", 0),
            "reply_count": metrics.get("reply_count", 0),
            "quote_count": metrics.get("quote_count", 0),
            # Self-reported, free-text profile field — NOT geocoded/inferred
            "author_location_raw": getattr(user, "location", None) if user else None,
            "author_followers": user.public_metrics.get("followers_count") if user else None,
            "author_verified": getattr(user, "verified", None) if user else None,
        })
    df = pd.DataFrame(rows)
    df["engagement_score"] = (
        df["like_count"] + 2 * df["retweet_count"] + df["reply_count"] + df["quote_count"]
    )
    return df


# ---------------------------------------------------------------------------
# 4. Text analytics
# ---------------------------------------------------------------------------
STOPWORDS = set("""
the a an and or but if is are was were be been being to of in on for with
as at by from this that these those it its i you he she they we our your
their rt via amp
""".split())


def extract_keywords(text: str):
    text = re.sub(r"http\S+", "", text)           # strip URLs
    text = re.sub(r"[^A-Za-z0-9#@_\s]", " ", text)  # strip punctuation
    words = text.lower().split()
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def analyze_text_content(df: pd.DataFrame):
    all_words = Counter()
    hashtags = Counter()
    mentions = Counter()
    sentiments = []

    for text in df["text"]:
        words = extract_keywords(text)
        all_words.update(words)
        hashtags.update(w for w in words if w.startswith("#"))
        mentions.update(w for w in words if w.startswith("@"))

        polarity = TextBlob(text).sentiment.polarity
        if polarity > 0.1:
            sentiments.append("positive")
        elif polarity < -0.1:
            sentiments.append("negative")
        else:
            sentiments.append("neutral")

    df = df.copy()
    df["sentiment"] = sentiments

    return {
        "top_keywords": all_words.most_common(20),
        "top_hashtags": hashtags.most_common(15),
        "top_mentions": mentions.most_common(15),
        "sentiment_counts": Counter(sentiments),
        "df_with_sentiment": df,
    }


# ---------------------------------------------------------------------------
# 5. Posting-time patterns
# ---------------------------------------------------------------------------
def analyze_timing(df: pd.DataFrame):
    ts = pd.to_datetime(df["created_at"])
    by_hour = ts.dt.hour.value_counts().sort_index()
    by_dow = ts.dt.day_name().value_counts()
    return by_hour, by_dow


# ---------------------------------------------------------------------------
# 6. Audience signals (public, non-inferred only)
# ---------------------------------------------------------------------------
def analyze_audience(df: pd.DataFrame):
    """
    Uses ONLY what accounts chose to make public:
      - self-reported free-text `location` field (not geocoded to avoid
        false precision — many users put jokes, fictional places, etc.)
      - detected post language
      - follower count / verified status, as a rough reach proxy
    Does NOT attempt to infer age, gender, ethnicity, or political views.
    """
    lang_dist = df["lang"].value_counts()
    # Only count non-null, non-empty self-reported locations
    locations = df["author_location_raw"].dropna()
    locations = locations[locations.str.strip() != ""]
    top_self_reported_locations = locations.value_counts().head(15)

    return {
        "language_distribution": lang_dist,
        "top_self_reported_locations": top_self_reported_locations,
        "avg_followers": df["author_followers"].mean(),
        "verified_share": df["author_verified"].mean() if df["author_verified"].notna().any() else None,
    }


# ---------------------------------------------------------------------------
# 7. Report
# ---------------------------------------------------------------------------
def print_report(df, text_analysis, by_hour, by_dow, audience):
    print("=" * 70)
    print(f"ANALYTICS REPORT — {len(df)} posts analyzed")
    print("=" * 70)

    print("\n--- ENGAGEMENT ---")
    print(f"Total likes:     {df['like_count'].sum():,}")
    print(f"Total retweets:  {df['retweet_count'].sum():,}")
    print(f"Total replies:   {df['reply_count'].sum():,}")
    print(f"Avg engagement score per post: {df['engagement_score'].mean():.1f}")
    top_post = df.loc[df["engagement_score"].idxmax()]
    print(f"Top post ({top_post['engagement_score']} engagement): {top_post['text'][:120]!r}")

    print("\n--- TOP KEYWORDS ---")
    for word, count in text_analysis["top_keywords"]:
        print(f"  {word:<20} {count}")

    print("\n--- TOP HASHTAGS ---")
    for tag, count in text_analysis["top_hashtags"]:
        print(f"  {tag:<20} {count}")

    print("\n--- SENTIMENT ---")
    for label, count in text_analysis["sentiment_counts"].items():
        pct = 100 * count / len(df)
        print(f"  {label:<10} {count:>4}  ({pct:.1f}%)")

    print("\n--- POSTING TIME (by hour, UTC) ---")
    print(by_hour.to_string())

    print("\n--- POSTING TIME (by day of week) ---")
    print(by_dow.to_string())

    print("\n--- LANGUAGE DISTRIBUTION ---")
    print(audience["language_distribution"].to_string())

    print("\n--- SELF-REPORTED AUTHOR LOCATIONS (free text, unverified) ---")
    print(audience["top_self_reported_locations"].to_string())

    print(f"\nAvg. author follower count: {audience['avg_followers']:.0f}")
    if audience["verified_share"] is not None:
        print(f"Share of verified authors: {audience['verified_share']*100:.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    QUERY = '"young adult science fiction" lang:en -is:retweet'

    print(f"Fetching posts for query: {QUERY}")
    tweets, users_by_id = fetch_posts(QUERY, max_results=100, total_limit=300)
    print(f"Fetched {len(tweets)} posts.")

    df = build_dataframe(tweets, users_by_id)
    text_analysis = analyze_text_content(df)
    by_hour, by_dow = analyze_timing(df)
    audience = analyze_audience(df)

    print_report(df, text_analysis, by_hour, by_dow, audience)

    # Optional: save raw + analyzed data for further work
    out_path = "x_ya_scifi_posts.csv"
    text_analysis["df_with_sentiment"].to_csv(out_path, index=False)
    print(f"\nSaved full dataset to {out_path}")
