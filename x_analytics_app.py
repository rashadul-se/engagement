"""
X (Twitter) Content & Engagement Analytics — Streamlit App
============================================================

A UI on top of X's official API v2 search. Lets you type a query,
fetch recent public posts, and visualize engagement, sentiment,
keyword/hashtag frequency, posting-time patterns, and language mix
with seaborn.

Run with:
    export X_BEARER_TOKEN="your_token_here"
    pip install streamlit tweepy pandas seaborn matplotlib textblob
    streamlit run x_analytics_app.py

Scope note: uses only X's official API (data users made public under
X's Developer Agreement). Does not scrape, and does not infer private
attributes (age/gender/ethnicity/politics) about individual users —
only what's explicitly public (post language, free-text self-reported
profile location, follower counts).
"""

import os
import re
import time
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
import tweepy
from textblob import TextBlob

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="X Content Analytics", layout="wide")
st.title("X (Twitter) Content & Engagement Analytics")
st.caption(
    "Search recent public posts via X's official API and explore engagement, "
    "sentiment, keywords, and timing patterns."
)

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
BEARER_TOKEN = os.environ.get("X_BEARER_TOKEN")
if not BEARER_TOKEN:
    st.error(
        "Missing X_BEARER_TOKEN environment variable. "
        "Get one from developer.x.com and set it before launching this app."
    )
    st.stop()

client = tweepy.Client(bearer_token=BEARER_TOKEN, wait_on_rate_limit=True)

STOPWORDS = set("""
the a an and or but if is are was were be been being to of in on for with
as at by from this that these those it its i you he she they we our your
their rt via amp
""".split())


def extract_keywords(text: str):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^A-Za-z0-9#@_\s]", " ", text)
    words = text.lower().split()
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


# ---------------------------------------------------------------------------
# Fetch + cache
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_posts(query: str, total_limit: int = 300):
    tweets, users_by_id = [], {}
    max_results = 100
    paginator = tweepy.Paginator(
        client.search_recent_tweets,
        query=query,
        max_results=max_results,
        tweet_fields=["created_at", "public_metrics", "lang", "author_id"],
        user_fields=["location", "public_metrics", "verified"],
        expansions=["author_id"],
        limit=(total_limit // max_results) + 1,
    )
    for page in paginator:
        if page.includes and "users" in page.includes:
            for u in page.includes["users"]:
                users_by_id[u.id] = u
        if page.data:
            tweets.extend(page.data)
        if len(tweets) >= total_limit:
            break
        time.sleep(1)

    tweets = tweets[:total_limit]
    rows = []
    for t in tweets:
        user = users_by_id.get(t.author_id)
        m = t.public_metrics or {}
        rows.append({
            "id": t.id,
            "created_at": t.created_at,
            "text": t.text,
            "lang": t.lang,
            "like_count": m.get("like_count", 0),
            "retweet_count": m.get("retweet_count", 0),
            "reply_count": m.get("reply_count", 0),
            "quote_count": m.get("quote_count", 0),
            "author_location_raw": getattr(user, "location", None) if user else None,
            "author_followers": user.public_metrics.get("followers_count") if user else None,
            "author_verified": getattr(user, "verified", None) if user else None,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["engagement_score"] = (
        df["like_count"] + 2 * df["retweet_count"] + df["reply_count"] + df["quote_count"]
    )
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["hour"] = df["created_at"].dt.hour
    df["day_of_week"] = df["created_at"].dt.day_name()

    sentiments, polarities = [], []
    for text in df["text"]:
        polarity = TextBlob(text).sentiment.polarity
        polarities.append(polarity)
        if polarity > 0.1:
            sentiments.append("positive")
        elif polarity < -0.1:
            sentiments.append("negative")
        else:
            sentiments.append("neutral")
    df["sentiment"] = sentiments
    df["polarity"] = polarities

    return df


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Search")
    query_input = st.text_input(
        "Topic / phrase",
        value="young adult science fiction",
    )
    lang = st.selectbox("Language", ["en", "es", "fr", "de", "any"], index=0)
    exclude_retweets = st.checkbox("Exclude retweets", value=True)
    total_limit = st.slider("Max posts to fetch", 50, 500, 300, step=50)
    run = st.button("Search", type="primary")

if not run and "df" not in st.session_state:
    st.info("Enter a query in the sidebar and click **Search** to begin.")
    st.stop()

if run:
    full_query = f'"{query_input}"'
    if lang != "any":
        full_query += f" lang:{lang}"
    if exclude_retweets:
        full_query += " -is:retweet"

    with st.spinner("Fetching posts from X..."):
        df = fetch_posts(full_query, total_limit=total_limit)
    st.session_state["df"] = df
    st.session_state["query"] = full_query
else:
    df = st.session_state["df"]

if df.empty:
    st.warning("No posts found for that query. Try a broader search.")
    st.stop()

st.success(f"Loaded {len(df)} posts for query: `{st.session_state.get('query', query_input)}`")

# ---------------------------------------------------------------------------
# Top-line metrics
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Posts analyzed", len(df))
col2.metric("Total likes", f"{df['like_count'].sum():,}")
col3.metric("Total retweets", f"{df['retweet_count'].sum():,}")
col4.metric("Avg. engagement/post", f"{df['engagement_score'].mean():.1f}")

st.divider()

# ---------------------------------------------------------------------------
# Row 1: Sentiment + Engagement distribution
# ---------------------------------------------------------------------------
c1, c2 = st.columns(2)

with c1:
    st.subheader("Sentiment distribution")
    fig, ax = plt.subplots(figsize=(5, 4))
    sentiment_order = ["positive", "neutral", "negative"]
    sns.countplot(
        data=df, x="sentiment", order=sentiment_order,
        hue="sentiment", palette="viridis", legend=False, ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Number of posts")
    st.pyplot(fig)

with c2:
    st.subheader("Engagement score distribution")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.histplot(df["engagement_score"], bins=30, kde=True, color="steelblue", ax=ax)
    ax.set_xlabel("Engagement score (likes + 2×RT + replies + quotes)")
    st.pyplot(fig)

# ---------------------------------------------------------------------------
# Row 2: Posting time heatmap + hourly volume
# ---------------------------------------------------------------------------
c3, c4 = st.columns(2)

with c3:
    st.subheader("Posting activity: day × hour")
    pivot = (
        df.groupby(["day_of_week", "hour"])
        .size()
        .reset_index(name="count")
        .pivot(index="day_of_week", columns="hour", values="count")
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(pivot, cmap="mako", ax=ax, cbar_kws={"label": "posts"})
    ax.set_xlabel("Hour (UTC)")
    ax.set_ylabel("")
    st.pyplot(fig)

with c4:
    st.subheader("Engagement vs. follower count")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(
        data=df, x="author_followers", y="engagement_score",
        hue="sentiment", palette="viridis", alpha=0.7, ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Author follower count (log scale)")
    ax.set_ylabel("Engagement score")
    st.pyplot(fig)

# ---------------------------------------------------------------------------
# Row 3: Top keywords / hashtags
# ---------------------------------------------------------------------------
st.subheader("Top keywords & hashtags")

all_words = Counter()
hashtags = Counter()
for text in df["text"]:
    words = extract_keywords(text)
    all_words.update(words)
    hashtags.update(w for w in words if w.startswith("#"))

c5, c6 = st.columns(2)

with c5:
    top_kw = pd.DataFrame(all_words.most_common(15), columns=["keyword", "count"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.barplot(
        data=top_kw, x="count", y="keyword",
        hue="keyword", palette="crest", legend=False, ax=ax,
    )
    ax.set_title("Top keywords")
    st.pyplot(fig)

with c6:
    if hashtags:
        top_ht = pd.DataFrame(hashtags.most_common(15), columns=["hashtag", "count"])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.barplot(
            data=top_ht, x="count", y="hashtag",
            hue="hashtag", palette="flare", legend=False, ax=ax,
        )
        ax.set_title("Top hashtags")
        st.pyplot(fig)
    else:
        st.info("No hashtags found in this result set.")

# ---------------------------------------------------------------------------
# Row 4: Language mix + self-reported locations (public, unverified)
# ---------------------------------------------------------------------------
st.subheader("Audience signals (public, self-reported only)")
st.caption(
    "Limited to what accounts chose to make public — post language and "
    "free-text profile location. Not geocoded or used to infer age, "
    "gender, ethnicity, or political views."
)

c7, c8 = st.columns(2)

with c7:
    lang_counts = df["lang"].value_counts().head(10).reset_index()
    lang_counts.columns = ["lang", "count"]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(
        data=lang_counts, x="count", y="lang",
        hue="lang", palette="viridis", legend=False, ax=ax,
    )
    ax.set_title("Post language")
    st.pyplot(fig)

with c8:
    locs = df["author_location_raw"].dropna()
    locs = locs[locs.str.strip() != ""]
    if not locs.empty:
        top_locs = locs.value_counts().head(10).reset_index()
        top_locs.columns = ["location", "count"]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
            data=top_locs, x="count", y="location",
            hue="location", palette="crest", legend=False, ax=ax,
        )
        ax.set_title("Top self-reported profile locations")
        st.pyplot(fig)
    else:
        st.info("No self-reported locations available in this result set.")

# ---------------------------------------------------------------------------
# Raw data + download
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Raw data")
st.dataframe(
    df[[
        "created_at", "text", "lang", "sentiment", "like_count",
        "retweet_count", "reply_count", "engagement_score", "author_followers",
    ]].sort_values("engagement_score", ascending=False),
    use_container_width=True,
)

st.download_button(
    "Download full dataset as CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="x_analytics_export.csv",
    mime="text/csv",
)
