"""
Bluesky Content & Engagement Analytics — Streamlit App
=======================================================

Same dashboard as the X version, but powered by Bluesky's open AT Protocol
API (free, no paid credits). Type a topic, fetch recent public posts, and
explore engagement, sentiment, keywords/hashtags, posting-time patterns,
and language mix.

Run locally:
    pip install streamlit requests pandas seaborn matplotlib textblob
    # Optional but recommended (post search may require a login):
    export BSKY_HANDLE="yourname.bsky.social"
    export BSKY_APP_PASSWORD="xxxx-xxxx-xxxx-xxxx"   # an APP PASSWORD, not your real one
    streamlit run bluesky_analytics_app.py

Scope note: uses only Bluesky's official public API. No scraping, and no
inference of private attributes (age/gender/ethnicity/politics) about
individual users. Bluesky profiles have no location field, so there is no
location chart; audience signals are limited to post language and public
follower counts.
"""

import os
import re
import time
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st
from textblob import TextBlob

sns.set_theme(style="whitegrid")

PUBLIC_API = "https://public.api.bsky.app/xrpc"   # no login needed (if allowed)
PDS_API = "https://bsky.social/xrpc"               # used with a logged-in session

BSKY_HANDLE = os.environ.get("BSKY_HANDLE")
BSKY_APP_PASSWORD = os.environ.get("BSKY_APP_PASSWORD")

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
# Bluesky API helpers
# ---------------------------------------------------------------------------
@st.cache_resource(ttl=3000, show_spinner=False)
def get_session_token():
    """Log in with an app password (if configured). Returns an access JWT or None."""
    if not (BSKY_HANDLE and BSKY_APP_PASSWORD):
        return None
    r = requests.post(
        f"{PDS_API}/com.atproto.server.createSession",
        json={"identifier": BSKY_HANDLE, "password": BSKY_APP_PASSWORD},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["accessJwt"]


def xrpc_get(method: str, params: dict, token=None, retries: int = 3):
    base = PDS_API if token else PUBLIC_API
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for _ in range(retries):
        r = requests.get(f"{base}/{method}", params=params, headers=headers, timeout=30)
        if r.status_code == 429:
            try:
                wait = int(r.headers.get("Retry-After", 5))
            except ValueError:
                wait = 5
            time.sleep(min(wait, 60))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Rate limited by Bluesky. Wait a minute and try again.")


def fetch_follower_counts(posts, token):
    """Public follower counts per author DID, in batches of 25. Best-effort."""
    dids = list({p["author"]["did"] for p in posts if p.get("author", {}).get("did")})
    counts = {}
    for i in range(0, len(dids), 25):
        try:
            data = xrpc_get("app.bsky.actor.getProfiles", {"actors": dids[i:i + 25]}, token)
        except Exception:
            break
        for prof in data.get("profiles", []):
            counts[prof["did"]] = prof.get("followersCount")
        time.sleep(0.3)
    return counts


def posts_to_dataframe(posts, followers):
    rows = []
    for p in posts:
        rec = p.get("record", {}) or {}
        author = p.get("author", {}) or {}
        langs = rec.get("langs") or []
        rkey = p.get("uri", "").split("/")[-1]
        handle = author.get("handle")
        rows.append({
            "uri": p.get("uri"),
            "post_url": f"https://bsky.app/profile/{handle}/post/{rkey}" if handle else None,
            "created_at": rec.get("createdAt") or p.get("indexedAt"),
            "text": rec.get("text", ""),
            "lang": langs[0] if langs else None,
            "like_count": p.get("likeCount", 0) or 0,
            "repost_count": p.get("repostCount", 0) or 0,
            "reply_count": p.get("replyCount", 0) or 0,
            "quote_count": p.get("quoteCount", 0) or 0,
            "author_followers": followers.get(author.get("did")),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["engagement_score"] = (
        df["like_count"] + 2 * df["repost_count"] + df["reply_count"] + df["quote_count"]
    )
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="ISO8601")
    df["hour"] = df["created_at"].dt.hour
    df["day_of_week"] = df["created_at"].dt.day_name()

    polarities = [TextBlob(t).sentiment.polarity for t in df["text"]]
    df["polarity"] = polarities
    df["sentiment"] = [
        "positive" if p > 0.1 else "negative" if p < -0.1 else "neutral"
        for p in polarities
    ]
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_posts(query: str, lang: str, sort: str, total_limit: int, use_auth: bool):
    token = get_session_token() if use_auth else None
    posts, cursor = [], None
    while len(posts) < total_limit:
        params = {
            "q": query,
            "limit": min(100, total_limit - len(posts)),
            "sort": sort,
        }
        if lang != "any":
            params["lang"] = lang
        if cursor:
            params["cursor"] = cursor
        data = xrpc_get("app.bsky.feed.searchPosts", params, token)
        batch = data.get("posts", [])
        posts.extend(batch)
        cursor = data.get("cursor")
        if not batch or not cursor:
            break
        time.sleep(0.5)

    posts = posts[:total_limit]
    followers = fetch_follower_counts(posts, token) if posts else {}
    return posts_to_dataframe(posts, followers)


# ---------------------------------------------------------------------------
# Page + sidebar
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Bluesky Content Analytics", layout="wide")
st.title("Bluesky Content & Engagement Analytics")
st.caption(
    "Search recent public Bluesky posts via the official AT Protocol API and "
    "explore engagement, sentiment, keywords, and timing patterns."
)

has_creds = bool(BSKY_HANDLE and BSKY_APP_PASSWORD)

with st.sidebar:
    st.header("Search")
    query_input = st.text_input("Topic / phrase", value="young adult science fiction")
    exact = st.checkbox("Match exact phrase", value=True)
    lang = st.selectbox("Language", ["en", "es", "fr", "de", "any"], index=0)
    sort = st.selectbox("Sort by", ["latest", "top"], index=0)
    total_limit = st.slider("Max posts to fetch", 50, 500, 300, step=50)
    run = st.button("Search", type="primary")
    st.caption(
        "Logged in with app password." if has_creds
        else "No Bluesky login configured (BSKY_HANDLE / BSKY_APP_PASSWORD). "
             "Search will be tried anonymously."
    )

if not run and "df" not in st.session_state:
    st.info("Enter a query in the sidebar and click **Search** to begin.")
    st.stop()

if run:
    full_query = f'"{query_input}"' if exact else query_input
    try:
        with st.spinner("Fetching posts from Bluesky..."):
            df = fetch_posts(full_query, lang, sort, total_limit, has_creds)
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else None
        if code in (401, 403) and not has_creds:
            st.error(
                "Bluesky refused anonymous search. Create a free **app password** "
                "(Bluesky > Settings > Privacy and security > App passwords) and set "
                "BSKY_HANDLE and BSKY_APP_PASSWORD as environment variables."
            )
        elif code in (400, 401) and has_creds:
            st.error("Bluesky login or request failed. Check BSKY_HANDLE and BSKY_APP_PASSWORD.")
        else:
            st.error(f"Bluesky API error: {e}")
        st.stop()
    except Exception as e:  # network, rate limit, etc.
        st.error(f"Could not fetch posts: {e}")
        st.stop()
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
col3.metric("Total reposts", f"{df['repost_count'].sum():,}")
col4.metric("Avg. engagement/post", f"{df['engagement_score'].mean():.1f}")

st.divider()

# ---------------------------------------------------------------------------
# Row 1: Sentiment + engagement distribution
# ---------------------------------------------------------------------------
c1, c2 = st.columns(2)

with c1:
    st.subheader("Sentiment distribution")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(
        data=df, x="sentiment", order=["positive", "neutral", "negative"],
        hue="sentiment", palette="viridis", legend=False, ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Number of posts")
    st.pyplot(fig)
    plt.close(fig)

with c2:
    st.subheader("Engagement score distribution")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.histplot(df["engagement_score"], bins=30, kde=df["engagement_score"].nunique() > 1,
                 color="steelblue", ax=ax)
    ax.set_xlabel("Engagement score (likes + 2×reposts + replies + quotes)")
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Row 2: Posting-time heatmap + engagement vs. followers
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
    plt.close(fig)

with c4:
    st.subheader("Engagement vs. follower count")
    scatter_df = df[df["author_followers"].fillna(0) > 0]
    if scatter_df.empty:
        st.info("Follower counts were not available for this result set.")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(
            data=scatter_df, x="author_followers", y="engagement_score",
            hue="sentiment", palette="viridis", alpha=0.7, ax=ax,
        )
        ax.set_xscale("log")
        ax.set_xlabel("Author follower count (log scale)")
        ax.set_ylabel("Engagement score")
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------------------
# Row 3: Top keywords / hashtags
# ---------------------------------------------------------------------------
st.subheader("Top keywords & hashtags")

all_words, hashtags = Counter(), Counter()
for text in df["text"]:
    words = extract_keywords(text)
    all_words.update(words)
    hashtags.update(w for w in words if w.startswith("#"))

c5, c6 = st.columns(2)

with c5:
    if all_words:
        top_kw = pd.DataFrame(all_words.most_common(15), columns=["keyword", "count"])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.barplot(data=top_kw, x="count", y="keyword",
                    hue="keyword", palette="crest", legend=False, ax=ax)
        ax.set_title("Top keywords")
        st.pyplot(fig)
        plt.close(fig)

with c6:
    if hashtags:
        top_ht = pd.DataFrame(hashtags.most_common(15), columns=["hashtag", "count"])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.barplot(data=top_ht, x="count", y="hashtag",
                    hue="hashtag", palette="flare", legend=False, ax=ax)
        ax.set_title("Top hashtags")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No hashtags found in this result set.")

# ---------------------------------------------------------------------------
# Row 4: Audience signals (public only)
# ---------------------------------------------------------------------------
st.subheader("Audience signals (public only)")
st.caption(
    "Limited to what accounts make public: post language and follower counts. "
    "Not used to infer age, gender, ethnicity, or political views."
)

c7, c8 = st.columns(2)

with c7:
    lang_counts = df["lang"].dropna().value_counts().head(10).reset_index()
    lang_counts.columns = ["lang", "count"]
    if lang_counts.empty:
        st.info("No language tags in this result set.")
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=lang_counts, x="count", y="lang",
                    hue="lang", palette="viridis", legend=False, ax=ax)
        ax.set_title("Post language")
        st.pyplot(fig)
        plt.close(fig)

with c8:
    followers = df["author_followers"].dropna()
    followers = followers[followers > 0]
    if followers.empty:
        st.info("Follower counts were not available for this result set.")
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(followers, bins=25, log_scale=True, color="teal", ax=ax)
        ax.set_title("Author follower counts")
        ax.set_xlabel("Followers (log scale)")
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------------------
# Raw data + download
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Raw data")
st.dataframe(
    df[[
        "created_at", "text", "lang", "sentiment", "like_count",
        "repost_count", "reply_count", "engagement_score",
        "author_followers", "post_url",
    ]].sort_values("engagement_score", ascending=False),
    use_container_width=True,
)

st.download_button(
    "Download full dataset as CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="bluesky_analytics_export.csv",
    mime="text/csv",
)
