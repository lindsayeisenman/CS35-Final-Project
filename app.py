# %%

import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
import math
import random
import json
import re
import glob
import io
from datetime import timezone
from geopy.geocoders import Nominatim
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import openai

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Should I Go?",
    page_icon="🎤",
    layout="wide"
)

# ─────────────────────────────────────────
# STYLING
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 3.5rem;
    font-weight: 900;
    background: linear-gradient(135deg, #1DB954, #191414);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.subtitle {
    font-size: 1.1rem;
    color: #888;
    margin-top: 0;
    margin-bottom: 2rem;
}

.concert-card {
    background: #111;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    border-left: 4px solid #1DB954;
}

.concert-card.maybe {
    border-left-color: #F59E0B;
}

.concert-card.skip {
    border-left-color: #EF4444;
}

.concert-card.discovery {
    border-left-color: #8B5CF6;
    background: #0d0d1a;
}

.artist-name {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: white;
    margin: 0;
}

.concert-detail {
    color: #aaa;
    font-size: 0.9rem;
    margin: 0.2rem 0;
}

.label-badge {
    display: inline-block;
    padding: 0.2rem 0.8rem;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 500;
    margin-bottom: 0.5rem;
}

.badge-go { background: #1DB954; color: black; }
.badge-maybe { background: #F59E0B; color: black; }
.badge-skip { background: #EF4444; color: white; }
.badge-discovery { background: #8B5CF6; color: white; }

.why-text {
    color: #ccc;
    font-size: 0.9rem;
    font-style: italic;
    margin-top: 0.5rem;
}

.ticket-link {
    color: #1DB954;
    font-size: 0.85rem;
    text-decoration: none;
}

.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    color: white;
    margin: 2rem 0 1rem 0;
    border-bottom: 1px solid #333;
    padding-bottom: 0.5rem;
}

.stat-box {
    background: #111;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}

.stat-number {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    color: #1DB954;
    font-weight: 700;
}

.stat-label {
    color: #888;
    font-size: 0.85rem;
}

.stButton > button {
    background: #1DB954;
    color: black;
    font-weight: 600;
    border: none;
    border-radius: 25px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    width: 100%;
}

.stButton > button:hover {
    background: #1ed760;
    color: black;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────
geolocator = Nominatim(user_agent="should_i_go_app")

def get_latlong(city_name):
    try:
        location = geolocator.geocode(city_name, language="en")
        if location:
            return location.latitude, location.longitude
    except:
        pass
    return None, None

def haversine(lat1, lng1, lat2, lng2):
    R = 3958.8
    lat1, lng1, lat2, lng2 = map(math.radians, [float(lat1), float(lng1), float(lat2), float(lng2)])
    dlat, dlng = lat2 - lat1, lng2 - lng1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng/2)**2
    return round(R * 2 * math.asin(math.sqrt(a)), 1)

# ─────────────────────────────────────────
# STEP 1: FANDOM SCORE
# ─────────────────────────────────────────
def compute_fandom_scores(uploaded_files):
    df_list = []
    for f in uploaded_files:
        try:
            temp = pd.read_json(f)
            # Only keep rows that have artist metadata (audio tracks)
            # Video files have no master_metadata_album_artist_name
            if 'master_metadata_album_artist_name' in temp.columns:
                df_list.append(temp)
            else:
                st.info(f"Skipping {f.name} — no music data found")
        except Exception as e:
            st.warning(f"Could not read {f.name}: {e}")

    if not df_list:
        st.error("None of your uploaded files contain Spotify audio history. Please upload your Streaming_History_Audio_*.json files.")
        return None

    df = pd.concat(df_list, ignore_index=True)
    df['ts'] = pd.to_datetime(df['ts'], utc=True)
    df = df.sort_values('ts')

    # Keep original column name throughout — same as notebook
    ARTIST_COL = 'master_metadata_album_artist_name'

    # Drop podcasts / null artists
    df = df[df[ARTIST_COL].notna()]

    # STEP 1A: Play count & listen time
    plays = df[df['ms_played'] > 30000].copy()
    skips = df[df['ms_played'] <= 30000].groupby(ARTIST_COL).size().rename('skip_count')

    play_count     = plays.groupby(ARTIST_COL).size().rename('play_count')
    listen_time_ms = plays.groupby(ARTIST_COL)['ms_played'].sum().rename('listen_time_ms')
    listen_time_hrs = (listen_time_ms / 3_600_000).rename('listen_time_hrs')

    artist_stats = pd.concat([play_count, listen_time_ms, listen_time_hrs, skips], axis=1).fillna(0)
    artist_stats['total_plays_raw'] = artist_stats['play_count'] + artist_stats['skip_count']
    artist_stats['skip_rate'] = (
        artist_stats['skip_count'] / artist_stats['total_plays_raw'].replace(0, np.nan)
    ).fillna(0)

    # STEP 1C: Recency score
    now = pd.Timestamp.now(tz=timezone.utc)
    last_played = plays.groupby(ARTIST_COL)['ts'].max().rename('last_played')
    artist_stats = artist_stats.join(last_played)
    days_since = (now - artist_stats['last_played']).dt.days
    artist_stats['recency_score'] = np.exp(-days_since / 365)

    # STEP 1D: Consistency score
    plays['week'] = plays['ts'].dt.to_period('W')
    total_weeks = plays['week'].nunique()
    weeks_per_artist = plays.groupby(ARTIST_COL)['week'].nunique().rename('weeks_listened')
    artist_stats = artist_stats.join(weeks_per_artist)
    artist_stats['consistency_score'] = artist_stats['weeks_listened'] / total_weeks

    # STEP 1E: Log normalize
    def log_normalize(series):
        logged = np.log1p(series)
        mn, mx = logged.min(), logged.max()
        return (logged - mn) / (mx - mn) if mx != mn else logged * 0

    artist_stats['play_count_norm']  = log_normalize(artist_stats['play_count'])
    artist_stats['listen_time_norm'] = log_normalize(artist_stats['listen_time_ms'])
    artist_stats['recency_norm']     = artist_stats['recency_score']
    artist_stats['consistency_norm'] = artist_stats['consistency_score']
    artist_stats['skip_penalty']     = artist_stats['skip_rate']

    # STEP 1F: Fandom score — exact same weights as notebook
    artist_stats['fandom_score'] = (
        0.30 * artist_stats['play_count_norm'] +
        0.30 * artist_stats['listen_time_norm'] +
        0.20 * artist_stats['recency_norm'] +
        0.20 * artist_stats['consistency_norm'] -
        0.10 * artist_stats['skip_penalty']
    ).clip(0, 1)

    # Rename index to 'artist' at the very end so the rest of the app works
    artist_stats.index.name = 'artist'

    return artist_stats

# ─────────────────────────────────────────
# STEP 2: TICKETMASTER
# ─────────────────────────────────────────
TM_API_KEY = st.secrets["TM_API_KEY"]
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
BASE_URL = "https://app.ticketmaster.com/discovery/v2/events.json"

def get_event_price(event_id):
    try:
        url = f"https://app.ticketmaster.com/discovery/v2/events/{event_id}.json"
        r = requests.get(url, params={"apikey": TM_API_KEY}, timeout=10)
        data = r.json()
        pr = data.get("priceRanges", [])
        if pr:
            return pr[0].get("min"), pr[0].get("max")
    except:
        pass
    return None, None

def get_concerts(artist_name, latlong, home_lat, home_lng):
    params = {
        "apikey": TM_API_KEY,
        "keyword": artist_name,
        "latlong": latlong,
        "radius": "60",
        "unit": "miles",
        "classificationName": "music",
        "size": 5,
        "sort": "date,asc",
    }
    try:
        r = requests.get(BASE_URL, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        events = data.get("_embedded", {}).get("events", [])
        results = []

        dummy_min = round(random.uniform(35, 150), 2)
        dummy_max = round(random.uniform(dummy_min + 20, dummy_min + 200), 2)

        for event in events:
            name = event.get("name", "Unknown")
            url  = event.get("url", "")
            date = event.get("dates", {}).get("start", {}).get("localDate", "TBD")
            evt_time = event.get("dates", {}).get("start", {}).get("localTime", "TBD")

            venues     = event.get("_embedded", {}).get("venues", [{}])
            venue      = venues[0].get("name", "Unknown venue")
            city_name  = venues[0].get("city", {}).get("name", "Unknown city")
            state_name = venues[0].get("state", {}).get("name", "")
            lat        = venues[0].get("location", {}).get("latitude", None)
            lng        = venues[0].get("location", {}).get("longitude", None)

            try:
                home_distance = haversine(home_lat, home_lng, float(lat), float(lng)) if lat and lng else None
            except:
                home_distance = None

            classifications = event.get("classifications", [{}])
            genre    = classifications[0].get("genre", {}).get("name", "Unknown")
            subgenre = classifications[0].get("subGenre", {}).get("name", "Unknown")

            price_ranges = event.get("priceRanges", [])
            if price_ranges:
                min_price = price_ranges[0].get("min", None)
                max_price = price_ranges[0].get("max", None)
            else:
                min_price = None
                max_price = None

            if min_price is None:
                min_price = dummy_min
                max_price = dummy_max

            status = event.get("dates", {}).get("status", {}).get("code", "")
            if status == "cancelled":
                continue

            attractions = event.get("_embedded", {}).get("attractions", [])
            attraction_names = [a.get("name", "").lower() for a in attractions]
            if attractions and artist_name.lower() not in attraction_names:
                continue

            tribute_keywords = ["tribute", "cover", "celebrates", "salute", "experience", "legacy", "vs.", "starring"]
            if any(k in name.lower() for k in tribute_keywords):
                continue

            results.append({
                "artist": artist_name,
                "event_name": name,
                "date": date,
                "time": evt_time,
                "venue": venue,
                "city": city_name,
                "state": state_name,
                "lat": lat,
                "lng": lng,
                "min_price": min_price,
                "max_price": max_price,
                "on_sale": status,
                "url": url,
                "distance_from_home": home_distance,
                "genre": genre,
                "subgenre": subgenre,
            })
        return results
    except Exception as e:
        return []

# ─────────────────────────────────────────
# STEP 3: CONCERT SCORING + RANDOM FOREST
# ─────────────────────────────────────────
def price_score_fn(min_price, max_budget):
    if pd.isna(min_price): return 0.5
    if min_price >= max_budget: return 0.0
    return 1.0 - (min_price / max_budget)

def distance_score_fn(miles, max_distance=60):
    if pd.isna(miles): return 0.5
    if miles >= max_distance: return 0.0
    return 1.0 - (miles / max_distance)

def urgency_score_fn(date):
    if pd.isna(date): return 0.5
    today = pd.Timestamp.now()
    days_away = (date - today).days
    if days_away < 0 or days_away > 365: return 0.0
    return 1.0 - (days_away / 365)

def assign_label(score):
    if score >= 0.6: return "GO"
    elif score >= 0.35: return "MAYBE"
    else: return "SKIP"

def generate_why(row):
    reasons = []
    verdict = row['rf_label']

    if row['fandom_score'] >= 0.6:
        reasons.append(f"you're a huge fan (fandom score {row['fandom_score']:.2f})")
    elif row['fandom_score'] >= 0.35:
        reasons.append(f"you like them but aren't obsessed (fandom score {row['fandom_score']:.2f})")
    else:
        reasons.append(f"low fandom score ({row['fandom_score']:.2f}) — not a top artist for you")

    if pd.notna(row.get('min_price')):
        if row['price_score'] >= 0.7:
            reasons.append(f"tickets are affordable (${row['min_price']:.0f})")
        elif row['price_score'] >= 0.4:
            reasons.append(f"tickets are mid-range (${row['min_price']:.0f})")
        else:
            reasons.append(f"tickets are pricey (${row['min_price']:.0f})")

    if pd.notna(row.get('distance_from_home')):
        if row['distance_score'] >= 0.7:
            reasons.append(f"venue is close ({row['distance_from_home']:.1f} mi)")
        elif row['distance_score'] >= 0.4:
            reasons.append(f"venue is a reasonable drive ({row['distance_from_home']:.1f} mi)")
        else:
            reasons.append(f"venue is far ({row['distance_from_home']:.1f} mi)")

    if row['urgency_score'] >= 0.6:
        reasons.append("concert is coming up soon — don't wait!")
    elif row['urgency_score'] >= 0.3:
        reasons.append("still some time before the show")

    verdict_phrase = {"GO": "You should GO —", "MAYBE": "MAYBE —", "SKIP": "Consider skipping —"}.get(verdict, "")
    return f"{verdict_phrase} {', '.join(reasons)}."

def score_and_predict(concerts_df, max_budget):
    concerts_df = concerts_df.copy()
    concerts_df['price_score']    = concerts_df['min_price'].apply(lambda x: price_score_fn(x, max_budget))
    concerts_df['distance_score'] = concerts_df['distance_from_home'].apply(distance_score_fn)
    concerts_df['urgency_score']  = concerts_df['date'].apply(urgency_score_fn)

    concerts_df['concert_score'] = (
        0.50 * concerts_df['fandom_score'] +
        0.25 * concerts_df['price_score'] +
        0.15 * concerts_df['distance_score'] +
        0.10 * concerts_df['urgency_score']
    ).clip(0, 1)

    concerts_df['label'] = concerts_df['concert_score'].apply(assign_label)

    features = ['fandom_score', 'price_score', 'distance_score', 'urgency_score']
    X = concerts_df[features]
    y = concerts_df['label']

    rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    rf.fit(X, y)

    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X, y)

    concerts_df['rf_label']      = rf.predict(X)
    concerts_df['rf_confidence'] = rf.predict_proba(X).max(axis=1)
    concerts_df['why']           = concerts_df.apply(generate_why, axis=1)

    return concerts_df, rf, dt, features

# ─────────────────────────────────────────
# STEP 4: GPT DISCOVERY
# ─────────────────────────────────────────
def get_gpt_discovery(top_artists, latlong, home_lat, home_lng, openai_key):
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    already_tried = set(top_artists)
    discovery_concerts = []
    max_attempts = 5

    progress = st.progress(0, text="Asking GPT for recommendations...")

    for attempt in range(max_attempts):
        progress.progress((attempt + 1) / max_attempts, text=f"GPT attempt {attempt + 1}/{max_attempts}...")

        prompt = f"""
I listen to these artists a lot: {', '.join(top_artists[:10])}.
Suggest 15 artists I might enjoy that are NOT in this list: {', '.join(already_tried)}.
These should be artists who are currently active and likely touring in 2026.
Focus on similar genre, vibe, and style. Prioritize artists known for frequent touring.
Return ONLY a JSON array of artist names, nothing else. Example: ["Artist One", "Artist Two"]
"""
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a music recommendation expert. Return only valid JSON arrays, no extra text."},
                    {"role": "user", "content": prompt}
                ]
            )
            raw = response.choices[0].message.content.strip()
            try:
                suggested = json.loads(raw)
            except:
                match = re.search(r'\[.*\]', raw, re.DOTALL)
                suggested = json.loads(match.group()) if match else []

            for artist in suggested:
                # Check if GPT suggested someone already in your top 50
                # Use lowercase comparison to catch capitalization differences
                if any(artist.lower() == known.lower() for known in top_artists):
                    continue  # skip — already a known artist
                
                already_tried.add(artist)
                concerts = get_concerts(artist, latlong, home_lat, home_lng)
                for c in concerts:
                    c['fandom_score'] = 0.0
                    c['discovery'] = True
                discovery_concerts.extend(concerts)
                time.sleep(0.3)

            if discovery_concerts:
                break
        except Exception as e:
            st.warning(f"GPT attempt {attempt + 1} failed: {e}")

    progress.empty()
    return discovery_concerts

# ─────────────────────────────────────────
# UI
# ─────────────────────────────────────────
st.markdown('<p class="main-title">🎤 Should I Go?</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Your personalized concert recommender, powered by your Spotify history</p>', unsafe_allow_html=True)

# ── SIDEBAR ──
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    uploaded_files = st.file_uploader(
        "Upload your Spotify Audio history JSON files",
        type="json",
        accept_multiple_files=True,
        help="Upload only the Streaming_History_Audio_*.json files, not the Video file"
    )

    st.markdown("---")
    search_city = st.text_input("🏙️ Search city", placeholder="Los Angeles or Paris, France")
    home_city   = st.text_input("🏠 Home city",   placeholder="Rancho Palos Verdes, CA")    
    max_budget  = st.slider("💰 Max ticket budget", 25, 500, 150, step=25, format="$%d")

    st.markdown("---")
    use_gpt = st.checkbox("🔍 Enable GPT discovery mode", value=False)
    openai_key = OPENAI_API_KEY

    st.markdown("---")
    run_button = st.button("🎵 Find My Concerts")

# ── MAIN ──
if run_button:
    if not uploaded_files:
        st.error("Please upload your Spotify history JSON files.")
        st.stop()
    if not search_city or not home_city:
        st.error("Please enter both a search city and home city.")
        st.stop()

    # Get coordinates
    with st.spinner("Looking up your cities..."):
        search_lat, search_lng = get_latlong(search_city)
        home_lat, home_lng     = get_latlong(home_city)

    if search_lat is None:
        st.error(f"Could not find '{search_city}'. Try a different city name.")
        st.stop()
    if home_lat is None:
        st.error(f"Could not find '{home_city}'. Try a different city name.")
        st.stop()

    latlong = f"{search_lat},{search_lng}"

    # ── FANDOM SCORES ──
    with st.spinner("Analyzing your Spotify listening history..."):
        artist_stats = compute_fandom_scores(uploaded_files)

    if artist_stats is None:
        st.error("Could not process your Spotify files.")
        st.stop()

    top_artists_list = (
        artist_stats.sort_values('fandom_score', ascending=False)
        .head(50).index.tolist()
    )

    # Stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="stat-box"><div class="stat-number">{len(artist_stats):,}</div><div class="stat-label">Artists in history</div></div>', unsafe_allow_html=True)
    with col2:
        total_hrs = round(artist_stats['listen_time_hrs'].sum())
        st.markdown(f'<div class="stat-box"><div class="stat-number">{total_hrs:,}</div><div class="stat-label">Hours listened</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-box"><div class="stat-number">{top_artists_list[0]}</div><div class="stat-label">Top artist</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="stat-box"><div class="stat-number">{search_city}</div><div class="stat-label">Searching near</div></div>', unsafe_allow_html=True)

    # ── FETCH CONCERTS ──
    all_concerts = []
    progress_bar = st.progress(0, text="Searching Ticketmaster...")

    for i, artist in enumerate(top_artists_list):
        progress_bar.progress((i + 1) / len(top_artists_list), text=f"Searching: {artist}...")
        concerts = get_concerts(artist, latlong, home_lat, home_lng)
        all_concerts.extend(concerts)
        time.sleep(0.3)

    progress_bar.empty()

    if not all_concerts:
        st.warning("No concerts found near your city. Try a different city or expand your search.")
        st.stop()

    concerts_df = pd.DataFrame(all_concerts)
    concerts_df = concerts_df.join(
        artist_stats[['fandom_score']],
        on='artist'
    )
    concerts_df['date'] = pd.to_datetime(concerts_df['date'], errors='coerce')
    concerts_df = concerts_df.drop_duplicates(subset=['artist', 'event_name', 'date'])

    # ── SCORE + PREDICT ──
    with st.spinner("Running your personalized recommendations..."):
        scored_df, rf_model, dt_model, features = score_and_predict(concerts_df, max_budget)

    scored_df = scored_df.sort_values('concert_score', ascending=False)

    # ── RESULTS ──
    st.markdown('<p class="section-header">🎟️ Your Concert Recommendations</p>', unsafe_allow_html=True)

    label_counts = scored_df['rf_label'].value_counts()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="stat-box"><div class="stat-number" style="color:#1DB954">{label_counts.get("GO", 0)}</div><div class="stat-label">✅ GO</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-box"><div class="stat-number" style="color:#F59E0B">{label_counts.get("MAYBE", 0)}</div><div class="stat-label">🤔 MAYBE</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-box"><div class="stat-number" style="color:#EF4444">{label_counts.get("SKIP", 0)}</div><div class="stat-label">❌ SKIP</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    for _, row in scored_df.iterrows():
        label = row['rf_label']
        card_class = {"GO": "concert-card", "MAYBE": "concert-card maybe", "SKIP": "concert-card skip"}.get(label, "concert-card")
        badge_class = {"GO": "badge-go", "MAYBE": "badge-maybe", "SKIP": "badge-skip"}.get(label, "badge-go")
        label_emoji = {"GO": "GO", "MAYBE": "MAYBE", "SKIP": "SKIP"}.get(label, label)

        date_str  = str(row['date'])[:10] if pd.notna(row['date']) else "TBD"
        price_str = f"${row['min_price']:.0f}–${row['max_price']:.0f}" if pd.notna(row.get('min_price')) else "Price TBD"
        dist_str  = f"{row['distance_from_home']:.1f} mi from home" if pd.notna(row.get('distance_from_home')) else ""
        conf_str  = f"{row['rf_confidence']:.0%} confidence"

        st.markdown(f"""
        <div class="{card_class}">
            <span class="label-badge {badge_class}">{label_emoji}</span>
            <span style="color:#888; font-size:0.8rem; margin-left:0.5rem">{conf_str}</span>
            <p class="artist-name">{row['artist']}</p>
            <p class="concert-detail">📅 {date_str} &nbsp;|&nbsp; 🏟️ {row['venue']}, {row['city']} &nbsp;|&nbsp; 🎫 {price_str} &nbsp;|&nbsp; 📍 {dist_str}</p>
            <p class="why-text">💬 {row['why']}</p>
            {'<a class="ticket-link" href="' + row['url'] + '" target="_blank">🎟️ Buy tickets on Ticketmaster →</a>' if row.get('url') else ''}
        </div>
        """, unsafe_allow_html=True)

    # ── DECISION TREE VIZ ──
    st.markdown('<p class="section-header">🌳 How the Model Decides</p>', unsafe_allow_html=True)

    col_tree, col_importance = st.columns(2)

    with col_tree:
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#111')
        ax.set_facecolor('#111')
        plot_tree(dt_model, feature_names=features, class_names=dt_model.classes_,
                  filled=True, rounded=True, fontsize=9, ax=ax)
        plt.title("Decision Tree Rules", color='white', fontsize=12)
        st.pyplot(fig)
        plt.close()

    with col_importance:
        importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_facecolor('#111')
        ax2.set_facecolor('#111')
        colors = ['#1DB954', '#F59E0B', '#EF4444', '#8B5CF6']
        importances.plot(kind='bar', color=colors, ax=ax2)
        ax2.set_title("What matters most?", color='white')
        ax2.tick_params(colors='white')
        ax2.set_facecolor('#111')
        for spine in ax2.spines.values():
            spine.set_edgecolor('#333')
        plt.xticks(rotation=0, color='white')
        plt.yticks(color='white')
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    # ── GPT DISCOVERY ──
    if use_gpt and openai_key:
        st.markdown('<p class="section-header">🔍 Discovery Mode — Artists You Might Love</p>', unsafe_allow_html=True)
        st.caption("GPT analyzed your top artists and found similar ones with upcoming concerts near you")

        discovery_raw = get_gpt_discovery(top_artists_list, latlong, home_lat, home_lng, openai_key)

        if discovery_raw:
            discovery_df = pd.DataFrame(discovery_raw)
            discovery_df['date'] = pd.to_datetime(discovery_df['date'], errors='coerce')
            discovery_df['price_score']    = discovery_df['min_price'].apply(lambda x: price_score_fn(x, max_budget))
            discovery_df['distance_score'] = discovery_df['distance_from_home'].apply(distance_score_fn)
            discovery_df['discovery_score'] = (
                0.5 * discovery_df['price_score'] +
                0.5 * discovery_df['distance_score']
            )
            discovery_df = discovery_df.sort_values('discovery_score', ascending=False)

            for _, row in discovery_df.iterrows():
                date_str  = str(row['date'])[:10] if pd.notna(row['date']) else "TBD"
                price_str = f"${row['min_price']:.0f}–${row['max_price']:.0f}" if pd.notna(row.get('min_price')) else "Price TBD"
                dist_str  = f"{row['distance_from_home']:.1f} mi from home" if pd.notna(row.get('distance_from_home')) else ""

                st.markdown(f"""
                <div class="concert-card discovery">
                    <span class="label-badge badge-discovery">🔍 NEW DISCOVERY</span>
                    <p class="artist-name">{row['artist']}</p>
                    <p class="concert-detail">📅 {date_str} &nbsp;|&nbsp; 🏟️ {row['venue']}, {row['city']} &nbsp;|&nbsp; 🎫 {price_str} &nbsp;|&nbsp; 📍 {dist_str}</p>
                    <p class="why-text">💬 GPT recommended based on your love of {', '.join(top_artists_list[:3])}</p>
                    {'<a class="ticket-link" href="' + row['url'] + '" target="_blank">🎟️ Buy tickets on Ticketmaster →</a>' if row.get('url') else ''}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No discovery concerts found near your city this time.")

    # ── FANDOM TABLE ──
    with st.expander("📊 View your full fandom score breakdown"):
        top_30 = artist_stats.sort_values('fandom_score', ascending=False).head(30)[
            ['fandom_score', 'play_count', 'listen_time_hrs', 'skip_rate']
        ].copy()
        top_30.columns = ['Fandom Score', 'Plays', 'Hours', 'Skip Rate']
        top_30['Fandom Score'] = top_30['Fandom Score'].round(3)
        top_30['Hours'] = top_30['Hours'].round(1)
        top_30['Skip Rate'] = (top_30['Skip Rate'] * 100).round(1).astype(str) + '%'
        st.dataframe(top_30, use_container_width=True)

else:
    # Landing state
    st.markdown("""
    <div style="text-align:center; padding: 4rem 2rem; color: #555;">
        <div style="font-size: 4rem">🎤</div>
        <p style="font-size: 1.2rem; color: #777; margin-top: 1rem">
            Upload your Spotify history, enter your city, and find out which concerts you should actually go to.
        </p>
        <p style="font-size: 0.9rem; color: #555; margin-top: 2rem">
            ← Fill in the settings on the left to get started
        </p>
    </div>
    """, unsafe_allow_html=True)
# %%
