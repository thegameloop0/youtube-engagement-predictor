import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import google.generativeai as genai

st.set_page_config(page_title="YouTube Engagement Predictor", page_icon="📈", layout="centered")

# =========================================================
# 1. LOAD SAVED MODEL ARTIFACTS FROM DAY 1
#    If you put the .pkl files in a subfolder (e.g. "models/"),
#    change the paths below to match, e.g. "models/youtube_model.pkl"
# =========================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/youtube_model.pkl")
    category_encoder = joblib.load("models/category_encoder.pkl")
    category_list = joblib.load("models/category_list.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    feature_importance = joblib.load("models/feature_importance.pkl")
    return model, category_encoder, category_list, feature_columns, feature_importance

model, category_encoder, category_list, feature_columns, feature_importance = load_artifacts()

# pandas dt.dayofweek: Monday=0 ... Sunday=6 (this MUST match training)
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Plain-English labels for each engineered feature (used under the chart)
FEATURE_LABELS = {
    "title_length": "Title length (character count) is a factor in this category.",
    "title_word_count": "Number of words in the title matters in this category.",
    "title_exclamation_count": "Using '!' in the title shifts predicted engagement here.",
    "title_question_count": "Using '?' in the title shifts predicted engagement here.",
    "tag_count": "How many tags you use matters in this category.",
    "description_length": "Description length (character count) matters in this category.",
    "description_word_count": "Description word count matters in this category.",
    "upload_day": "Which day of the week you post matters in this category.",
    "upload_hour": "What hour you post matters in this category.",
    "category_encoded": "Category itself is a strong driver of engagement.",
}

st.title("📈 YouTube Engagement Predictor")
st.write("Enter your planned video details to get a predicted engagement score and coaching tips.")

# =========================================================
# 2. INPUT FIELDS (must match spec exactly)
# =========================================================
title = st.text_input("Video title")
tags = st.text_input("Tags (comma-separated)", placeholder="e.g. gaming, funny, tutorial")
description = st.text_area("Brief description")
category = st.selectbox("Category", category_list)
day = st.selectbox("Planned posting day of week", DAY_NAMES)
hour = st.selectbox("Planned posting hour (0-23)", list(range(24)))

# =========================================================
# 3. PREDICT BUTTON
# =========================================================
if st.button("Predict Engagement Score"):
    if not title.strip():
        st.warning("Please enter a video title first.")
    else:
        # ---- Feature extraction: MUST mirror the Day 1 training code exactly ----
        title_length = len(title)
        title_word_count = len(title.split())
        title_exclamation_count = title.count("!")
        title_question_count = title.count("?")

        tag_list = [t.strip() for t in tags.split(",") if t.strip() != ""]
        tag_count = len(tag_list)

        description_length = len(description)
        description_word_count = len(description.split())

        upload_day = DAY_NAMES.index(day)  # 0=Monday ... 6=Sunday, matches training
        upload_hour = hour

        # If the typed category somehow isn't one the encoder has seen, fail gracefully
        try:
            category_encoded = category_encoder.transform([category])[0]
        except ValueError:
            st.error("This category wasn't in the training data. Pick another one.")
            st.stop()

        input_row = pd.DataFrame([{
            "title_length": title_length,
            "title_word_count": title_word_count,
            "title_exclamation_count": title_exclamation_count,
            "title_question_count": title_question_count,
            "tag_count": tag_count,
            "description_length": description_length,
            "description_word_count": description_word_count,
            "upload_day": upload_day,
            "upload_hour": upload_hour,
            "category_encoded": category_encoded,
        }])

        # Enforce the exact column order the model was trained on
        input_row = input_row[feature_columns]

        # ---- Predict ----
        raw_score = model.predict(input_row)[0]
        score = float(np.clip(raw_score, 0, 100))

        # Stash everything the Gemini step needs, since Streamlit reruns the script
        st.session_state["last_score"] = score
        st.session_state["last_category"] = category
        st.session_state["last_title"] = title
        st.session_state["last_tags"] = tags
        st.session_state["last_description"] = description

        st.subheader(f"Predicted Engagement Score: {score:.1f} / 100")
        st.progress(min(int(score), 100))

        # ---- Feature importance bar chart ----
        st.subheader("What matters most for this prediction")
        imp_df = feature_importance.sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(imp_df["Feature"], imp_df["Importance"], color="#FF4B4B")
        ax.set_xlabel("Importance")
        ax.set_title("Feature Importance (from the trained model)")
        st.pyplot(fig)

        st.markdown("**In plain English:**")
        top_factors = feature_importance.sort_values("Importance", ascending=False).head(3)
        top_factor_names = list(top_factors["Feature"])
        for feat in top_factor_names:
            st.write(f"- {FEATURE_LABELS.get(feat, feat)}")

        st.session_state["top_factors"] = top_factor_names

# =========================================================
# 4. GEMINI CONTENT COACH (separate, clearly-labeled step)
# =========================================================
st.divider()
st.subheader("🤖 Content Coach")
st.caption("Get plain-English feedback and title ideas based on your predicted score.")

if st.button("Get Content Coach Feedback"):
    if "last_score" not in st.session_state:
        st.warning("Predict your engagement score first, then request feedback.")
    else:
        # Store your key as an environment variable OR in .streamlit/secrets.toml
        # as GEMINI_API_KEY = "your-key-here"  (never hardcode it or commit it to GitHub)
        api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)

        if not api_key:
            st.error("No Gemini API key found. Set GEMINI_API_KEY as an environment variable "
                      "or in .streamlit/secrets.toml before using this feature.")
        else:
            genai.configure(api_key=api_key)
            gemini_model = genai.GenerativeModel("gemini-3.1-flash-lite")

            prompt = f"""
You are a YouTube content coach helping a solo creator.

Predicted engagement score: {st.session_state['last_score']:.1f} / 100
Category: {st.session_state.get('last_category', 'Unknown')}
Top factors driving this score: {', '.join(st.session_state.get('top_factors', []))}
Video title: {st.session_state.get('last_title', '')}
Tags: {st.session_state.get('last_tags', '')}
Description: {st.session_state.get('last_description', '')}

Write, in plain English:
1. Three short sentences explaining why the video likely got this score.
2. Two alternative title suggestions that could improve engagement.
3. One quick, concrete tip about tags or posting time.

Keep the whole response under 150 words. No markdown headers, just plain sentences.
"""

            with st.spinner("Asking your content coach..."):
                try:
                    response = gemini_model.generate_content(prompt)
                    st.success("Feedback ready!")
                    st.write(response.text)
                except Exception as e:
                    st.error(f"Something went wrong calling Gemini: {e}")
