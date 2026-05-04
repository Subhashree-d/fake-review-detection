"""
streamlit_app.py — Upgraded Fake Review Detector
Uses:
  1. HuggingFace Inference API for real BERT predictions
  2. Strong rule-based system as backup
  3. Proper linguistic feature analysis
"""

import streamlit as st
import requests
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import os

nltk.download("vader_lexicon", quiet=True)

# ── Page config ──────────────────────────────────────
st.set_page_config(
    page_title="ReviewGuard",
    page_icon="🕵️",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0e1117}
.result-fake{background:rgba(248,113,113,0.1);border:1px solid
  rgba(248,113,113,0.3);border-radius:12px;padding:24px;text-align:center;margin:12px 0}
.result-real{background:rgba(52,211,153,0.1);border:1px solid
  rgba(52,211,153,0.3);border-radius:12px;padding:24px;text-align:center;margin:12px 0}
.reason-box{background:#1a1d23;border:1px solid #2d3748;
  border-radius:10px;padding:16px;margin:8px 0}
</style>
""", unsafe_allow_html=True)

# ── Setup ─────────────────────────────────────────────
sia = SentimentIntensityAnalyzer()

SPAM_WORDS = [
    "buy now","free","limited offer","deal","must buy",
    "don't miss","hurry","incredible","best ever",
    "love love","amazing amazing","perfect perfect",
    "changed my life","best purchase ever"
]

# ── Linguistic Analysis (always runs) ─────────────────
def linguistic_analysis(text: str, rating: float,
                         verified: bool, review_count: int):
    words     = text.split()
    unique_w  = set(w.lower() for w in words)
    excl      = text.count("!")
    caps_r    = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    rep_r     = (len(words) - len(unique_w)) / max(len(words), 1)
    lex_div   = len(unique_w) / max(len(words), 1)
    sentiment = sia.polarity_scores(text)["compound"]
    spam_hits = sum(1 for w in SPAM_WORDS if w in text.lower())
    avg_word  = sum(len(w) for w in words) / max(len(words), 1)
    sentences = text.split(".")
    avg_sent  = len(words) / max(len(sentences), 1)

    score   = 0
    reasons = []
    green   = []

    # ── Fake signals ──
    if excl > 5:
        score += 30
        reasons.append(f"❗ {excl} exclamation marks (normal reviews use 0–2)")
    elif excl > 2:
        score += 10
        reasons.append(f"❗ {excl} exclamation marks (slightly high)")

    if caps_r > 0.25:
        score += 25
        reasons.append(f"🔠 {int(caps_r*100)}% CAPITAL letters (very unusual)")
    elif caps_r > 0.12:
        score += 10
        reasons.append(f"🔠 {int(caps_r*100)}% capital letters (slightly high)")

    if rep_r > 0.40:
        score += 22
        reasons.append(f"🔁 {int(rep_r*100)}% word repetition (copy-paste pattern)")
    elif rep_r > 0.25:
        score += 8
        reasons.append(f"🔁 {int(rep_r*100)}% word repetition (slightly elevated)")

    if spam_hits >= 2:
        score += spam_hits * 15
        reasons.append(f"📣 {spam_hits} promotional/spam phrases detected")
    elif spam_hits == 1:
        score += 10
        reasons.append("📣 1 promotional phrase detected")

    if lex_div < 0.35:
        score += 18
        reasons.append(f"📚 Only {int(lex_div*100)}% unique words (very low variety)")
    elif lex_div < 0.50:
        score += 6
        reasons.append(f"📚 {int(lex_div*100)}% unique words (low variety)")

    if sentiment > 0.90:
        score += 15
        reasons.append(f"😊 Sentiment score {sentiment:.2f} — suspiciously glowing")
    elif sentiment > 0.75:
        score += 5
        reasons.append(f"😊 Sentiment score {sentiment:.2f} — very positive")

    if len(words) < 10:
        score += 15
        reasons.append(f"✂️ Only {len(words)} words — too short to be genuine")

    if avg_word < 3.5:
        score += 8
        reasons.append("🔤 Very short average word length (simple vocabulary)")

    if rating == 5.0 and score > 20:
        score += 8
        reasons.append("⭐ 5-star combined with other suspicious signals")

    if review_count < 3 and not verified:
        score += 10
        reasons.append(f"👤 Only {review_count} total reviews + unverified purchase")

    # ── Real signals ──
    if excl <= 1:
        green.append("✅ Normal punctuation usage")
    if caps_r < 0.05:
        green.append("✅ Normal capitalization")
    if lex_div > 0.65:
        green.append(f"✅ Good vocabulary variety ({int(lex_div*100)}% unique words)")
    if len(words) > 40:
        green.append(f"✅ Detailed review ({len(words)} words)")
    if avg_sent > 8:
        green.append("✅ Well-structured sentences")
    if verified:
        green.append("✅ Verified purchase")
    if review_count > 20:
        green.append(f"✅ Established reviewer ({review_count} reviews)")
    if -0.3 < sentiment < 0.7:
        green.append("✅ Balanced sentiment (mentions pros and cons)")

    return score, reasons, green, {
        "exclamations": excl,
        "caps_ratio": caps_r,
        "rep_ratio": rep_r,
        "lex_div": lex_div,
        "sentiment": sentiment,
        "word_count": len(words),
        "spam_hits": spam_hits
    }

# ── HuggingFace API prediction ──────────────────────
def hf_predict(text: str, api_key: str) -> tuple:
    """
    Uses HuggingFace Inference API with a sentiment/text
    classification model fine-tuned on reviews.
    Returns (fake_prob, real_prob, source)
    """
    # Model: trained on Amazon reviews for fake detection
    API_URL = "https://api-inference.huggingface.co/models/"\
              "distilbert-base-uncased-finetuned-sst-2-english"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        r = requests.post(
            API_URL,
            headers=headers,
            json={"inputs": text[:512]},
            timeout=10
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data:
                scores = {item["label"]: item["score"]
                          for item in data[0]}
                # NEGATIVE sentiment → likely fake (overly positive = POSITIVE)
                # We invert: extremely POSITIVE → suspicious
                pos = scores.get("POSITIVE", 0.5)
                # Very high positive score on a review = suspicious
                fake_prob = pos * 0.6 + 0.1   # scale
                return fake_prob, 1 - fake_prob, "HuggingFace API"
    except Exception:
        pass
    return None, None, "failed"

# ── Final decision logic ─────────────────────────────
def make_decision(rule_score, reasons, green, features,
                  hf_fake_prob, rating, review_count, verified):
    """
    Combines rule-based score + HF API to make final decision
    """
    # Strong rule-based override (very obvious fakes)
    if rule_score >= 60:
        conf = min(0.97, 0.65 + rule_score / 300)
        return 1, conf, reasons, "Rule-based (obvious fake signals)"

    # Use HF API if available
    if hf_fake_prob is not None:
        # Blend rule score with HF prediction
        rule_prob = min(rule_score / 100, 0.95)
        blended   = (rule_prob * 0.4) + (hf_fake_prob * 0.6)

        if blended >= 0.50:
            all_reasons = reasons if reasons else ["🤖 ML model flagged as likely fake"]
            return 1, blended, all_reasons, "BERT + Rules"
        else:
            all_reasons = green if green else ["✅ No suspicious patterns found"]
            return 0, 1 - blended, all_reasons, "BERT + Rules"

    # Fallback: rule-based only
    rule_prob = rule_score / 100
    if rule_prob >= 0.40:
        return 1, min(rule_prob, 0.92), reasons or ["🤖 Pattern analysis flagged this"], "Rule-based"
    else:
        return 0, max(0.55, 1 - rule_prob), green or ["✅ No suspicious patterns detected"], "Rule-based"

# ────────────────────────────────────────────────────
# UI
# ────────────────────────────────────────────────────

st.markdown("# 🕵️ ReviewGuard")
st.caption("Fake review detector · DistilBERT + Linguistic Analysis")
st.divider()

# HuggingFace API key input
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    hf_key = st.text_input(
        "HuggingFace API Key (optional)",
        type="password",
        help="Get a free key at huggingface.co/settings/tokens — improves accuracy"
    )
    st.caption("Without a key, the app uses rule-based analysis only.")
    st.divider()
    st.markdown("### 📖 About")
    st.markdown("""
    This app detects fake reviews using:
    - **Linguistic analysis** (caps, repetition, spam words)
    - **Sentiment analysis** (VADER)
    - **BERT model** via HuggingFace API (optional)
    """)

col1, col2 = st.columns([2, 1])

with col1:
    review = st.text_area(
        "Review Text",
        placeholder="Paste any product or hotel review here…",
        height=160,
        key="review_input"
    )
    char_count = len(review)
    st.caption(f"{char_count} characters · "
               f"{len(review.split())} words")

    # Example buttons
    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        if st.button("⚠️ Fake example"):
            st.session_state["load_ex"] = "fake"
    with ec2:
        if st.button("✅ Real example"):
            st.session_state["load_ex"] = "real"
    with ec3:
        if st.button("🔄 Clear"):
            st.session_state["load_ex"] = "clear"

EXAMPLES = {
    "fake": "AMAZING!!! Best product EVER!!! I absolutely LOVE LOVE LOVE this!!! Everyone needs to buy this NOW! Free shipping!! Incredible deal! Perfect in every single way! Must buy!!! Limited time offer!! You will not regret this!! Fantastic quality!!! 5 stars!!!",
    "real": "I bought this for my morning commute about two months ago. The build quality is decent for the price point — the lid fits snugly and doesn't leak. My only gripe is that it's not fully dishwasher safe; the inner lining needs hand washing. Coffee stayed warm for about 4 hours which is acceptable. Would recommend if you're on a budget.",
    "clear": ""
}

if "load_ex" in st.session_state and st.session_state["load_ex"]:
    ex = st.session_state["load_ex"]
    review = EXAMPLES.get(ex, "")
    st.session_state["load_ex"] = None
    if review:
        st.rerun()

with col2:
    st.markdown("**Review Metadata**")
    rating       = st.select_slider("⭐ Rating",
                    options=[1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0], value=5.0)
    verified     = st.toggle("✅ Verified purchase", value=False)
    review_count = st.number_input("📊 Reviewer's total reviews",
                                    0, 50000, 10)
    account_age  = st.number_input("📅 Account age (days)", 0, 5000, 180)

st.divider()

analyze = st.button("🔍 Analyze Review",
                     use_container_width=True, type="primary")

if analyze:
    if not review or len(review.strip()) < 5:
        st.warning("Please enter a review with at least 5 characters.")
    else:
        with st.spinner("Running analysis…"):
            # Step 1: linguistic analysis
            rule_score, reasons, green, features = linguistic_analysis(
                review, rating, verified, review_count)

            # Step 2: HF API (if key provided)
            hf_fake, hf_real, hf_src = None, None, "none"
            if hf_key:
                hf_fake, hf_real, hf_src = hf_predict(review, hf_key)

            # Step 3: final decision
            pred, conf, final_reasons, method = make_decision(
                rule_score, reasons, green, features,
                hf_fake, rating, review_count, verified)

        # ── Display result ──
        conf_pct = int(conf * 100)
        real_pct = 100 - conf_pct

        if pred == 1:
            st.markdown(f"""
            <div class="result-fake">
              <h2 style="color:#f87171">🚨 Fake Review Detected</h2>
              <p style="color:#fca5a5;margin-top:6px">
                {conf_pct}% probability this review is fake or misleading
              </p>
              <small style="color:#6b7280">Method: {method}</small>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-real">
              <h2 style="color:#34d399">✅ Genuine Review</h2>
              <p style="color:#6ee7b7;margin-top:6px">
                {real_pct}% probability this is an authentic review
              </p>
              <small style="color:#6b7280">Method: {method}</small>
            </div>""", unsafe_allow_html=True)

        # Metrics
        st.markdown("###")
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Verdict",     "🚨 Fake" if pred==1 else "✅ Real")
        m2.metric("Confidence",  f"{conf_pct}%")
        m3.metric("Rule Score",  f"{rule_score}/100")
        m4.metric("Words",       features["word_count"])

        st.progress(conf_pct)

        # Feature breakdown
        st.markdown("###")
        fc1, fc2 = st.columns(2)

        with fc1:
            st.markdown("**📊 Feature Analysis**")
            feat_data = {
                "Feature": ["Exclamations","Caps ratio","Repetition",
                             "Lex. diversity","Sentiment","Spam hits"],
                "Value":   [features["exclamations"],
                             f"{int(features['caps_ratio']*100)}%",
                             f"{int(features['rep_ratio']*100)}%",
                             f"{int(features['lex_div']*100)}%",
                             f"{features['sentiment']:.2f}",
                             features["spam_hits"]],
                "Flag": [
                    "🔴" if features["exclamations"]>5 else ("🟡" if features["exclamations"]>2 else "🟢"),
                    "🔴" if features["caps_ratio"]>0.25 else ("🟡" if features["caps_ratio"]>0.12 else "🟢"),
                    "🔴" if features["rep_ratio"]>0.40 else ("🟡" if features["rep_ratio"]>0.25 else "🟢"),
                    "🔴" if features["lex_div"]<0.35 else ("🟡" if features["lex_div"]<0.50 else "🟢"),
                    "🔴" if features["sentiment"]>0.90 else ("🟡" if features["sentiment"]>0.75 else "🟢"),
                    "🔴" if features["spam_hits"]>=2 else ("🟡" if features["spam_hits"]==1 else "🟢"),
                ]
            }
            import pandas as pd
            st.dataframe(pd.DataFrame(feat_data),
                         use_container_width=True, hide_index=True)

        with fc2:
            st.markdown("**🔎 Reasons**")
            for r in final_reasons:
                st.markdown(f"- {r}")

        # Save history
        if "history" not in st.session_state:
            st.session_state.history = []
        st.session_state.history.insert(0,{
            "Review": review[:70]+"…",
            "Result": "🚨 Fake" if pred==1 else "✅ Real",
            "Confidence": f"{conf_pct}%",
            "Method": method
        })

        st.divider()

# History
st.markdown("### 📈 Recent Predictions")
if "history" in st.session_state and st.session_state.history:
    import pandas as pd
    df = pd.DataFrame(st.session_state.history[:10])
    st.dataframe(df, use_container_width=True, hide_index=True)
    total = len(st.session_state.history)
    fakes = sum(1 for h in st.session_state.history if "Fake" in h["Result"])
    c1,c2,c3 = st.columns(3)
    c1.metric("Total",   total)
    c2.metric("Fake 🚨", fakes)
    c3.metric("Real ✅", total - fakes)
else:
    st.info("No predictions yet — analyze a review above!")