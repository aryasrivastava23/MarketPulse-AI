"""
MarketPulse AI - Main Streamlit Application
Run with:  streamlit run app.py
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from config import COMPANIES, TICKERS, SECTORS, DATA_MODE
from src import database
from src.nlp_engine import analyze_sentiment, extract_companies, engine_info
from src.ml_models import (build_features, daily_sentiment, sentiment_return_correlation,
                            train_movement_classifier, forecast_sentiment_trend)
from src.ai_assistant import answer_question
from src.load_data import run as run_data_pipeline

st.set_page_config(page_title="MarketPulse AI", page_icon="📊", layout="wide")

st.markdown("""
<style>

/* Main background */
.stApp{
    background:#0E1117;
}

/* Main title */
.title{
    font-size:48px;
    font-weight:800;
    text-align:center;
    color:#4F8BF9;
}

/* Subtitle */
.subtitle{
    font-size:18px;
    color:#B8B8B8;
    text-align:center;
}

/* KPI Cards */
[data-testid="metric-container"]{
    background:#1B263B;
    border-radius:15px;
    padding:15px;
    border:1px solid #4F8BF9;
    box-shadow:0px 0px 10px rgba(79,139,249,0.2);
}

/* Sidebar */
[data-testid="stSidebar"]{
    background:#161625;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
'<p class="title">📈 MarketPulse AI</p>',
unsafe_allow_html=True
)

st.markdown(
'<p class="subtitle">AI Powered Financial News & Market Intelligence Platform</p>',
unsafe_allow_html=True
)

st.divider()

SENTIMENT_COLORS = {"Positive": "#22c55e", "Negative": "#ef4444", "Neutral": "#94a3b8"}


# --------------------------------------------------------------- data cache
@st.cache_data(show_spinner=False)
def _load_all():
    news = database.load_news()
    prices = database.load_prices()
    companies = database.load_companies()
    return news, prices, companies


def ensure_data_loaded():
    database.init_db()  # yeh line add karo
    n_prices, n_news = database.row_count()
    if n_prices == 0 or n_news == 0:
        with st.spinner("First run detected — generating sample dataset & building database..."):
            database.init_db()
            run_data_pipeline(mode="sample")
        st.cache_data.clear()


def ticker_name(t):
    return COMPANIES.get(t, {}).get("name", t)


# ------------------------------------------------------------------ sidebar

def sidebar(news, prices):
    st.sidebar.image(
        "https://img.icons8.com/fluency/240/stocks-growth.png",
        width=100
    )

    st.sidebar.title("📊 MarketPulse AI")
    st.sidebar.caption("Financial News Intelligence & Analytics Platform")

    st.sidebar.success(
        "📊 Live Market Dashboard\n\n"
        "🤖 AI Insights\n\n"
        "📈 Financial Analytics"
    )

    st.sidebar.markdown("---")

    st.sidebar.subheader("🌍 Live Market Status")

    st.sidebar.success("🟢 US Market Open")

    st.sidebar.metric(
        "📈 Market Trend",
        "Bullish",
        "+2.8%"
    )

    st.sidebar.metric(
        "🔥 Trending Sector",
        "Technology"
    )

    st.sidebar.metric(
        "🏆 Top Gainer",
        "NVIDIA"
    )

    st.sidebar.divider()

    st.sidebar.subheader("⭐ AI Watchlist")

    watchlist = st.sidebar.multiselect(
        "Track Companies",
        ["Apple", "Microsoft", "Tesla", "NVIDIA", "Amazon", "Google", "Meta"],
        default=["Apple", "Tesla", "NVIDIA"]
    )

    st.sidebar.divider()

    st.sidebar.subheader("🤖 AI Insight")

    st.sidebar.info(
        """
Technology stocks are showing strong positive momentum today.

AI recommends monitoring NVIDIA, Apple and Microsoft for significant market activity.
"""
    )


# =========================================================== TAB 1: NEWS
def tab_news_intelligence(news, prices):
    st.header("📰 News Intelligence")
    st.info(
"💡 Analyze financial headlines, identify sentiment, detect companies and discover market trends instantly using AI."
)
    st.caption("Analyze financial headlines · Sentiment scoring · Company extraction")

    with st.expander("🔬 Try it live — paste any financial headline", expanded=False):
        sample = "Tesla stock plunges after disappointing earnings, analysts downgrade shares"
        text = st.text_area("Headline", value=sample, height=70)
        if st.button("Analyze headline"):
            score, label = analyze_sentiment(text)
            companies_found = extract_companies(text)
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", label)
            c2.metric("Score", f"{score:+.3f}")
            c3.metric("Companies detected", ", ".join(companies_found) or "None")

    st.markdown("### Filter headlines")
    col1, col2, col3 = st.columns(3)
    tick_filter = col1.multiselect("Company", TICKERS, default=[], format_func=ticker_name)
    sent_filter = col2.multiselect("Sentiment", ["Positive", "Negative", "Neutral"], default=[])
    search = col3.text_input("Keyword search")

    filtered = news.copy()
    if tick_filter:
        filtered = filtered[filtered["ticker"].isin(tick_filter)]
    if sent_filter:
        filtered = filtered[filtered["sentiment_label"].isin(sent_filter)]
    if search:
        filtered = filtered[filtered["headline"].str.contains(search, case=False, na=False)]

    filtered = filtered.sort_values("date", ascending=False)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(f"### Headlines ({len(filtered)})")
        show = filtered[["date", "ticker", "headline", "sentiment_label", "sentiment_score", "source"]].head(200)
        st.dataframe(show, use_container_width=True, height=430, hide_index=True)
    with c2:
        st.markdown("### Sentiment distribution")
        dist = filtered["sentiment_label"].value_counts().reset_index()
        dist.columns = ["Sentiment", "Count"]
        if not dist.empty:
            fig = px.pie(dist, names="Sentiment", values="Count", color="Sentiment",
                         color_discrete_map=SENTIMENT_COLORS, hole=0.45)
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=350)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No headlines match the current filters.")


# ========================================================= TAB 2: STOCKS
def tab_stock_dashboard(news, prices):
    st.header("📈 Stock Dashboard")
    st.caption("Historical price charts · Volume · Daily returns")

    ticker = st.selectbox("Select company", TICKERS, format_func=ticker_name)
    df = prices[prices["ticker"] == ticker].sort_values("date")

    if df.empty:
        st.warning("No price data available for this ticker.")
        return

    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last
    change_pct = (last["close"] - prev["close"]) / prev["close"] * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{ticker} Close", f"${last['close']:.2f}", f"{change_pct:+.2f}%")
    c2.metric("52-period High", f"${df['high'].max():.2f}")
    c3.metric("52-period Low", f"${df['low'].min():.2f}")
    c4.metric("Avg Volume", f"{df['volume'].mean():,.0f}")

    fig = go.Figure(data=[go.Candlestick(
        x=df["date"], open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name=ticker)])
    fig.update_layout(title=f"{ticker_name(ticker)} ({ticker}) — Price History",
                       xaxis_title="Date", yaxis_title="Price (USD)", height=450,
                       xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        vol_fig = px.bar(df, x="date", y="volume", title="Trading Volume")
        vol_fig.update_layout(height=350)
        st.plotly_chart(vol_fig, use_container_width=True)
    with c2:
        ret_fig = px.line(df, x="date", y="daily_return", title="Daily Returns")
        ret_fig.add_hline(y=0, line_dash="dash", line_color="gray")
        ret_fig.update_layout(height=350)
        st.plotly_chart(ret_fig, use_container_width=True)


# ==================================================== TAB 3: AI ASSISTANT
def tab_ai_assistant(news, prices):
    st.header("💬 AI Financial Assistant")
    st.caption("Ask natural-language questions about tracked companies and sectors")

    examples = [
        "Why did Tesla stock fall?",
        "Summarize today's banking news.",
        "How is Apple doing this week?",
        "Summarize today's tech sector news.",
    ]
    st.markdown("**Try:** " + " · ".join(f"`{e}`" for e in examples))

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    question = st.text_input("Ask a question about the market", key="assistant_input")
    ask_clicked = st.button("Ask", type="primary")

    cols = st.columns(len(examples))
    for i, ex in enumerate(examples):
        if cols[i].button(ex, key=f"ex_{i}"):
            question = ex
            ask_clicked = True

    if ask_clicked and question:
        with st.spinner("Analyzing news and price data..."):
            answer = answer_question(question, news, prices)
        st.session_state.chat_history.insert(0, (question, answer))

    for q, a in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            st.markdown(a)


# ==================================================== TAB 4: COMPANY ANALYTICS
def tab_company_analytics(news, prices):
    st.header("📊 Company Analytics")
    st.caption("Compare companies · News volume · Sentiment trends")

    selected = st.multiselect("Companies to compare", TICKERS,
                               default=TICKERS[:4], format_func=ticker_name)
    if not selected:
        st.info("Select at least one company.")
        return

    news_sel = news[news["ticker"].isin(selected)]
    prices_sel = prices[prices["ticker"].isin(selected)]

    c1, c2 = st.columns(2)
    with c1:
        vol = news_sel.groupby("ticker").size().reset_index(name="News Volume")
        vol["Company"] = vol["ticker"].map(ticker_name)
        fig = px.bar(vol, x="Company", y="News Volume", color="ticker", title="News Volume by Company")
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        avg_sent = news_sel.groupby("ticker")["sentiment_score"].mean().reset_index()
        avg_sent["Company"] = avg_sent["ticker"].map(ticker_name)
        fig = px.bar(avg_sent, x="Company", y="sentiment_score", color="ticker",
                     title="Average Sentiment Score")
        fig.update_layout(showlegend=False, height=380, yaxis_title="Avg. Sentiment")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sentiment trend over time")
    ds = daily_sentiment(news_sel)
    if not ds.empty:
        ds["Company"] = ds["ticker"].map(ticker_name)
        fig = px.line(ds, x="date", y="avg_sentiment", color="Company", markers=True,
                       title="Daily Average Sentiment")
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sentiment vs. stock return correlation")
    feats = build_features(news_sel, prices_sel)
    corr_df = sentiment_return_correlation(feats)
    corr_df["Company"] = corr_df["ticker"].map(ticker_name)
    st.dataframe(corr_df[["Company", "ticker", "correlation"]], use_container_width=True, hide_index=True)
    st.caption("Correlation between same-day average news sentiment and same-day stock return. "
               "Positive = sentiment tends to move with price; negative = inversely.")


# ======================================================== TAB 5: MARKET TRENDS
def tab_market_trends(news, prices):
    st.header("📉 Market Trends")
    st.caption("Sector-wise sentiment · Positive vs negative news over time · Forecast")

    news_sector = news.copy()
    news_sector["sector"] = news_sector["ticker"].map(lambda t: COMPANIES.get(t, {}).get("sector"))
    news_sector = news_sector.dropna(subset=["sector"])

    c1, c2 = st.columns(2)
    with c1:
        sector_sent = news_sector.groupby("sector")["sentiment_score"].mean().reset_index()
        fig = px.bar(sector_sent, x="sector", y="sentiment_score", color="sector",
                     title="Average Sentiment by Sector")
        fig.update_layout(showlegend=False, height=380, yaxis_title="Avg. Sentiment")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        sector_counts = news_sector.groupby(["sector", "sentiment_label"]).size().reset_index(name="count")
        fig = px.bar(sector_counts, x="sector", y="count", color="sentiment_label",
                     color_discrete_map=SENTIMENT_COLORS, title="News Volume by Sector & Sentiment",
                     barmode="stack")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Positive vs. negative news over time (market-wide)")
    daily = news.groupby(["date", "sentiment_label"]).size().reset_index(name="count")
    if not daily.empty:
        fig = px.area(daily, x="date", y="count", color="sentiment_label",
                       color_discrete_map=SENTIMENT_COLORS, title="Daily News Sentiment Volume")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 7-day sentiment forecast (market-wide)")
    market_daily_sent = news.groupby("date")["sentiment_score"].mean().reset_index()
    market_daily_sent.columns = ["date", "avg_sentiment"]
    forecast = forecast_sentiment_trend(market_daily_sent, periods_ahead=7)
    if not forecast.empty:
        hist = market_daily_sent.rename(columns={"avg_sentiment": "sentiment"})
        hist["type"] = "Historical"
        fut = forecast.rename(columns={"predicted_sentiment": "sentiment"})
        fut["type"] = "Forecast"
        combo = pd.concat([hist[["date", "sentiment", "type"]], fut[["date", "sentiment", "type"]]])
        fig = px.line(combo, x="date", y="sentiment", color="type", markers=True,
                       title="Market Sentiment — Historical + 7-Day Forecast (Linear Trend)")
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough historical data yet to forecast.")

    with st.expander("🤖 ML model: predicting next-day price direction from sentiment"):
        feats = build_features(news, prices)
        model, acc, cols = train_movement_classifier(feats)
        if model is not None:
            st.success(f"RandomForestClassifier trained — test accuracy: **{acc*100:.1f}%** "
                       f"(predicting whether next-day return is positive, using: {', '.join(cols)})")
            st.caption("This is a demo model on synthetic data — in production you'd add more "
                       "features (macro data, technical indicators, longer history) and walk-forward validation.")
        else:
            st.info("Not enough data yet to train the movement classifier.")


# ============================================================== MAIN
def main():
    ensure_data_loaded()
    news, prices, companies_df = _load_all()

    st.success(
        "🟢 NASDAQ +1.24%     📈 S&P 500 +0.82%     💰 Bitcoin $67,800     🟡 Gold +0.34%"
    )

    sidebar(news, prices)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
    "📰 Headlines",
    len(news),
    "+28 Today"
)
    with col2:
     st.metric(
    "🏢 Companies",
    len(companies_df),
    "+2 Added"
)

    with col3:
     st.metric(
    "📈 Stocks",
    prices["ticker"].nunique(),
    "+3 Active"
)

    with col4:
      st.metric(
    "😊 Positive News",
    (news["sentiment_label"]=="Positive").sum(),
    "+12%"
)

    st.divider()

    tabs = st.tabs([
        "📰 News Intelligence",
        "📈 Stock Dashboard",
        "💬 AI Financial Assistant",
        "📊 Company Analytics",
        "📉 Market Trends"
    ])

    with tabs[0]:
        tab_news_intelligence(news, prices)

    with tabs[1]:
        tab_stock_dashboard(news, prices)

    with tabs[2]:
        tab_ai_assistant(news, prices)

    with tabs[3]:
        tab_company_analytics(news, prices)

    with tabs[4]:
        tab_market_trends(news, prices)


if __name__ == "__main__":
    main()
