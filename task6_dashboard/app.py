# Netflix Business Insights Dashboard (Task 6)
# Run with:  streamlit run app.py
import os, re
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Netflix Business Insights", page_icon="🎬", layout="wide")
RED, DARK = "#E50914", "#221F1F"
TYPE_COLORS = {"Movie": RED, "TV Show": DARK}

# ---------------------------------------------------------------- data
@st.cache_data
def load_data():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in [os.path.join(here, "netflix_clean.csv"), "netflix_clean.csv"]:
        if os.path.exists(p):
            d = pd.read_csv(p, parse_dates=["date_added"])
            d["type"] = d["type"].astype(str)
            return d
    st.error("netflix_clean.csv not found. Put it in the same folder as app.py.")
    st.stop()

def explode_col(frame, col, drop_unknown=False):
    s = frame[col].dropna().str.split(",").explode().str.strip()
    return s[s != "Unknown"] if drop_unknown else s

def tokenise(s):
    if pd.isna(s) or s == "Unknown":
        return ""
    return " ".join(x.replace(" ", "").lower() for x in str(s).split(","))

# ---------------------------------------------------------------- models
@st.cache_resource
def build_recommender(_df):
    soup = ((_df["listed_in"].apply(tokenise) + " ") * 3
            + _df["director"].apply(tokenise) + " " + _df["cast"].apply(tokenise) + " "
            + _df["description"].fillna("").str.lower().apply(lambda s: re.sub(r"[^a-z\s]", " ", s)))
    return TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2)).fit_transform(soup)

CAT, NUM, TXT = ["rating", "main_country"], ["release_year", "year_added", "n_genres"], "description"

@st.cache_resource
def build_classifier(_df):
    X = _df[CAT + NUM + [TXT]].copy()
    X[TXT] = X[TXT].fillna("")
    y = (_df["type"] == "TV Show").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT),
        ("txt", TfidfVectorizer(stop_words="english", max_features=2000), TXT),
        ("num", StandardScaler(), NUM)])
    pipe = Pipeline([("prep", pre), ("clf", RandomForestClassifier(
        n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=42))]).fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    return pipe, accuracy_score(yte, pred), f1_score(yte, pred, average="macro")

def yearly_series(frame, start=2012):
    y = frame.groupby("year_added").size()
    last = frame["date_added"].max()
    if last.month < 12:                      # drop the incomplete final year
        y = y[y.index < last.year]
    return y[y.index >= start]

def forecast(values, h, model):
    values = values.astype(float)
    if model == "Linear":
        c = np.polyfit(np.arange(len(values)), values, 1)
        out = np.polyval(c, np.arange(len(values), len(values) + h))
    else:
        out = ExponentialSmoothing(values, trend="add", damped_trend=True).fit().forecast(h)
    return np.clip(out, 0, None)

# ---------------------------------------------------------------- page
df = load_data()
st.title("🎬 Netflix Business Insights Dashboard")
st.caption("Auspify Data Science Internship | Task 6 | Data: Netflix Movies and TV Shows")

st.sidebar.header("Filters")
types = st.sidebar.multiselect("Type", sorted(df["type"].unique()), default=sorted(df["type"].unique()))
groups = st.sidebar.multiselect("Audience group", sorted(df["rating_group"].unique()),
                                default=sorted(df["rating_group"].unique()))
lo, hi = int(df["year_added"].min()), int(df["year_added"].max())
yr = st.sidebar.slider("Year added", lo, hi, (lo, hi))
d = df[df["type"].isin(types) & df["rating_group"].isin(groups) & df["year_added"].between(*yr)]
st.sidebar.metric("Titles after filters", f"{len(d):,}")
if d.empty:
    st.warning("No titles match these filters. Widen them in the sidebar.")
    st.stop()

tabs = st.tabs(["Overview", "Trends", "Genres & Countries", "Recommender",
                "Forecast", "Type Predictor", "Business Insights"])

# ---- Overview
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Titles", f"{len(d):,}")
    c[1].metric("Movies", f"{(d['type'] == 'Movie').mean() * 100:.1f}%")
    c[2].metric("TV Shows", f"{(d['type'] == 'TV Show').mean() * 100:.1f}%")
    c[3].metric("Countries", explode_col(d, "country", True).nunique())
    a, b = st.columns(2)
    a.plotly_chart(px.pie(d, names="type", hole=0.45, title="Movies vs TV Shows",
                          color="type", color_discrete_map=TYPE_COLORS))
    b.plotly_chart(px.histogram(d, x="rating", color="type", title="Ratings",
                                color_discrete_map=TYPE_COLORS).update_xaxes(categoryorder="total descending"))

# ---- Trends
with tabs[1]:
    st.plotly_chart(px.histogram(d, x="year_added", color="type", barmode="stack",
                                 title="Titles added per year", color_discrete_map=TYPE_COLORS))
    st.plotly_chart(px.histogram(d, x="release_year", color="type", nbins=60,
                                 title="Release year of titles", color_discrete_map=TYPE_COLORS))
    months = ["January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"]
    heat = d.pivot_table(index="month_added", columns="year_added", values="show_id",
                         aggfunc="count").reindex(months)
    st.plotly_chart(px.imshow(heat, color_continuous_scale="Reds", aspect="auto",
                              title="When titles were added (month x year)"))

# ---- Genres & Countries
with tabs[2]:
    a, b = st.columns(2)
    ct = explode_col(d, "country", True).value_counts().head(10)
    gn = explode_col(d, "listed_in").value_counts().head(10)
    a.plotly_chart(px.bar(x=ct.values[::-1], y=ct.index[::-1], orientation="h",
                          title="Top 10 countries", labels={"x": "Titles", "y": ""},
                          color_discrete_sequence=[RED]))
    b.plotly_chart(px.bar(x=gn.values[::-1], y=gn.index[::-1], orientation="h",
                          title="Top 10 genres", labels={"x": "Titles", "y": ""},
                          color_discrete_sequence=[DARK]))
    allc = explode_col(d, "country", True).value_counts().reset_index(); allc.columns = ["country", "titles"]
    st.plotly_chart(px.choropleth(allc, locations="country", locationmode="country names",
                                  color="titles", color_continuous_scale="Reds", title="Content by country"))

# ---- Recommender
with tabs[3]:
    st.subheader("Find similar titles")
    X = build_recommender(df)
    title = st.selectbox("Pick a title you liked", sorted(df["title"].unique()))
    n = st.slider("Number of recommendations", 3, 15, 8)
    if st.button("Recommend"):
        i = df.index[df["title"] == title][0]
        sims = linear_kernel(X[i], X).ravel()
        top = sims.argsort()[::-1][1:n + 1]
        out = df.iloc[top][["title", "type", "listed_in", "release_year"]].copy()
        out["similarity"] = sims[top].round(3)
        st.dataframe(out.reset_index(drop=True))
    st.caption("Content-based model: TF-IDF on genres, cast, director and description with cosine similarity.")

# ---- Forecast
with tabs[4]:
    st.subheader("Forecast of titles added per year")
    ys = yearly_series(df)
    model = st.radio("Model", ["Linear", "Holt (damped)"], horizontal=True)
    h = st.slider("Years to forecast", 1, 8, 5)
    fut = np.arange(ys.index.max() + 1, ys.index.max() + 1 + h)
    fc = forecast(ys.values, h, model)
    plot = pd.concat([pd.DataFrame({"year": ys.index, "titles": ys.values, "series": "Actual"}),
                      pd.DataFrame({"year": fut, "titles": fc, "series": "Forecast"})])
    st.plotly_chart(px.line(plot, x="year", y="titles", color="series", markers=True,
                            color_discrete_map={"Actual": DARK, "Forecast": RED}))
    lin, holt = forecast(ys.values, h, "Linear"), forecast(ys.values, h, "Holt")
    st.dataframe(pd.DataFrame({"Linear": lin.round(0), "Holt (damped)": holt.round(0)}, index=fut))
    st.caption(f"Based on {len(ys)} yearly points ({ys.index.min()} to {ys.index.max()}; the incomplete "
               "final year is excluded). Treat these as planning ranges, not predictions.")

# ---- Type predictor
with tabs[5]:
    st.subheader("Is it a Movie or a TV Show?")
    pipe, acc, f1m = build_classifier(df)
    st.caption(f"Random Forest on unseen test data: accuracy {acc:.3f}, macro F1 {f1m:.3f}. "
               "Genre and duration are excluded because they reveal the type directly.")
    c1, c2, c3 = st.columns(3)
    ry = c1.slider("Release year", int(df.release_year.min()), int(df.release_year.max()), 2018)
    ya = c1.slider("Year added", lo, hi, min(2019, hi))
    rating = c2.selectbox("Rating", sorted(df["rating"].unique()))
    country = c2.selectbox("Main country", df["main_country"].value_counts().index.tolist())
    ng = c3.slider("Number of genres", 1, 3, 2)
    desc = st.text_area("Description", "A group of friends uncover a mystery in their small town.")
    if st.button("Predict"):
        row = pd.DataFrame([{"rating": rating, "main_country": country, "release_year": ry,
                             "year_added": ya, "n_genres": ng, "description": desc}])
        p = pipe.predict_proba(row)[0, 1]
        st.metric("Prediction", "TV Show" if p >= 0.5 else "Movie")
        st.progress(float(p), text=f"Probability of TV Show: {p:.1%}")

# ---- Business insights
with tabs[6]:
    st.subheader("Data-driven business recommendations")
    ys = yearly_series(df)
    big = ys[ys >= 100]                      # first year with enough titles to compare
    y_first = big.index.min() if len(big) else ys.index.min()
    y_last = df["year_added"].max()
    tv_first = (df[df.year_added == y_first]["type"] == "TV Show").mean() * 100
    tv_last = (df[df.year_added == y_last]["type"] == "TV Show").mean() * 100
    recent = df[df.year_added >= y_last - 3]
    top_recent = explode_col(recent, "country", True).value_counts().head(3).index.tolist()
    adult = (df["rating_group"] == "Adults").mean() * 100
    kids = (df["rating_group"] == "Kids").mean() * 100
    peak = ys.idxmax()
    lin5, holt5 = forecast(ys.values, 5, "Linear")[-1], forecast(ys.values, 5, "Holt")[-1]
    lo5, hi5 = sorted([lin5, holt5])
    st.markdown(f"""
1. **Balance movies and TV shows.** TV shows were {tv_first:.0f}% of additions in {y_first} and {tv_last:.0f}% in {y_last}. Track which type drives viewing before shifting budget.
2. **Invest in regional hubs.** Recent additions are led by {", ".join(top_recent)}. Local content in these markets supports subscriber growth.
3. **Close the audience gap.** {adult:.0f}% of titles are adult-rated and only {kids:.0f}% are for kids. Family content may be an under-served segment.
4. **Plan content capacity as a range.** Yearly additions peaked in {peak}. By {ys.index.max() + 5} the models project roughly {lo5:,.0f} to {hi5:,.0f} titles per year.
5. **Use personalization.** The content-based recommender suggests similar titles for any title in the catalogue, a low-cost way to improve discovery.
""")
    st.info("These insights come from catalogue data only. Viewing and engagement data would be needed to confirm what drives subscriber value.")
