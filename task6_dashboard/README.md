# Task 6: Data Science Business Insights Dashboard

An interactive Streamlit dashboard that combines data analysis, machine learning and business insights on the Netflix Movies and TV Shows dataset. Built for the Auspify Data Science Internship.

**Live dashboard:** https://kapila-mauspifydatascienceinternship-3dgrhseez5vyopnx56m7jt.streamlit.app/

## What the dashboard includes

| Tab | What it shows |
|---|---|
| Overview | Key numbers, Movie vs TV Show split, rating distribution |
| Trends | Titles added per year, release years, month by year heatmap |
| Genres & Countries | Top countries, top genres, world map |
| Recommender | Pick a title and get similar titles |
| Forecast | Linear and Holt forecasts of titles added per year |
| Type Predictor | Predicts whether a title is a Movie or a TV Show |
| Business Insights | Five data-backed recommendations |

Sidebar filters (Type, Audience group, Year added) update the charts.

## Models used
- **Recommender:** TF-IDF on genres, cast, director and description, with cosine similarity
- **Forecast:** Linear regression and damped Holt exponential smoothing (the incomplete year 2021 is excluded)
- **Classifier:** Random Forest (genre and duration are left out to avoid data leakage)

## Files
| File | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard code |
| `netflix_clean.csv` | Cleaned dataset from Task 1 (8,797 titles) |
| `requirements.txt` | Python libraries needed |

## How to run locally
1. Install the libraries: `pip install -r requirements.txt`
2. Start the app: `streamlit run app.py`
3. Open `http://localhost:8501` in your browser

## Key findings
- The catalogue is about 70% movies and 30% TV shows
- Additions peaked in 2019
- Recent additions are led by the United States, India and the United Kingdom
- About 46% of titles are adult-rated and about 10% are for kids
- The 2025 forecast ranges from about 1,511 to 3,490 titles per year, depending on the model

## Limitations
- The data covers the catalogue only, with no viewing or engagement data
- Only 9 yearly data points exist, so forecasts are rough

## Tools
Python, Pandas, Scikit-learn, Statsmodels, Plotly, Streamlit, GitHub, Streamlit Community Cloud

**Author:** Kapila M | Auspify Data Science Internship
