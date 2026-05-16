# Moviq - MovieLens Analytics & Recommendation System

A Streamlit app that turns the MovieLens dataset into an interactive analytics dashboard and a genre-based movie recommender. Built for anyone who wants to explore how age, gender, and taste intersect — or just find their next watch.

---

## What this actually does

Most movie datasets sit in a notebook and go nowhere. This one becomes a usable tool:

- **You see who's watching what.** KPIs (users, movies, ratings, average score) load up front. No digging.
- **Genre preference by demographics.** Two heatmaps show how men vs. women rate genres differently, and how ratings shift across age groups (Under 18 → 56+). Useful if you're studying audience segmentation or just curious.
- **You get real recommendations.** Pick any movie, click Recommend — the system returns 10 similar films based on genre overlap using TF-IDF + cosine similarity. Not collaborative filtering, so it doesn't need a user history to work.

---

## Setup

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install streamlit pandas plotly scikit-learn
```

Place `movies.csv` in the project root, then:

```bash
streamlit run app.py
```

---

## Dataset (MovieLens 1M)
[MovieLens 1M](https://www.kaggle.com/datasets/shikharg97/movielens-1m) — licensed under [Apache-2.0](https://spdx.org/licenses/Apache-2.0.html).


| Column | Type | Notes |
|---|---|---|
| `movieId` | int | Unique per film |
| `title` | str | Used in dropdowns and charts |
| `all_genres` | list (as string) | e.g. `"['Action', 'Drama']"` — parsed with `ast.literal_eval` |
| `genres` | str | Single genre label used for pivot tables |
| `userId` | int | |
| `rating` | float | |
| `age` | int | MovieLens codes: 1, 18, 25, 35, 45, 50, 56 |
| `gender` | str | |

---

## Setting Up Moviq 

Want to swap in your own dataset or adapt this for a different region/language? Here's what to change:

### 1. Swap the dataset
To recreate with same dataset first run the edamovieq.ipynb first and save the movies.csv else replace `movies.csv` with any ratings dataset that has the columns above. The app won't break as long as the column names match.

### 2. Change the age group labels

In `load_data()`, edit the `age_map` dictionary:

```python
age_map = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+"
}
```

If your dataset uses different age codes or buckets (e.g. 0–17, 18–30), update both the keys and labels here.

### 3. Translate the UI text

All user-facing strings are in `app.py` — no separate i18n file. Search for `st.` calls and replace the string arguments:

```python
# English
st.header("Dashboard Analytics")
st.selectbox("Select a Movie You like", ...)

```

Chart titles live in the `px.bar()` and `px.imshow()` calls — update the `title=` argument in each one.

### 4. Handle non-English movie titles

If your titles contain non-ASCII characters, make sure your CSV is saved as UTF-8. The `pd.read_csv()` call may need an explicit encoding:

```python
df = pd.read_csv("movies.csv", encoding="utf-8")
```

### 5. Genre columns

If your genre data comes pre-split (one column per genre, or a comma-separated string instead of a list), update the `all_genres` parsing in `load_data()`:

```python
# Current: expects a Python list stored as a string
df["all_genres"] = df["all_genres"].apply(ast.literal_eval)

# If it's comma-separated: "Action,Drama"
df["all_genres"] = df["all_genres"].apply(lambda x: x.split(","))
```

---

## Dependencies

```
streamlit
pandas
plotly
scikit-learn
```

## Planned improvement

Adding a hybrid recommendation system that combines the existing genre similarity with collaborative filtering using user demographics — gender, age, and occupation — already available in the dataset for more personalized results.

---


