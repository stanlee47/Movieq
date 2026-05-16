import streamlit as st
import pandas as pd
import plotly.express as px
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="MovieLens Dashboard",
    layout="wide"
)

st.title("🎬 MovieLens Analytics & Recommendation System")

#Load data with caching to optimize performance 
@st.cache_data
def load_data():

    df = pd.read_csv("movies.csv")

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "age_group" not in df.columns:
        age_map = {
        1: "Under 18",
        18: "18-24",
        25: "25-34",
        35: "35-44",
        45: "45-49",
        50: "50-55",
        56: "56+"
    }

    df["age_group"] = df["age"].map(age_map)

    df["all_genres"] = df["all_genres"].apply(ast.literal_eval)

    movies_df = df[
        ["movieId", "title", "all_genres"]
    ].drop_duplicates(subset=["movieId"])

    movies_df["all_genres"] = movies_df["all_genres"].apply(
        lambda x: " ".join(x)
    )

    return df, movies_df #Separate dataframes for analytics and recommendation system


df, movies_df = load_data()
@st.cache_resource
def build_recommender(movies_df):

    tfidf = TfidfVectorizer(stop_words="english")

    tfidf_matrix = tfidf.fit_transform(
        movies_df["all_genres"]
    )

    cosine_sim = cosine_similarity(tfidf_matrix)

    indices = pd.Series(
        movies_df.index,
        index=movies_df["title"]
    ).drop_duplicates()

    return cosine_sim, indices


cosine_sim, indices = build_recommender(movies_df)



page = st.sidebar.selectbox(
    "Select Page",
    [
        "Dashboard Analytics",
        "Recommendation System"
    ]
)


if page == "Dashboard Analytics":

    st.header("📊 Dashboard Analytics")

#KPIs

    total_users = df["userId"].nunique()
    total_movies = df["movieId"].nunique()
    total_ratings = len(df)
    avg_rating = round(df["rating"].mean(), 2)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Users", f"{total_users:,}")
    col2.metric("Total Movies", f"{total_movies:,}")
    col3.metric("Total Ratings", f"{total_ratings:,}")
    col4.metric("Average Rating", avg_rating)

    st.divider()

#Top Movies and Genres
    top_movies = (
        df.groupby("title")
        .size()
        .sort_values(ascending=False)
        .head(10)
        .reset_index(name="count")
    )

    fig_movies = px.bar(
        top_movies,
        x="count",
        y="title",
        orientation="h",
        title="Top 10 Most Rated Movies"
    )

 
    genre_counts = (
        df["genres"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    genre_counts.columns = ["genre", "count"]

    fig_genres = px.bar(
        genre_counts,
        x="genre",
        y="count",
        title="Top Genres"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(fig_movies, use_container_width=True)

    with col2:
        st.plotly_chart(fig_genres, use_container_width=True)

    st.divider()

  #Gender vs Genre Ratings
  
    st.subheader("Gender vs Genre Ratings")
    
   
    gender_genre = pd.pivot_table(
        df,
        values="rating",
        index="genres",
        columns="gender",
        aggfunc="mean"
    )

    fig_gender = px.imshow(
        gender_genre,
        text_auto=True,
        aspect="auto",
        title="Average Ratings by Gender and Genre"
    )

    st.plotly_chart(fig_gender, use_container_width=True)

    st.divider()

 #Age Group vs Genre Ratings
    st.subheader("Age Group vs Genre Ratings")

    age_genre = pd.pivot_table(
        df,
        values="rating",
        index="genres",
        columns="age_group",
        aggfunc="mean"
    )

    fig_age = px.imshow(
        age_genre,
        text_auto=True,
        aspect="auto",
        title="Average Ratings by Age Group and Genre"
    )

    st.plotly_chart(fig_age, use_container_width=True)

#Recommendation System

elif page == "Recommendation System":

    st.header("🎥 Content-Based Recommendation System")


    #Recommendation function based on cosine similarity of genres
    def recommend_movies(title):

        idx = indices[title]

        sim_scores = list(enumerate(cosine_sim[idx]))

        sim_scores = sorted(
            sim_scores,
            key=lambda x: x[1],
            reverse=True
        )

        sim_scores = sim_scores[1:11]

        movie_indices = [i[0] for i in sim_scores]

        return movies_df["title"].iloc[movie_indices]

   #Streamlit UI for selecting a movie and displaying recommendations 
    movie_name = st.selectbox(
        "Select a Movie You like",
        movies_df["title"].values
    )

   
    if st.button("Recommend Movies"):

        recommendations = recommend_movies(movie_name)

        st.subheader("🎬 Recommended Movies")

        for movie in recommendations:
            st.write(movie)