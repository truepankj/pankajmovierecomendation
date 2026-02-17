import streamlit as st
import pickle
import os
import urllib.request
import pandas as pd

SIMILARITY_URL = "https://github.com/truepankj/pankajmovie-recommender/releases/download/v1.0/similarity.pkl"

if not os.path.exists("similarity.pkl"):
    urllib.request.urlretrieve(SIMILARITY_URL, "similarity.pkl")

movies = pickle.load(open("movies.pkl", "rb"))
similarity = pickle.load(open("similarity.pkl", "rb"))

movies["title"] = movies["title"].str.lower().str.strip()

# ======================
# Recommendation function
# ======================
def recommend(movie_name):
    movie_name = movie_name.lower().strip()

    if movie_name not in movies["title"].values:
        return []

    movie_index = movies[movies["title"] == movie_name].index[0]
    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    return [movies.loc[i[0]].title.title() for i in movie_list]

# ======================
# Streamlit UI
# ======================
st.set_page_config(page_title="Movie Recommender", layout="centered")

st.title("🎬 Movie Recommendation System")
st.write("Content-based movie recommender using NLP & cosine similarity")

movie_name = st.text_input("Enter a movie name")

if st.button("Recommend"):
    results = recommend(movie_name)

    if results:
        for movie in results:
            st.write("👉", movie)
    else:
        st.warning("Movie not found in dataset")

