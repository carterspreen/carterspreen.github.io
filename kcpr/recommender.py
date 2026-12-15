# KCPR song recommender · Carter Spreen · DATA 3301
# https://github.com/jdmremi/kcpr/blob/9595b6f90bd3a46dbdb4ed337cac4018e8fcf295/notebooks/final-integration.ipynb
from io import BytesIO
from urllib.parse import quote
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

track_history = pd.read_csv("now_playing.csv")
track_analysis = pd.read_csv("track_analysis.csv")

# Carter: Keep the SoundNet track ID for each broadcast.
soundnet_ids = track_analysis[["request_id", "id"]].copy()


# Join each non-ad broadcast to its audio features.
audio = ["tempo", "loudness", "duration", "energy", "danceability", "happiness", "acousticness",
         "instrumentalness", "liveness", "speechiness", "popularity"]
request_keys = ["request_id", "request_time"]
song_catalog = track_history.loc[~track_history["is_ad"], request_keys + ["artist", "title"]]
song_catalog = song_catalog.merge(track_analysis[request_keys + audio + ["camelot"]], on=request_keys)

# Attach the SoundNet ID and keep one complete broadcast per track.
song_catalog = song_catalog.merge(soundnet_ids, on="request_id").drop(columns=request_keys).dropna()
song_catalog = song_catalog.drop_duplicates("id").set_index("id")

# If running directly from the CSVs, read loudness in dB and duration in milliseconds.
song_catalog["loudness"] = pd.to_numeric(song_catalog["loudness"].astype(str).str.removesuffix(" dB"))
if not pd.api.types.is_numeric_dtype(song_catalog["duration"]):
    song_catalog["duration"] = pd.to_timedelta("00:" + song_catalog["duration"]).dt.total_seconds() * 1000

# Standardize the numeric features and give each Camelot code its own column.
song_prep = make_pipeline(
    make_column_transformer(
        ("passthrough", ["artist", "title"]),
        (StandardScaler(), audio),
        (OneHotEncoder(sparse_output=False), ["camelot"]),
        verbose_feature_names_out=False,
    )
).set_output(transform="pandas")
song_catalog = song_prep.fit_transform(song_catalog)
song_features = song_catalog.columns.drop(["artist", "title"])

# Start an empty ratings table on the first run. Each button click adds one row.
if "ratings" not in globals():
    ratings = pd.DataFrame(columns=["id", "rating"])


# Select one unrated song using the listener's ratings so far.
song_rng = np.random.default_rng(42)

def recommend_song(ratings, model, selection):
    # Match the training rows by song ID and set aside the unrated songs.
    train = ratings[ratings["id"].isin(song_catalog.index)]
    unrated = song_catalog.loc[~song_catalog.index.isin(train["id"])]
    if unrated.empty:
        return None, None
    if train["rating"].nunique() < 2:
        return unrated.sample(random_state=song_rng).index[0], None

    # Fit the chosen classifier with song features as X and the listener's ratings as y.
    X_train = song_catalog.loc[train["id"], song_features]
    y_train = train["rating"]
    models = {"Nearest neighbors": KNeighborsClassifier(min(5, len(train)), weights="distance"),
              "Logistic regression": LogisticRegression(max_iter=1000),
              "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=42)}
    classifier = models[model].fit(X_train, y_train)

    # Label each probability by its rating. An unseen rating has probability zero.
    scores = pd.DataFrame(classifier.predict_proba(unrated[song_features]),
                          index=unrated.index, columns=classifier.classes_)
    scores = scores.reindex(columns=["Like", "Neutral", "Dislike"], fill_value=0)

    # Sample by like probability or take the best song, shuffling exact ties.
    if selection == "Temperature":
        pick = scores.sample(weights=np.exp(scores["Like"] / 0.25), random_state=song_rng).iloc[0]
    else:
        shuffled = scores.sample(frac=1, random_state=song_rng)
        pick = shuffled.sort_values(["Like", "Neutral"], ascending=False).iloc[0]
    return pick.name, pick


# Browser controls in place of ipywidgets.
current_song = None


def play(model, selection, rating=None, csv=None):
    global current_song, ratings
    if csv is not None:
        try:
            loaded = pd.read_csv(BytesIO(csv.encode()), dtype={"id": str})[["id", "rating"]]
            if (not loaded["rating"].isin(["Like", "Neutral", "Dislike"]).all()
                    or not loaded["id"].is_unique or loaded["id"].isna().any()):
                raise ValueError
        except (KeyError, ValueError):
            return json.dumps({"invalid": True})
        ratings = loaded
    elif rating and current_song is not None:
        ratings.loc[len(ratings)] = [current_song, rating]

    current_song, prediction = recommend_song(ratings, model, selection)
    if current_song is None:
        return json.dumps({"status": "You rated every song."})
    song = song_catalog.loc[current_song]
    url = "https://open.spotify.com/search/" + quote(song.artist + " " + song.title, safe="")
    result = "Random pick" if prediction is None else f"Predicted {prediction.idxmax()} (P(like) = {prediction['Like']:.0%})"
    return json.dumps({"song": f"{song.artist} — {song.title}", "url": url,
                       "status": f"{len(ratings)} rated · {result}"})
