"""Export the KCPR cover with Altair and vl-convert-python.

python tools/knn_cover.py /path/to/csv-directory

Use now_playing.csv and track_analysis.csv from the snapshot in kcpr/worker.js.
The saved session is notebooks/kcpr-ratings.csv in jdmremi/kcpr at
9595b6f90bd3a46dbdb4ed337cac4018e8fcf295.
"""
from pathlib import Path
from contextlib import chdir
import runpy
import sys

import altair as alt
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
with chdir(sys.argv[1]):
    app = runpy.run_path(str(ROOT / "kcpr/recommender.py"))
    ratings = pd.read_csv("kcpr-ratings.csv", dtype={"id": str})

# Reproduce starting the player, switching to Temperature and loading the saved CSV.
recommend = app["recommend_song"]
recommend(app["ratings"], "Nearest neighbors", "Greedy")
track, scores = recommend(ratings, "Nearest neighbors", "Temperature")
catalog = app["song_catalog"]
features = catalog[app["song_features"]]
classifier = KNeighborsClassifier(5, weights="distance").fit(features.loc[ratings.id], ratings.rating)
distances, order = classifier.kneighbors(features.loc[[track]], n_neighbors=len(ratings))
distances, order = distances[0], order[0]
neighbors = ratings.iloc[order].reset_index(drop=True)
votes = neighbors.rating[:5]
weights = 1 / distances[:5]
for rating, score in scores.items():
    assert np.isclose(score, weights[votes == rating].sum() / weights.sum())

# Radius is the actual distance in all 35 model features. Angle only separates points.
width, height = 570, 368
cx, cy, unit = 146, 184, 16.6
colors = {"Like": "#52f0cb", "Neutral": "#b2bdff", "Dislike": "#ff917a"}
midnight, ink, pale = "#101f46", "#f7faff", "#b8c8ed"
layers = []


def points(rows):
    return alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X("x:Q", scale=None, axis=None), y=alt.Y("y:Q", scale=None, axis=None))


def label(x, y, text, size, color=ink, align="left", bold=False, font="Liberation Sans, Arial, sans-serif"):
    layers.append(points([dict(x=x, y=y, text=text)]).mark_text(
        font=font, fontSize=size, fontWeight="bold" if bold else "normal",
        align=align, baseline="middle", color=color).encode(text="text:N"))


def dots(rows, radius, **style):
    layers.append(points(rows).mark_circle(size=(2 * radius)**2, opacity=1, **style)
                  .encode(color=alt.Color("color:N", scale=None, legend=None)))


def line(x1, y1, x2, y2, color, lw=1):
    layers.append(alt.Chart(alt.Data(values=[{}])).mark_rule(color=color, strokeWidth=lw)
                  .encode(x=alt.value(x1), y=alt.value(y1), x2=alt.value(x2), y2=alt.value(y2)))


for i in range(1, 8):
    layers.append(points([dict(x=cx, y=cy)]).mark_circle(
        filled=False, size=(2 * unit * i)**2, stroke="#627fc5",
        strokeOpacity=.42 if i % 2 == 0 else .18, strokeWidth=1))
rows = []
for j, distance in enumerate(distances):
    # Place the five neighbors clockwise. Nudge the others along their ring to avoid collisions.
    theta = (j * 2 * np.pi / 5 if j < 5 else j * np.pi * (3 - np.sqrt(5))) - np.pi / 2
    for offset in range(360):
        a = theta + np.deg2rad(offset)
        x, y = cx + unit * distance * np.cos(a), cy + unit * distance * np.sin(a)
        if all(np.hypot(x-r["x"], y-r["y"]) >= (18 if r["rank"] <= 5 else 9.5) for r in rows):
            break
    else:
        raise ValueError("Insufficient space on the chart")
    rows.append(dict(x=x, y=y, color=colors[neighbors.rating[j]], rank=j+1))
dots(rows[5:], 3.9, fillOpacity=.74)
for r in rows[:5]:
    line(cx, cy, r["x"], r["y"], r["color"], 1.8)
dots([dict(x=cx, y=cy, color=ink)], 9)
dots([dict(x=cx, y=cy, color=midnight)], 3)

song = catalog.loc[track]
label(22, 28, song.title, 25, bold=True)
label(151, 29, song.artist, 19, pale)
label(548, 29, f"{len(ratings)} rated songs", 16, pale, "right")
label(294, 81, "5 nearest songs", 17, bold=True)
label(548, 81, "Distance", 15, pale, "right")
line(294, 100, 548, 100, "#415780")
badges = rows[:5].copy()
for j, row in enumerate(rows[:5]):
    y = 125 + 41*j
    badges.append(dict(row, x=306, y=y))
    label(329, y, catalog.loc[neighbors.id[j], "title"], 17)
    label(548, y, f"{distances[j]:.2f}", 16, pale, "right", font="monospace")
dots(badges, 11.5, stroke=midnight, strokeWidth=2)
layers.append(points(badges).mark_text(font="Liberation Sans, Arial, sans-serif", fontSize=14, baseline="middle",
              fontWeight="bold", color=midnight).encode(text="rank:O"))
line(22, 320, 548, 320, "#415780")
label(22, 344, "Prediction", 16, pale, bold=True)
for x, (rating, color) in zip([150, 273, 423], colors.items()):
    dots([dict(x=x, y=344, color=color)], 5)
    label(x+14, 344, f"{rating} {scores[rating]:.1%}", 16, color, bold=True)

chart = (alt.layer(*layers).properties(width=width, height=height, background=midnight, padding=0)
         .configure_view(stroke=None))
chart.save(ROOT / "assets/kcpr-knn.svg")
