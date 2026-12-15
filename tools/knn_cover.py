"""Build the live Altair template and saved-session preview with vl-convert-python.

python tools/knn_cover.py /path/to/csv-directory

Use now_playing.csv and track_analysis.csv from the snapshot in kcpr/worker.js.
The saved session is notebooks/kcpr-ratings.csv in jdmremi/kcpr at
9595b6f90bd3a46dbdb4ed337cac4018e8fcf295.
"""
from contextlib import chdir
import json
from pathlib import Path
import runpy
import sys

import altair as alt
import pandas as pd
import vl_convert as vl

ROOT = Path(__file__).resolve().parents[1]
midnight, ink, pale = "#101f46", "#f7faff", "#b8c8ed"
font = "Liberation Sans, Arial, sans-serif"
session, neighbors, others, legend = [
    alt.Chart(alt.NamedData(name=name)) for name in ("session", "neighbors", "others", "legend")
]
color = alt.Color("color:N", scale=None, legend=None)


def pos(field):
    return alt.value(field) if isinstance(field, int) else alt.X(field + ":Q", scale=None, axis=None)


def label(data, field, x, y, size, *, bold=False, align="left", fill=ink, **options):
    return data.mark_text(
        font=options.pop("font", font), fontSize=size, fontWeight="bold" if bold else "normal",
        align=align, baseline="middle", **options
    ).encode(x=pos(x), y=pos(y), text=field + ":N",
             color=alt.value(fill) if isinstance(fill, str) else fill)


def dot(data, x, y, radius, **style):
    return data.mark_circle(size=(radius * 2)**2, opacity=1, **style).encode(
        x=pos(x), y=pos(y), color=color)


def line(x, y):
    return session.mark_rule(color="#415780").encode(
        x=alt.value(x), y=alt.value(y), x2=alt.value(548), y2=alt.value(y))


# Named datasets let the browser reuse this layout for every song.
center = session.encode(x=alt.value(146), y=alt.value(190))
layers = [
    center.mark_circle(filled=False, size=(34 * i)**2, stroke="#627fc5",
                       strokeOpacity=.42 if i % 2 == 0 else .18)
    for i in range(1, 8)
]
layers += [
    dot(others, "x", "y", 3.7, fillOpacity=.7),
    neighbors.mark_rule(strokeWidth=1.8).encode(
        x=pos("x"), y=pos("y"), x2=alt.value(146), y2=alt.value(190), color=color),
    center.mark_circle(size=324, color=ink, opacity=1),
    center.mark_circle(size=36, color=midnight, opacity=1),
    label(session, "title", 22, 24, 23, bold=True, limit=380),
    label(session, "artist", 22, 49, 17, fill=pale, limit=380),
    label(session, "count", 548, 25, 16, fill=pale, align="right"),
    label(session, "heading", 294, 81, 17, bold=True),
    session.mark_text(text="Distance", align="right", baseline="middle", font=font,
                      fontSize=15, color=pale).encode(x=pos(548), y=pos(81)),
    line(294, 100),
    label(session, "prompt", 294, 125, 16, fill=pale),
    label(neighbors, "title", 329, "row", 17, limit=160),
    label(neighbors, "distance", 548, "row", 16, fill=pale, align="right", font="monospace"),
]
for x, y in [("x", "y"), (306, "row")]:
    layers += [
        dot(neighbors, x, y, 11.5, stroke=midnight, strokeWidth=2),
        label(neighbors, "rank", x, y, 14, align="center", bold=True, fill=midnight),
    ]
layers += [
    line(22, 320),
    session.mark_text(text="KNN vote", align="left", baseline="middle", font=font,
                      fontWeight="bold", fontSize=16, color=pale).encode(x=pos(22), y=pos(344)),
    dot(legend, "x", 344, 5),
    label(legend, "label", "x", 344, 16, fill=color, bold=True, dx=14),
]
chart = (alt.layer(*layers).properties(width=570, height=368, background=midnight, padding=0)
         .configure(aria=False, view=alt.ViewConfig(stroke=None)))
spec = vl.vegalite_to_vega(chart.to_dict())
(ROOT / "kcpr/knn.json").write_text(json.dumps(spec, indent=2) + "\n")

# Reproduce starting the player, switching to Temperature and loading the saved CSV.
with chdir(sys.argv[1]):
    app = runpy.run_path(str(ROOT / "kcpr/recommender.py"))
    ratings = pd.read_csv("kcpr-ratings.csv", dtype={"id": str})

recommend = app["recommend_song"]
recommend(app["ratings"], "Nearest neighbors", "Greedy")
track, scores = recommend(ratings, "Nearest neighbors", "Temperature")
knn_chart = runpy.run_path(str(ROOT / "kcpr/knn.py"))["knn_chart"]
data = knn_chart(app["song_catalog"], app["song_features"], track, ratings)
assert [row["label"] for row in data["legend"]] == [f"{r} {p:.1%}" for r, p in scores.items()]
for dataset in spec["data"]:
    if dataset["name"] in data:
        dataset["values"] = data[dataset["name"]]
(ROOT / "assets/kcpr-knn.svg").write_text(vl.vega_to_svg(spec) + "\n")
