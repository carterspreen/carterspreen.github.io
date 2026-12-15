"""Chart data for the current track, independent of the player's selection model."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

COLORS = {"Like": "#52f0cb", "Neutral": "#b2bdff", "Dislike": "#ff917a"}


def knn_chart(catalog, features, track, ratings):
    song = catalog.loc[track]
    matched = ratings[ratings["id"].isin(catalog.index)]
    count = len(matched)
    k = min(5, count)
    session = {
        "title": song.title,
        "artist": song.artist,
        "count": f"{count} rated song" + ("" if count == 1 else "s"),
        "heading": "Nearest songs" if not k else ("Nearest song" if k == 1 else f"{k} nearest songs"),
        "prompt": "" if k else "Rate a song to start.",
    }

    neighbors, others, votes = [], [], {}
    if k:
        # Score the existing pick. Calling recommend_song again would advance its RNG.
        train = catalog.loc[matched.id, features]
        query = catalog.loc[[track], features]
        model = KNeighborsClassifier(k, weights="distance").fit(train, matched.rating)
        votes = dict(zip(model.classes_, model.predict_proba(query)[0]))
        distances, indices = model.kneighbors(query)
        distances, indices = distances[0], indices[0]
        all_distances = np.linalg.norm(train.to_numpy() - query.to_numpy(), axis=1)

        # Preserve distance order, compressing only the outer ring for outliers.
        # The table always displays the unscaled feature distances.
        extent = max(4, all_distances.max())
        edge = max(4, np.percentile(all_distances, 90, method="lower"))
        if extent > edge * 1.5:
            radii = np.interp(all_distances, [0, edge, extent], [0, 96, 118])
        else:
            radii = all_distances * (118 / extent)
        for j, (i, distance) in enumerate(zip(indices, distances)):
            angle = j * 2 * np.pi / k - np.pi / 2
            radius = max(24, radii[i])
            neighbors.append({
                "rank": j + 1, "title": catalog.at[train.index[i], "title"],
                "color": COLORS[matched.rating.iloc[i]], "distance": f"{distance:.2f}",
                "x": 146 + radius * np.cos(angle), "y": 190 + radius * np.sin(angle),
                "row": 125 + j * 41,
            })

        # Space the remaining songs around the rings in distance order.
        rest = np.argsort(all_distances, kind="stable")
        rest = rest[~np.isin(rest, indices)]
        angles = np.arange(len(rest)) * np.pi * (3 - np.sqrt(5))
        x = 146 + radii[rest] * np.cos(angles)
        y = 190 + radii[rest] * np.sin(angles)
        # Keep the numbered symbols visible. Only the angle changes.
        for point in neighbors:
            close = np.hypot(x - point["x"], y - point["y"]) < 17
            angles[close] += .75
            x[close] = 146 + radii[rest[close]] * np.cos(angles[close])
            y[close] = 190 + radii[rest[close]] * np.sin(angles[close])
        others = [{"x": a, "y": b, "color": COLORS[v]}
                  for a, b, v in zip(x, y, matched.rating.iloc[rest])]

    legend = []
    for x, (label, color) in zip([150, 273, 423], COLORS.items()):
        score = f" {votes.get(label, 0):.1%}" if k else ""
        legend.append({"x": x, "color": color, "label": label + score})
    return {"session": [session], "neighbors": neighbors, "others": others, "legend": legend}
