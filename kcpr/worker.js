// Load Python only when a listening session starts.
const runtime = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/";
const snapshot = "https://raw.githubusercontent.com/jdmremi/kcpr/986c42bd77bb5665db63152e1777e264566c81f5/";
let python, play, chart;

async function read(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + " " + response.status);
  return response.text();
}

async function start() {
  importScripts(runtime + "pyodide.js");
  python = await loadPyodide({ indexURL: runtime });
  postMessage({ progress: "Loading scikit-learn and pandas…" });
  const [source, history, analysis, chartFiles] = await Promise.all([
    read("recommender.py"), read(snapshot + "now_playing.csv"),
    read(snapshot + "track_analysis.csv"),
    Promise.all([read("knn.py"), read("knn.json?v=3")]).catch(() => null),
    python.loadPackage(["scikit-learn", "pandas"])
  ]);
  postMessage({ progress: "Loading songs…" });
  python.FS.writeFile("now_playing.csv", history);
  python.FS.writeFile("track_analysis.csv", analysis);
  python.runPython(source);
  play = python.globals.get("play");
  if (chartFiles) {
    try {
      importScripts("https://cdn.jsdelivr.net/npm/vega@6.2.0/build/vega.min.js");
      // Vega's fallback estimates titles by character count in a worker.
      const context = self.OffscreenCanvas && new OffscreenCanvas(1, 1).getContext("2d");
      if (context) {
        vega.textMetrics.width = (item, text) => {
          context.font = `${item.fontWeight || "normal"} ${item.fontSize}px ${item.font}`;
          return context.measureText(text ?? item.text).width;
        };
      }
      python.runPython(chartFiles[0]);
      chart = new vega.View(vega.parse(JSON.parse(chartFiles[1])), { renderer: "none" });
    } catch (error) {
      console.error(error);
    }
  }
}

// Reuse the compiled Altair layout, changing only the data for this pick.
async function draw(result) {
  const rows = JSON.parse(python.runPython(
    "json.dumps(knn_chart(song_catalog, song_features, current_song, ratings))"
  ));
  for (const [name, values] of Object.entries(rows)) chart.data(name, values);
  result.svg = await chart.toSVG();
  const nearest = rows.neighbors.map(n => n.title + " (" + n.distance + ")");
  const vote = rows.legend.map(v => v.label).join(", ");
  result.alt = nearest.length
    ? `Nearest songs to ${result.song} by distance. ${nearest.join(", ")}. KNN vote ${vote}.`
    : `${result.song}. No rated songs yet.`;
}

self.onmessage = async ({ data }) => {
  try {
    if (!play) await start();
    if (data.save) {
      postMessage({ csv: python.runPython("ratings.to_csv(index=False)") });
    } else {
      const result = JSON.parse(play(data.model, data.selection, data.rating, data.csv));
      if (result.song && chart) {
        try {
          await draw(result);
        } catch (error) {
          // A rendering failure must not lose the listener's ratings.
          console.error(error);
        }
      }
      postMessage(result);
    }
  } catch (error) {
    postMessage({ error: error.message });
  }
};
