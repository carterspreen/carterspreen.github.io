// Load Python only when a listening session starts.
const runtime = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/";
const snapshot = "https://raw.githubusercontent.com/jdmremi/kcpr/986c42bd77bb5665db63152e1777e264566c81f5/";
let python, play;

async function read(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + " " + response.status);
  return response.text();
}

async function start() {
  importScripts(runtime + "pyodide.js");
  python = await loadPyodide({ indexURL: runtime });
  postMessage({ progress: "Loading scikit-learn and pandas…" });
  const [source, history, analysis] = await Promise.all([
    read("recommender.py"), read(snapshot + "now_playing.csv"),
    read(snapshot + "track_analysis.csv"), python.loadPackage(["scikit-learn", "pandas"])
  ]);
  postMessage({ progress: "Loading songs…" });
  python.FS.writeFile("now_playing.csv", history);
  python.FS.writeFile("track_analysis.csv", analysis);
  python.runPython(source);
  play = python.globals.get("play");
}

self.onmessage = async ({ data }) => {
  try {
    if (!play) await start();
    if (data.save) {
      postMessage({ csv: python.runPython("ratings.to_csv(index=False)") });
    } else {
      postMessage(JSON.parse(play(data.model, data.selection, data.rating, data.csv)));
    }
  } catch (error) {
    postMessage({ error: error.message });
  }
};
