(() => {
  const get = id => document.getElementById(id);
  const start = get("start");
  const player = get("player");
  const song = get("song");
  const status = get("status");
  const file = get("file");
  const error = get("file-error");
  const chart = get("knn");
  const image = chart.querySelector("img");
  const preview = { url: image.src, alt: image.alt };
  let worker;

  function updateChart(data) {
    if (image.src.startsWith("blob:")) URL.revokeObjectURL(image.src);
    chart.hidden = Boolean(data.song && !data.svg);
    get("chart-error").hidden = !chart.hidden;
    image.alt = data.alt || preview.alt;
    chart.href = image.src = data.svg
      ? URL.createObjectURL(new Blob([data.svg], { type: "image/svg+xml" }))
      : preview.url;
  }

  function request(action) {
    player.disabled = true;
    error.textContent = "";
    worker.postMessage({ model: get("model").value, selection: get("selection").value, ...action });
  }

  function failed() {
    worker?.terminate();
    updateChart({});
    player.hidden = song.hidden = true;
    get("launch").hidden = start.disabled = false;
    status.textContent = "Could not run the recommender. Try again.";
  }

  function receive({ data }) {
    if (data.error) {
      console.error(data.error);
      return failed();
    }
    if (data.progress) {
      status.textContent = data.progress;
      return;
    }
    player.disabled = false;
    if (data.csv) {
      const link = document.createElement("a");
      link.download = "kcpr-ratings.csv";
      link.href = URL.createObjectURL(new Blob([data.csv], { type: "text/csv" }));
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      return;
    }
    if (data.invalid) {
      error.textContent = "Expected CSV columns id and rating, with one Like, Neutral, or Dislike per song.";
      return;
    }
    get("launch").hidden = true;
    player.hidden = false;
    updateChart(data);
    song.hidden = get("ratings").hidden = !data.song;
    if (data.song) {
      song.querySelector("span").textContent = data.song + " · Spotify";
      song.href = data.url;
    }
    status.textContent = data.status;
  }

  start.hidden = false;
  start.onclick = () => {
    start.disabled = true;
    status.textContent = "Loading Python…";
    try {
      worker = new Worker("kcpr/worker.js?v=2");
      worker.onerror = failed;
      worker.onmessage = receive;
      request({});
    } catch {
      failed();
    }
  };
  for (const button of get("ratings").children) {
    button.onclick = () => request({ rating: button.textContent });
  }
  get("save").onclick = () => request({ save: true });
  get("load").onclick = () => file.click();
  file.onchange = async () => {
    if (!file.files.length) return;
    try {
      request({ csv: await file.files[0].text() });
    } catch {
      error.textContent = "Could not read CSV.";
    }
    file.value = "";
  };
})();
