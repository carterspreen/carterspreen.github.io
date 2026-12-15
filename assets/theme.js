(() => {
  const key = "portfolio-theme";
  const system = matchMedia("(prefers-color-scheme: dark)");
  const root = document.documentElement;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "theme-toggle";
  button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">
    <path class="moon" d="M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z"/>
    <g class="sun">
      <circle cx="12" cy="12" r="4"/>
      <path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>
    </g>
  </svg>`;

  function apply(theme) {
    root.dataset.theme = theme;
    button.title = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
    button.setAttribute("aria-label", button.title);
  }

  function sync() {
    let saved;
    try { saved = localStorage.getItem(key); } catch {}
    apply(saved || (system.matches ? "dark" : "light"));
  }

  button.addEventListener("click", () => {
    const theme = root.dataset.theme === "dark" ? "light" : "dark";
    apply(theme);
    try { localStorage.setItem(key, theme); } catch {}
  });

  // Apply the palette before first paint, including on notebook pages.
  sync();
  document.addEventListener("DOMContentLoaded", () => document.querySelector(".site-header nav").append(button));
  system.addEventListener("change", sync);
  window.addEventListener("storage", sync);
  window.addEventListener("pageshow", event => { if (event.persisted) sync(); });
})();
