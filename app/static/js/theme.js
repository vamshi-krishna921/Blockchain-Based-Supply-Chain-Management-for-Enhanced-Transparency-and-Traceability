/* ==========================================================================
   ChainPulse SCM — 9-Theme Switcher & Chart.js Adaptation
   ========================================================================== */

(function () {
  const STORAGE_KEY = "chainpulse_ui_theme";
  const DEFAULT_THEME = "academic-blue";

  const THEMES = [
    { id: "academic-blue", name: "Academic Blue", color: "#2563EB" },
    { id: "emerald-green", name: "Emerald Green", color: "#059669" },
    { id: "royal-purple", name: "Royal Purple", color: "#7C3AED" },
    { id: "midnight-dark", name: "Midnight Dark", color: "#6366F1" },
    { id: "ocean-teal", name: "Ocean Teal", color: "#0D9488" },
    { id: "sunset-orange", name: "Sunset Orange", color: "#EA580C" },
    { id: "rose-pink", name: "Rose Pink", color: "#DB2777" },
    { id: "slate-professional", name: "Slate Professional", color: "#475569" },
    { id: "cyber-neon", name: "Cyber Neon", color: "#A855F7" },
  ];

  function applyTheme(themeId) {
    const valid = THEMES.some((t) => t.id === themeId) ? themeId : DEFAULT_THEME;
    document.documentElement.setAttribute("data-theme", valid);
    localStorage.setItem(STORAGE_KEY, valid);

    // Update active indicator in any theme switcher dropdown
    document.querySelectorAll("[data-theme-option]").forEach((el) => {
      const isMatch = el.getAttribute("data-theme-option") === valid;
      el.classList.toggle("active", isMatch);
      const check = el.querySelector(".theme-check");
      if (check) check.style.visibility = isMatch ? "visible" : "hidden";
    });

    const label = document.getElementById("activeThemeLabel");
    const found = THEMES.find((t) => t.id === valid);
    if (label && found) label.textContent = found.name;

    // Adapt Chart.js instances if present
    if (window.Chart && window.Chart.instances) {
      const styles = getComputedStyle(document.documentElement);
      const primary = styles.getPropertyValue("--primary").trim();
      const secondary = styles.getPropertyValue("--secondary").trim();
      const text = styles.getPropertyValue("--text").trim();
      const border = styles.getPropertyValue("--border").trim();

      Object.values(window.Chart.instances).forEach((chart) => {
        if (chart.options.scales) {
          Object.values(chart.options.scales).forEach((scale) => {
            if (scale.ticks) scale.ticks.color = text;
            if (scale.grid) scale.grid.color = border;
          });
        }
        if (chart.options.plugins?.legend?.labels) {
          chart.options.plugins.legend.labels.color = text;
        }
        if (chart.data?.datasets) {
          chart.data.datasets.forEach((ds, i) => {
            if (!ds.keepCustomColor) {
              if (ds.type === "line" || chart.config.type === "line") {
                ds.borderColor = i === 0 ? primary : secondary;
              } else if (Array.isArray(ds.backgroundColor)) {
                ds.backgroundColor[0] = primary;
                if (ds.backgroundColor.length > 1) ds.backgroundColor[1] = secondary;
              } else {
                ds.backgroundColor = i === 0 ? primary : secondary;
              }
            }
          });
        }
        chart.update();
      });
    }
  }

  // Apply immediately on script load to prevent flash
  applyTheme(localStorage.getItem(STORAGE_KEY) || DEFAULT_THEME);

  document.addEventListener("DOMContentLoaded", function () {
    applyTheme(localStorage.getItem(STORAGE_KEY) || DEFAULT_THEME);

    document.querySelectorAll("[data-theme-option]").forEach((btn) => {
      btn.addEventListener("click", function (e) {
        e.preventDefault();
        applyTheme(this.getAttribute("data-theme-option"));
      });
    });

    const resetBtn = document.getElementById("resetThemeBtn");
    if (resetBtn) {
      resetBtn.addEventListener("click", function (e) {
        e.preventDefault();
        applyTheme(DEFAULT_THEME);
      });
    }

    // Sticky navbar scroll effect
    const nav = document.querySelector(".site-navbar");
    if (nav) {
      window.addEventListener("scroll", function () {
        nav.classList.toggle("scrolled", window.scrollY > 12);
      });
    }

    // Mobile sidebar toggle
    const sidebarToggle = document.getElementById("sidebarToggle");
    const sidebar = document.getElementById("dashboardSidebar");
    if (sidebarToggle && sidebar) {
      sidebarToggle.addEventListener("click", function () {
        sidebar.classList.toggle("show");
      });
    }
  });
})();
