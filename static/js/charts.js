/* Analytics dashboard charts (Chart.js). Pulls data from /analytics/data. */
(function () {
  "use strict";

  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const palette = ["#6d8cff", "#a16bff", "#22d3ee", "#34d399", "#fbbf24", "#fb7185"];

  Chart.defaults.color = css("--text-muted") || "#9aa6c4";
  Chart.defaults.font.family = "Inter, sans-serif";
  Chart.defaults.borderColor = "rgba(255,255,255,0.08)";

  function gradient(ctx, color) {
    const g = ctx.createLinearGradient(0, 0, 0, 240);
    g.addColorStop(0, color + "cc");
    g.addColorStop(1, color + "10");
    return g;
  }

  async function init() {
    let data;
    try {
      const res = await fetch("/analytics/data");
      data = await res.json();
    } catch (e) {
      console.error("Failed to load analytics data", e);
      return;
    }

    // Most viewed (horizontal bar)
    const mv = data.most_viewed || [];
    const mvCtx = document.getElementById("mostViewedChart");
    if (mvCtx && mv.length) {
      new Chart(mvCtx, {
        type: "bar",
        data: {
          labels: mv.map((d) => d.name),
          datasets: [{ label: "Views", data: mv.map((d) => d.value), backgroundColor: palette[0], borderRadius: 8 }],
        },
        options: {
          indexAxis: "y",
          plugins: { legend: { display: false } },
          scales: { x: { grid: { display: true } }, y: { ticks: { autoSkip: false } } },
        },
      });
    }

    // Top rated (bar)
    const tr = data.top_rated || [];
    const trCtx = document.getElementById("topRatedChart");
    if (trCtx && tr.length) {
      new Chart(trCtx, {
        type: "bar",
        data: {
          labels: tr.map((d) => d.name),
          datasets: [{ label: "Rating", data: tr.map((d) => d.value), backgroundColor: palette[1], borderRadius: 8 }],
        },
        options: {
          indexAxis: "y",
          plugins: { legend: { display: false } },
          scales: { x: { min: 0, max: 5 } },
        },
      });
    }

    // Event distribution (doughnut)
    const ev = data.event_distribution || {};
    const evCtx = document.getElementById("eventChart");
    if (evCtx && Object.keys(ev).length) {
      new Chart(evCtx, {
        type: "doughnut",
        data: {
          labels: Object.keys(ev),
          datasets: [{ data: Object.values(ev), backgroundColor: palette, borderWidth: 0 }],
        },
        options: { cutout: "62%", plugins: { legend: { position: "bottom" } } },
      });
    }

    // Category popularity (line/area)
    const cp = data.category_popularity || [];
    const cpCtx = document.getElementById("categoryChart");
    if (cpCtx && cp.length) {
      new Chart(cpCtx, {
        type: "line",
        data: {
          labels: cp.map((d) => d.name),
          datasets: [
            {
              label: "Reviews",
              data: cp.map((d) => d.value),
              borderColor: palette[2],
              backgroundColor: gradient(cpCtx.getContext("2d"), palette[2]),
              fill: true,
              tension: 0.4,
              pointRadius: 4,
              pointBackgroundColor: palette[2],
            },
          ],
        },
        options: { plugins: { legend: { display: false } } },
      });
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
