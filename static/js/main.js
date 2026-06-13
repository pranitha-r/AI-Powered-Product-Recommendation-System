/* ============================================================
   NovaCart — core front-end interactions
   theme · reveal-on-scroll · counters · lazy images · carousels
   voice search · typeahead · wishlist toggle · tilt
   ============================================================ */
(function () {
  "use strict";

  /* ---------- Theme toggle (persisted) ---------- */
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("theme");
  if (savedTheme) root.setAttribute("data-theme", savedTheme);
  const themeToggle = document.getElementById("themeToggle");
  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("theme", next);
    });
  }

  /* ---------- Reveal on scroll ---------- */
  const revealEls = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add("in");
            io.unobserve(e.target);
          }
        });
      },
      { threshold: 0.12 }
    );
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("in"));
  }

  /* ---------- Animated counters ---------- */
  function animateCounter(el) {
    const target = parseInt(el.dataset.target || "0", 10);
    const dur = 1400;
    const start = performance.now();
    function tick(now) {
      const p = Math.min((now - start) / dur, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = Math.floor(eased * target).toLocaleString();
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }
  const counters = document.querySelectorAll(".counter");
  if ("IntersectionObserver" in window) {
    const cio = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            animateCounter(e.target);
            cio.unobserve(e.target);
          }
        });
      },
      { threshold: 0.5 }
    );
    counters.forEach((c) => cio.observe(c));
  } else {
    counters.forEach(animateCounter);
  }

  /* ---------- Lazy images with skeleton ---------- */
  function loadImg(img) {
    const src = img.dataset.src;
    if (!src) return;
    img.src = src;
    img.addEventListener("load", () => {
      img.classList.add("loaded");
      const sk = img.parentElement.querySelector(".img-skeleton");
      if (sk) sk.classList.add("hidden");
    });
    img.addEventListener("error", () => {
      const sk = img.parentElement.querySelector(".img-skeleton");
      if (sk) sk.classList.add("hidden");
    });
  }
  const lazyImgs = document.querySelectorAll(".lazy-img");
  if ("IntersectionObserver" in window) {
    const lio = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            loadImg(e.target);
            lio.unobserve(e.target);
          }
        });
      },
      { rootMargin: "200px" }
    );
    lazyImgs.forEach((img) => lio.observe(img));
  } else {
    lazyImgs.forEach(loadImg);
  }

  /* ---------- Carousel controls ---------- */
  document.querySelectorAll(".rec-section").forEach((section) => {
    const track = section.querySelector(".carousel-track");
    const prev = section.querySelector(".carousel-prev");
    const next = section.querySelector(".carousel-next");
    if (!track) return;
    const step = () => Math.min(track.clientWidth * 0.8, 600);
    if (prev) prev.addEventListener("click", () => track.scrollBy({ left: -step(), behavior: "smooth" }));
    if (next) next.addEventListener("click", () => track.scrollBy({ left: step(), behavior: "smooth" }));
  });

  /* ---------- Subtle card tilt on hover ---------- */
  document.querySelectorAll(".tilt").forEach((card) => {
    card.addEventListener("mousemove", (ev) => {
      const r = card.getBoundingClientRect();
      const x = (ev.clientX - r.left) / r.width - 0.5;
      const y = (ev.clientY - r.top) / r.height - 0.5;
      card.style.transform = `translateY(-8px) rotateX(${-y * 6}deg) rotateY(${x * 6}deg)`;
    });
    card.addEventListener("mouseleave", () => {
      card.style.transform = "";
    });
  });

  /* ---------- Wishlist toggle (AJAX) ---------- */
  document.querySelectorAll(".wishlist-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.preventDefault();
      const pid = btn.dataset.pid;
      try {
        const res = await fetch(`/wishlist/toggle/${pid}`, {
          method: "POST",
          headers: { Accept: "application/json" },
        });
        if (res.status === 401 || res.redirected) {
          window.location.href = "/login";
          return;
        }
        const data = await res.json();
        btn.classList.toggle("active", data.added);
        const icon = btn.querySelector("i");
        if (icon) icon.className = data.added ? "bi bi-heart-fill" : "bi bi-heart";
      } catch (_) {
        /* ignore network errors */
      }
    });
  });

  /* ---------- Search typeahead + voice ---------- */
  const searchInput = document.getElementById("globalSearch");
  const suggestBox = document.getElementById("searchSuggest");
  let debounce;

  async function runSuggest(q) {
    if (!q || q.length < 2) {
      suggestBox.classList.remove("show");
      suggestBox.innerHTML = "";
      return;
    }
    try {
      const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&limit=6`);
      const data = await res.json();
      if (!data.results.length) {
        suggestBox.classList.remove("show");
        return;
      }
      suggestBox.innerHTML = data.results
        .map(
          (p) => `
        <a class="suggest-item" href="/product/${p.id}">
          <img src="${p.image_url}" alt="" />
          <span>${p.name}</span>
          <span class="s-price">$${p.price.toFixed(2)}</span>
        </a>`
        )
        .join("");
      suggestBox.classList.add("show");
    } catch (_) {
      suggestBox.classList.remove("show");
    }
  }

  if (searchInput && suggestBox) {
    searchInput.addEventListener("input", (e) => {
      clearTimeout(debounce);
      const q = e.target.value;
      debounce = setTimeout(() => runSuggest(q), 220);
    });
    document.addEventListener("click", (e) => {
      if (!suggestBox.contains(e.target) && e.target !== searchInput) {
        suggestBox.classList.remove("show");
      }
    });
  }

  /* ---------- Voice search (Web Speech API) ---------- */
  const voiceBtn = document.getElementById("voiceBtn");
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (voiceBtn) {
    if (!SpeechRecognition) {
      voiceBtn.title = "Voice search not supported in this browser";
    } else {
      const recog = new SpeechRecognition();
      recog.lang = "en-US";
      recog.interimResults = false;
      recog.maxAlternatives = 1;
      voiceBtn.addEventListener("click", () => {
        try {
          recog.start();
          voiceBtn.classList.add("listening");
        } catch (_) {}
      });
      recog.addEventListener("result", (ev) => {
        const transcript = ev.results[0][0].transcript;
        if (searchInput) {
          searchInput.value = transcript;
          runSuggest(transcript);
        }
      });
      recog.addEventListener("end", () => voiceBtn.classList.remove("listening"));
      recog.addEventListener("error", () => voiceBtn.classList.remove("listening"));
    }
  }
})();
