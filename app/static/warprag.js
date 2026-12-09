/* WarpRAG live demo: shared animation helpers and widget renderers (plain Canvas 2D, no dependencies).

   Python sends real measurements as JSON to a gr.HTML widget (app/widgets.py); its js_on_load calls
   WarpRAG.render(kind, element, data) every time the value changes. Every animation replays data from the
   GPU call that just ran: where the real event is faster than the eye, the widget says "slow-motion replay".

   Also: numbers in stat cards (.wr-card .v) and headline figures (.wr-big b) count up when they appear. */
(function () {
  if (window.WarpRAG) return;
  const WR = (window.WarpRAG = { renderers: {}, speed: 1 });

  // ---------------------------------------------------------------- basics
  WR.ease = (t) => 1 - Math.pow(1 - Math.min(Math.max(t, 0), 1), 3);
  WR.clamp = (x, a, b) => Math.min(Math.max(x, a), b);
  WR.css = (name, fallback) =>
    getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  WR.fmt = (n, decimals = 0) =>
    Number(n).toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });

  /** A HiDPI canvas filling `parent` (created on first use). Returns {c, g, w, h} in CSS pixels. */
  WR.canvas = (parent, height) => {
    let c = parent.querySelector("canvas.wr-canvas");
    if (!c) {
      c = document.createElement("canvas");
      c.className = "wr-canvas";
      parent.appendChild(c);
    }
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(parent.clientWidth, 200);
    c.style.width = w + "px";
    c.style.height = height + "px";
    c.width = Math.round(w * dpr);
    c.height = Math.round(height * dpr);
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { c, g, w, h: height };
  };

  /** Run frame(p in 0..1, elapsed ms) for `ms` (scaled by WR.speed); a new animation on the same element
      cancels the previous one. Returns a promise resolved at the end. */
  WR.animate = (el, ms, frame) => {
    if (el._wrCancel) el._wrCancel();
    let alive = true;
    el._wrCancel = () => (alive = false);
    const dur = ms / (WR.speed || 1);
    const t0 = performance.now();
    return new Promise((resolve) => {
      const step = (t) => {
        if (!alive) return resolve(false);
        const p = Math.min((t - t0) / dur, 1);
        try {
          frame(p, t - t0);
        } catch (e) {
          console.error("WarpRAG frame", e);
          return resolve(false);
        }
        if (p < 1) requestAnimationFrame(step);
        else resolve(true);
      };
      requestAnimationFrame(step);
    });
  };

  /** Animate the first number in `node`'s first text node from 0 to its value, keeping the text around it
      (prefix like "+" or "−", suffix like "×" or "%", and child elements such as <small> units). */
  const NUM = /([\-−]?)(\d[\d,]*\.?\d*)/;
  WR.countUp = (node, ms = 900) => {
    if (!node || node.dataset.wrCounted) return;
    node.dataset.wrCounted = "1";
    const t = [...node.childNodes].find((n) => n.nodeType === 3 && NUM.test(n.textContent));
    if (!t) return;
    const orig = t.textContent;
    const m = orig.match(NUM);
    const digits = m[2];
    const to = parseFloat(digits.replace(/,/g, ""));
    if (!isFinite(to) || to === 0) return;
    const decimals = (digits.split(".")[1] || "").length;
    const commas = digits.includes(",");
    const show = (v) => (commas ? WR.fmt(v, decimals) : v.toFixed(decimals));
    const t0 = performance.now();
    const step = (now) => {
      const p = WR.ease((now - t0) / ms);
      t.textContent = orig.replace(digits, show(to * p));
      if (p < 1) requestAnimationFrame(step);
      else t.textContent = orig;
    };
    requestAnimationFrame(step);
  };

  // count up every new stat card / headline number as it appears
  const scan = (root) => {
    if (!root.querySelectorAll) return;
    root.querySelectorAll(".wr-card .v, .wr-big b, [data-countup]").forEach((n) => WR.countUp(n));
  };
  const start = () => {
    scan(document.body);
    new MutationObserver((muts) => muts.forEach((m) => m.addedNodes.forEach(scan))).observe(document.body, {
      childList: true,
      subtree: true,
    });
  };
  if (document.body) start();
  else document.addEventListener("DOMContentLoaded", start);

  // ---------------------------------------------------------------- widget plumbing
  /** Called by every widget (app/widgets.py) when its value changes. */
  WR.render = (kind, el, data) => {
    const box = el.querySelector(".wr-widget") || el;
    const fn = WR.renderers[kind];
    if (!fn) {
      box.textContent = `(no renderer for ${kind})`;
      return;
    }
    try {
      fn(box, data || {});
    } catch (e) {
      console.error("WarpRAG render", kind, e);
      box.innerHTML = `<div class="wr-note">Animation failed (${e.message}); the numbers below are unaffected.</div>`;
    }
  };

  /** A small "slow-motion replay" tag for the corner of a widget. */
  WR.badge = (box, text) => {
    let b = box.querySelector(".wr-replay");
    if (!b) {
      b = document.createElement("div");
      b.className = "wr-replay";
      box.appendChild(b);
    }
    b.textContent = text;
  };

  // ---------------------------------------------------------------- renderer: pulse (UI-1 demo + loading)
  // data: {label, value, unit, bars: [0..1]} -> bars grow, the value counts up.
  WR.renderers.pulse = (box, d) => {
    box.innerHTML = `<div class="wr-pulse-head"><span class="wr-pulse-v">0</span>
      <span class="wr-pulse-u"></span><div class="wr-pulse-l"></div></div>`;
    box.querySelector(".wr-pulse-u").textContent = d.unit || "";
    box.querySelector(".wr-pulse-l").textContent = d.label || "";
    const v = box.querySelector(".wr-pulse-v");
    const { g, w, h } = WR.canvas(box, 90);
    const bars = d.bars || [];
    const names = d.names || [];
    WR.animate(box, 1100, (p) => {
      g.clearRect(0, 0, w, h);
      const gap = 14;
      const bw = Math.min(160, Math.max(4, (w - 20) / Math.max(bars.length, 1) - gap));
      const base = names.length ? h - 20 : h - 6;
      g.font = "12px Inter, system-ui, sans-serif";
      bars.forEach((b, i) => {
        const q = WR.ease(p * 1.4 - i * 0.08);
        const x = 10 + i * (bw + gap);
        g.fillStyle = i === d.highlight ? "#5eead4" : "rgba(159,179,207,.55)";
        g.fillRect(x, base, bw, -(base - 8) * b * q);
        if (names[i]) {
          g.fillStyle = "#cfdaea";
          g.fillText(names[i], x, h - 5);
        }
      });
      v.textContent = WR.fmt((d.value || 0) * WR.ease(p), d.decimals || 0);
    });
  };
})();
