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

  /** Animate a number in `node` from `from` to `to` with formatter `fmt` (cancels a running tween). */
  WR.tween = (node, from, to, fmt, ms = 600) => {
    if (!node) return;
    if (node._wrT) cancelAnimationFrame(node._wrT);
    if (from === to || from == null) {
      node.textContent = fmt(to);
      return;
    }
    const t0 = performance.now();
    const step = (now) => {
      const p = WR.ease((now - t0) / ms);
      node.textContent = fmt(from + (to - from) * p);
      if (p < 1) node._wrT = requestAnimationFrame(step);
    };
    node._wrT = requestAnimationFrame(step);
  };

  /** 0.42 ms / 12.3 ms / 1.24 s */
  WR.ms = (v) => (v == null ? "–" : v < 1 ? v.toFixed(2) + " ms" : v < 1000 ? v.toFixed(1) + " ms" : (v / 1000).toFixed(2) + " s");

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
      fn(box, data || {}, el);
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

  // ---------------------------------------------------------------- renderer: pipeline (Ask WarpRAG)
  // Question -> embed -> GPU search -> LLM answer, lit stage by stage as the real events arrive, then the
  // time split (Amdahl): how small the GPU search slice is next to the language model.
  WR.renderers.pipeline = (box, d, root) => {
    const prev = root._wrPipe || { stage: -1 };
    root._wrPipe = d;
    const st = d.stage || 0;
    const gen = !d.gen_off;
    const search = [
      d.n_passages ? WR.fmt(d.n_passages) + " passages" : "",
      d.groups ? `${d.groups[0]} of ${d.groups[1]} groups` : "",
      d.found ? `${d.found[0]}/${d.found[1]} exact matches` : "",
    ].filter(Boolean).join(" · ");
    const stages = [
      { n: "Question", t: "", d: "you" },
      { n: "Embed", t: d.embed_ms, d: "MiniLM, 384 numbers" },
      { n: "GPU search", t: d.search_ms, d: (d.engine ? d.engine + " · " : "") + search, gpu: true },
      { n: "Answer", t: d.generate_ms, d: !gen ? "generation off" : st >= 4 ? `${d.words} words` : st >= 2 ? `writing… ${d.words} words` : "language model" },
    ];
    const stateFor = (i, g) => {
      if (g < 0) return "wait"; // idle: nothing asked yet
      if (i === 0) return "done";
      const doneAt = [0, 1, 2, 4][i];
      if (g >= doneAt) return "done";
      const activeAt = [[], [0], [1], [2, 3]][i];
      return activeAt.includes(g) ? "active" : "wait";
    };
    const html = stages.map((s, i) => {
      const now = stateFor(i, st);
      const just = now === "done" && stateFor(i, prev.stage) !== "done" ? " just" : "";
      const next = i + 1 < stages.length ? stateFor(i + 1, st) : null;
      const conn = next == null ? "" : `<div class="wr-pl-c ${next === "active" ? "flow" : next === "done" ? "done" : ""}"><i></i></div>`;
      return `<div class="wr-pl-s ${now}${just}${s.gpu ? " gpu" : ""}"><div class="n">${s.n}</div>` +
        `<div class="t" data-i="${i}">${i ? WR.ms(s.t) : "?"}</div><div class="d"></div></div>${conn}`;
    }).join("");
    box.innerHTML = `<div class="wr-pl">${html}</div><div class="wr-pl-split"></div>`;
    box.querySelectorAll(".wr-pl-s .d").forEach((n, i) => (n.textContent = stages[i].d));
    // tween the times from their previous values
    [null, "embed_ms", "search_ms", "generate_ms"].forEach((k, i) => {
      if (!k || d[k] == null) return;
      WR.tween(box.querySelector(`.t[data-i="${i}"]`), prev[k] == null ? 0 : prev[k], d[k], WR.ms, 500);
    });
    if (d.replayed) WR.badge(box, "replay of a recorded run");
    // the time split, once everything is done
    if (st >= 4 && d.embed_ms != null && d.search_ms != null) {
      const parts = [["embed", d.embed_ms], ["GPU search", d.search_ms], ["answer", gen ? d.generate_ms || 0 : 0]];
      const tot = parts.reduce((a, p) => a + p[1], 0) || 1;
      const pct = (v) => (100 * v) / tot;
      const sp = box.querySelector(".wr-pl-split");
      sp.innerHTML = `<div class="bar">${parts.map(([n, v], i) => `<span class="seg s${i}" style="--w:${Math.max(pct(v), 0.6)}%"></span>`).join("")}</div>
        <div class="lbl"></div>`;
      const s = pct(d.search_ms);
      sp.querySelector(".lbl").textContent = gen
        ? `GPU search is ${s < 1 ? s.toFixed(2) : s.toFixed(1)}% of the ${WR.ms(tot)} total: the language model dominates (Amdahl's law).`
        : `Total ${WR.ms(tot)}: GPU search ${WR.ms(d.search_ms)}, embedding ${WR.ms(d.embed_ms)}.`;
      requestAnimationFrame(() => sp.classList.add("show"));
    }
  };
})();
