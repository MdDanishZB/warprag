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
    const cs = getComputedStyle(parent);
    const inner = parent.clientWidth - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0);
    const w = Math.max(inner, 200);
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
    // a widget in a hidden tab has no width yet: draw it when it first becomes visible
    if (!box.clientWidth) {
      box._wrPending = [kind, el, data];
      if (!box._wrObs && window.ResizeObserver) {
        box._wrObs = new ResizeObserver(() => {
          if (box.clientWidth && box._wrPending) {
            const p = box._wrPending;
            box._wrPending = null;
            WR.render(...p);
          }
        });
        box._wrObs.observe(box);
      }
      return;
    }
    box._wrPending = null;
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
      { n: "Answer", t: d.generate_ms, d: !gen ? "generation off" : st >= 4 ? `${d.words} words · ${d.llm || "language model"}` : st >= 2 ? `${d.llm || "writing"}… ${d.words} words` : d.llm || "language model" },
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

  // ---------------------------------------------------------------- shared timeline + controls
  WR.seg = (t, a, b) => WR.clamp((t - a) / (b - a), 0, 1);
  WR.colors = { teal: "#5eead4", tealDim: "rgba(94,234,212,.35)", dim: "rgba(159,179,207,.22)",
    ink: "#e6edf7", muted: "#9fb3cf", amber: "#fbbf24", blue: "#60a5fa", white: "#ffffff" };

  /** Replay / speed buttons above a canvas widget; `again()` re-runs the animation. */
  WR.controls = (box, again) => {
    const bar = document.createElement("div");
    bar.className = "wr-ctrl";
    bar.innerHTML = `<button data-a="replay">↻ Replay</button><span>speed</span>` +
      [0.5, 1, 2].map((v) => `<button data-s="${v}" class="${(WR.speed || 1) === v ? "on" : ""}">×${v}</button>`).join("");
    bar.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.dataset.s) WR.speed = parseFloat(b.dataset.s);
      again();
    });
    box.appendChild(bar);
  };

  // ---------------------------------------------------------------- renderer: decision (Try adaptive search)
  // A slow-motion replay of one adaptive decision: the 64 nearest groups, round 1, the model's predicted
  // neighbours per group, the cost rule picking the budget, round 2, the truth from exact search, the oracle,
  // and the vectors saved. Every number comes from the GPU call that just ran.
  WR.renderers.decision = (box, d, root) => {
    root._wrDec = d;
    box.innerHTML = "";
    WR.controls(box, () => WR.render("decision", root, root._wrDec));
    WR.badge(box, `slow-motion replay of a ${d.ms ? WR.ms(d.ms) : "~2 ms"} GPU decision`);
    const H = 400;
    const { g, w, h } = WR.canvas(box, H);
    const C = WR.colors;
    const P = d.P, p1 = d.p1, m = d.m;
    const L = 8, R = w - 8, slot = (R - L) / P;
    const xOf = (i) => L + slot * i;                       // left edge of rank i
    const topY = 84, baseY = 250, tileY = 262, tileH = 20;
    const pred = d.pred.map((v) => (v == null ? 0 : v));
    const ymax = Math.max(1, ...pred, ...d.true) * 1.15;
    const yv = (v) => baseY - (baseY - topY) * (v / ymax);
    const sc = d.score, smin = Math.min(...sc), smax = Math.max(...sc);
    const ys = (v) => baseY - 10 - (baseY - topY - 20) * ((v - smin) / Math.max(smax - smin, 1e-9));
    const best = sc.indexOf(smax);
    const fmt = (v) => WR.fmt(Math.round(v));
    const label = (txt, x, y, col, align = "left", size = 12, weight = "") => {
      g.font = `${weight} ${size}px Inter, system-ui, sans-serif`;
      g.fillStyle = col; g.textAlign = align; g.fillText(txt, x, y);
    };
    const vline = (i, col, dash, p, txt, row) => {
      if (p <= 0) return;
      const x = xOf(i);
      const ly = 34 + row * 15;
      g.save(); g.globalAlpha = p; g.strokeStyle = col; g.lineWidth = 2; g.setLineDash(dash);
      g.beginPath(); g.moveTo(x, ly + 3); g.lineTo(x, tileY + tileH + 4); g.stroke(); g.restore();
      const right = x > w * 0.6;                           // labels near the right edge read leftwards
      g.globalAlpha = p; label(txt, right ? x - 4 : x + 4, ly, col, right ? "right" : "left", 12, "600"); g.globalAlpha = 1;
    };
    WR.animate(box, 4800, (t) => {
      g.clearRect(0, 0, w, h);
      // legend
      label("▮ predicted neighbours per group", L, 16, "rgba(96,165,250,.95)", "left", 12);
      label("┄ cost rule: neighbours − λ × vectors", L + 210, 16, C.amber, "left", 12);
      if (t > 0.74) label("◆ true neighbours (exact search)", R, 16, C.white, "right", 12);
      g.strokeStyle = "rgba(255,255,255,.12)"; g.beginPath(); g.moveTo(L, baseY + .5); g.lineTo(R, baseY + .5); g.stroke();
      // tiles: appear, round 1, round 2
      const tIn = WR.seg(t, 0, 0.1), tR1 = WR.seg(t, 0.1, 0.18), tR2 = WR.seg(t, 0.58, 0.76);
      for (let i = 0; i < P; i++) {
        const shown = WR.ease(tIn * P - i * 0.9 > 0 ? (tIn * P - i * 0.9) / 3 : 0);
        if (shown <= 0) continue;
        let col = C.dim;
        if (i < p1 && tR1 > 0) col = C.teal;
        else if (i >= p1 && i < m && tR2 * (m - p1) > i - p1) col = C.tealDim;
        g.globalAlpha = shown; g.fillStyle = col;
        g.fillRect(xOf(i) + 1, tileY, Math.max(slot - 2, 1), tileH);
      }
      g.globalAlpha = 1;
      label("the 64 nearest groups, nearest first", L, tileY + tileH + 16, C.muted, "left", 12);
      if (tR1 > 0) label("round 1", xOf(0), tileY - 4, C.teal, "left", 11, "600");
      // predicted-neighbour bars grow, rank by rank
      const tB = WR.seg(t, 0.18, 0.4);
      for (let i = p1; i < P; i++) {
        const q = WR.ease(tB * 1.6 - (i - p1) / (P - p1) * 0.6);
        if (q <= 0 || !pred[i]) continue;
        g.fillStyle = i < m && t > 0.58 ? C.teal : "rgba(96,165,250,.75)";
        const y = yv(pred[i] * q);
        g.fillRect(xOf(i) + slot * 0.18, y, slot * 0.64, baseY - y);
      }
      // the cost rule: predicted neighbours − λ × vectors, drawn left to right; its peak is the budget
      const tC = WR.seg(t, 0.4, 0.56);
      if (tC > 0) {
        const n = Math.max(1, Math.round(tC * (sc.length - 1)));
        g.strokeStyle = C.amber; g.lineWidth = 2; g.setLineDash([4, 3]); g.beginPath();
        for (let j = 0; j <= n; j++) { const x = xOf(p1 + j); j ? g.lineTo(x, ys(sc[j])) : g.moveTo(x, ys(sc[j])); }
        g.stroke(); g.setLineDash([]);
        const j = Math.min(n, best), x = xOf(p1 + j);
        g.fillStyle = C.amber; g.beginPath(); g.arc(x, ys(sc[j]), 5, 0, 7); g.fill();
      }
      // the budget, normal IVF, the oracle
      vline(m, C.teal, [], WR.seg(t, 0.54, 0.6), `budget: ${m} groups`, 0);
      vline(d.nprobe, C.muted, [6, 4], WR.seg(t, 0.6, 0.7), `normal IVF: ${d.nprobe}`, 1);
      // truth from exact search: diamonds pop in
      const tT = WR.seg(t, 0.74, 0.86);
      d.true.forEach((v, i) => {
        if (!v || tT <= 0) return;
        const q = WR.ease(tT * 1.5 - i / P * 0.5);
        if (q <= 0) return;
        const x = xOf(i) + slot / 2, y = yv(v), r = 5 * q + 1;
        g.fillStyle = C.white; g.beginPath();
        g.moveTo(x, y - r); g.lineTo(x + r, y); g.lineTo(x, y + r); g.lineTo(x - r, y); g.closePath(); g.fill();
      });
      vline(Math.min(d.oracle, P), C.white, [2, 3], WR.seg(t, 0.82, 0.88), `oracle: ${d.oracle}${d.beyond ? "+" : ""}`, 2);
      // vectors scanned: from normal IVF's count down to ours
      const tV = WR.seg(t, 0.84, 1);
      if (tV > 0) {
        const v = d.vp + (d.va - d.vp) * WR.ease(tV), y1 = H - 58;
        label(fmt(v), L, y1, C.teal, "left", 32, "800");
        g.font = "800 32px Inter, system-ui, sans-serif";
        const wv = g.measureText(fmt(v)).width;
        label("vectors scanned", L + wv + 10, y1 - 14, C.ink, "left", 13, "600");
        label(`normal IVF: ${fmt(d.vp)}`, L + wv + 10, y1 + 2, C.muted, "left", 12);
        if (tV >= 1) {
          const pct = Math.round(100 * Math.abs(d.saved));
          label(`${d.saved >= 0 ? "−" : "+"}${pct}%`, R, y1, d.saved >= 0 ? C.teal : C.amber, "right", 32, "800");
          g.font = "800 32px Inter, system-ui, sans-serif";
          label("vectors", R - g.measureText(`${pct}%  `).width - 18, y1 - 14, C.muted, "right", 12);
          const found = `found ${Math.round(d.rec_a * d.k)}/${d.k} exact neighbours (normal IVF ${Math.round(d.rec_p * d.k)}/${d.k})`;
          const tag = d.match ? "✓ same decision as the GPU kernel" : "⚠ differs from the kernel (float tie)";
          g.font = "600 13px Inter, system-ui, sans-serif";
          const both = `${found}  ·  ${tag}`;
          label(g.measureText(both).width < R - L ? both : found, L, H - 22, C.ink, "left", 13, "600");
          if (g.measureText(both).width >= R - L) label(tag, L, H - 6, d.match ? C.teal : C.amber, "left", 12, "600");
        }
      }
    });
  };

  // ---------------------------------------------------------------- renderer: map (Try adaptive search)
  // The knowledge base as islands (IVF groups); the question lands as a star, its round-1 groups glow, then
  // the groups the model chose, then the passages it found. Timed to match the decision replay.
  WR.renderers.map = (box, d, root) => {
    root._wrMap = d;
    box.innerHTML = "";
    if (!d || !d.bg) return;
    const H = 400, G = 1000;
    const { g, w, h } = WR.canvas(box, H);
    const C = WR.colors, bg = d.bg, q = d.q;
    const pad = 14, S = Math.min(w - 2 * pad, H - 2 * pad - 18), ox = (w - S) / 2, oy = pad;
    const X = (v) => ox + (v / G) * S, Y = (v) => oy + (v / G) * S;
    const hue = (k) => `hsla(${(k * 137.508) % 360},55%,62%,.38)`;
    // background, drawn once per render into an offscreen canvas
    const off = document.createElement("canvas");
    off.width = w; off.height = H;
    const o = off.getContext("2d");
    for (let i = 0; i < bg.pg.length; i++) {
      o.fillStyle = hue(bg.pg[i]);
      o.fillRect(X(bg.p[2 * i]) - 1, Y(bg.p[2 * i + 1]) - 1, 2, 2);
    }
    const cx = (k) => X(bg.c[2 * k]), cy = (k) => Y(bg.c[2 * k + 1]);
    const ring = (k, r, col, a, lw = 2) => {
      g.globalAlpha = a; g.strokeStyle = col; g.lineWidth = lw;
      g.beginPath(); g.arc(cx(k), cy(k), r, 0, 7); g.stroke(); g.globalAlpha = 1;
    };
    const caption = () => {
      g.font = "11px Inter, system-ui, sans-serif"; g.fillStyle = C.muted; g.textAlign = "left";
      g.fillText("map of the IVF groups (t-SNE of centroids): for intuition, not distances", ox, H - 6);
    };
    if (!q) {
      g.drawImage(off, 0, 0, w, H); caption();
      return;
    }
    WR.animate(box, 4800, (t) => {
      g.clearRect(0, 0, w, h);
      g.drawImage(off, 0, 0, w, H);
      // normal IVF's groups (outline) for comparison
      const tN = WR.seg(t, 0.6, 0.7);
      for (let i = 0; i < q.nprobe && tN > 0; i++) ring(q.probes[i], 7, C.muted, 0.45 * tN, 1);
      // round 1, then round 2 (the model's choice), one group at a time
      const tR1 = WR.seg(t, 0.1, 0.18), tR2 = WR.seg(t, 0.58, 0.76);
      for (let i = 0; i < q.p1; i++) if (tR1 > 0) ring(q.probes[i], 10 + 4 * (1 - tR1), C.teal, tR1, 3);
      const n2 = Math.round(tR2 * (q.m - q.p1));
      for (let i = 0; i < n2; i++) ring(q.probes[q.p1 + i], 8, C.teal, 0.85, 2);
      // the question lands
      const tS = WR.seg(t, 0, 0.12);
      if (tS > 0) {
        const sx = X(q.star[0]), sy = Y(q.star[1]) - 40 * (1 - WR.ease(tS));
        g.globalAlpha = tS; g.fillStyle = C.amber; g.beginPath();
        for (let k = 0; k < 10; k++) {
          const r = k % 2 ? 4 : 10, a = -Math.PI / 2 + (k * Math.PI) / 5;
          k ? g.lineTo(sx + r * Math.cos(a), sy + r * Math.sin(a)) : g.moveTo(sx + r * Math.cos(a), sy + r * Math.sin(a));
        }
        g.closePath(); g.fill(); g.globalAlpha = 1;
      }
      // the passages it found pulse (exact matches in white)
      const tF = WR.seg(t, 0.74, 0.9);
      if (tF > 0) {
        const pulse = 1 + 0.5 * Math.sin(t * 40);
        q.found.forEach((f) => {
          g.fillStyle = f[2] ? C.white : C.amber; g.globalAlpha = tF;
          g.beginPath(); g.arc(X(f[0]), Y(f[1]), 3.5 * pulse, 0, 7); g.fill();
        });
        g.globalAlpha = 1;
      }
      caption();
      g.font = "12px Inter, system-ui, sans-serif"; g.textAlign = "right"; g.fillStyle = C.ink;
      g.fillText(`★ your question · ◯ ${q.m} groups searched (normal IVF: ${q.nprobe})`, w - pad, 16);
    });
  };

  // ---------------------------------------------------------------- renderer: smplayer (Inside the GPU)
  // The real per-block SM timestamps of two IVF scans, played back like a video: 40 SM lanes fill with blocks
  // as time runs, naive and chunked race to their finish lines, the idle tail is shaded at the end.
  WR.renderers.smplayer = (box, d, root) => {
    root._wrSm = d;
    box.innerHTML = "";
    WR.controls(box, () => WR.render("smplayer", root, root._wrSm));
    const runs = d.runs || [];
    const T = Math.max(...runs.map((r) => r.span), 1);
    WR.badge(box, `slow-motion playback of ${WR.ms(T / 1000)} of GPU time`);
    const laneH = 4, gap = 30, head = 22;
    const panelH = d.sms * laneH;
    const H = runs.length * (panelH + gap + head) + 40;
    const { g, w } = WR.canvas(box, H);
    const C = WR.colors;
    const L = 8, R = w - 160, xs = (t) => L + (R - L) * (t / T);
    const scrub = document.createElement("input");
    scrub.type = "range"; scrub.min = 0; scrub.max = 1000; scrub.value = 0; scrub.className = "wr-scrub";
    box.appendChild(scrub);
    const draw = (now) => {
      g.clearRect(0, 0, w, H);
      let y0 = 6;
      runs.forEach((r, k) => {
        const b = r.b, top = y0 + head;
        g.font = "600 13px Inter, system-ui, sans-serif"; g.textAlign = "left";
        g.fillStyle = k ? C.teal : C.blue; g.fillText(r.name, L, y0 + 14);
        g.fillStyle = "rgba(255,255,255,.04)"; g.fillRect(L, top, R - L, panelH);
        let running = new Set();
        for (let i = 0; i < b.length; i += 3) {
          const sm = b[i], s0 = b[i + 1], e0 = b[i + 2];
          if (s0 > now) continue;
          const e = Math.min(e0, now), live = e0 > now;
          if (live) running.add(sm);
          g.fillStyle = live ? (k ? C.teal : C.blue) : k ? "rgba(94,234,212,.45)" : "rgba(96,165,250,.45)";
          g.fillRect(xs(s0), top + sm * laneH, Math.max(xs(e) - xs(s0), 0.8), laneH - 1);
        }
        const finished = now >= r.span;
        // finish line + idle tail once this run is done
        if (finished) {
          g.fillStyle = "rgba(251,191,36,.16)"; g.fillRect(xs(r.t90), top, xs(r.span) - xs(r.t90), panelH);
          g.strokeStyle = C.amber; g.lineWidth = 2; g.beginPath(); g.moveTo(xs(r.span), top - 4); g.lineTo(xs(r.span), top + panelH + 4); g.stroke();
        }
        g.font = "700 22px Inter, system-ui, sans-serif"; g.textAlign = "left";
        g.fillStyle = C.ink; g.fillText(finished ? `${WR.ms(r.span / 1000)}` : `${running.size}/${d.sms}`, R + 12, top + panelH / 2);
        g.font = "12px Inter, system-ui, sans-serif"; g.fillStyle = C.muted;
        g.fillText(finished ? `finished · ${Math.round(100 * r.busy)}% busy` : "SMs busy now", R + 12, top + panelH / 2 + 18);
        if (finished) { g.fillStyle = C.amber; g.fillText(`idle tail ${Math.round(100 * r.tail)}%`, R + 12, top + panelH / 2 + 34); }
        y0 = top + panelH + gap;
      });
      // time cursor
      g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1; g.setLineDash([3, 3]);
      g.beginPath(); g.moveTo(xs(now), 4); g.lineTo(xs(now), H - 30); g.stroke(); g.setLineDash([]);
      g.font = "12px Inter, system-ui, sans-serif"; g.fillStyle = C.muted; g.textAlign = "left";
      g.fillText(`t = ${WR.ms(now / 1000)}   ·   each row is one of the ${d.sms} SMs   ·   ${d.where || ""}`, L, H - 10);
      if (now >= T && runs.length === 2) {
        const dt = runs[0].span - runs[1].span;
        g.font = "700 14px Inter, system-ui, sans-serif"; g.fillStyle = dt > 0 ? C.teal : C.amber; g.textAlign = "right";
        g.fillText(dt > 0 ? `chunked finished ${WR.ms(dt / 1000)} earlier` : `chunked ${WR.ms(-dt / 1000)} slower here`, w - 8, H - 10);
      }
    };
    scrub.addEventListener("input", () => {
      if (box._wrCancel) box._wrCancel();
      draw((scrub.value / 1000) * T);
    });
    WR.animate(box, 5200, (p) => { scrub.value = Math.round(p * 1000); draw(p * T); });
  };

  // ---------------------------------------------------------------- renderer: race (Benchmark race)
  // Bars arrive as each engine finishes; the newest grows in and its number counts up; the winner is
  // crowned at the end. Bar length is the speed-up over the slowest engine, on a log scale.
  WR.renderers.race = (box, d, root) => {
    const prev = root._wrRace && root._wrRace.metric === d.metric ? root._wrRace.rows.length : 0;
    root._wrRace = d;
    const rows = d.rows || [];
    if (!rows.length) {
      box.innerHTML = `<div class="wr-race-empty">Press a race button: every engine answers the same queries, live.</div>`;
      return;
    }
    const sp = rows.map((r) => r.v);
    const worst = d.higher ? Math.min(...sp) : Math.max(...sp);
    const speed = rows.map((r) => (d.higher ? r.v / worst : worst / r.v));
    const top = Math.max(...speed, 1.0001);
    const width = (s) => 10 + 90 * (Math.log(s) / Math.log(top || 2));
    const best = speed.indexOf(Math.max(...speed));
    const unit = d.higher ? "q/s" : "ms";
    box.innerHTML = `<div class="wr-race">${rows.map((r, i) => {
      const crown = d.done && i === best ? " win" : "";
      const isNew = i >= prev ? " new" : "";
      const rec = r.recall == null ? "" : ` · recall ${r.recall.toFixed(3)}${r.recall >= 0.99 ? " ✓" : ""}`;
      const sx = speed[i] < 1.05 ? "baseline" : `${speed[i] >= 10 ? WR.fmt(speed[i]) : speed[i].toFixed(1)}× faster`;
      return `<div class="row${isNew}${crown}${r.ours ? " ours" : ""}">
        <div class="nm">${d.done && i === best ? "🏆 " : ""}${r.name}</div>
        <div class="tr"><div class="fill" style="--w:${width(speed[i]).toFixed(1)}%;--c:${r.color}"></div>
          <div class="val"><b data-v="${r.v}">${d.higher ? WR.fmt(r.v) : r.v.toFixed(3)}</b> ${unit} · ${sx}${rec}</div></div></div>`;
    }).join("")}</div><div class="wr-race-foot">${d.done ? "finished" : `${rows.length}/${d.total || "?"} engines finished`} · bar length = speed-up over the slowest (log scale)</div>`;
    // count up the newest value
    box.querySelectorAll(".row.new b[data-v]").forEach((b) => {
      const v = parseFloat(b.dataset.v);
      WR.tween(b, 0, v, (x) => (d.higher ? WR.fmt(x) : x.toFixed(3)), 900);
    });
  };

  // ---------------------------------------------------------------- renderer: crowd (Many users)
  // Users stream in as dots, reach the router gate (which flips to the engine it picks), wait in the GPU as one
  // batch for the measured batch time (slow motion), and leave answered. Underneath, both engines' measured
  // times for the same batch race as bars.
  WR.renderers.crowd = (box, d, root) => {
    root._wrCrowd = d;
    box.innerHTML = "";
    WR.controls(box, () => WR.render("crowd", root, root._wrCrowd));
    const E = d.engines, used = d.used, other = used === "plain" ? "adaptive" : "plain";
    const slowest = Math.max(E.plain.ms, E.adaptive.ms);
    WR.badge(box, `slow-motion replay · real batch time ${WR.ms(E[used].ms)}${d.replayed ? " (saved)" : ""}`);
    const H = 400;
    const { g, w } = WR.canvas(box, H);
    const C = WR.colors;
    const laneY = { plain: 70, adaptive: 170 }, midY = 120;
    const gateX = w * 0.3, gpuX0 = w * 0.55, gpuX1 = w * 0.72, exitX = w - 30;
    const col = { plain: C.blue, adaptive: C.teal };
    // deterministic jitter per dot
    const n = d.dots, rnd = (i, k) => ((Math.sin(i * 12.9898 + k * 78.233) * 43758.5453) % 1 + 1) % 1;
    const tGate = 0.22, tGpu0 = 0.42, tGpu1 = 0.78;          // phases of the 5 s replay
    const label = (txt, x, y, c, align = "left", size = 12, weight = "") => {
      g.font = `${weight} ${size}px Inter, system-ui, sans-serif`; g.fillStyle = c; g.textAlign = align; g.fillText(txt, x, y);
    };
    WR.animate(box, 5200, (t) => {
      g.clearRect(0, 0, w, H);
      // lanes
      ["plain", "adaptive"].forEach((e) => {
        const on = e === used;
        g.strokeStyle = on && t > tGate ? col[e] : "rgba(255,255,255,.12)"; g.lineWidth = on && t > tGate ? 3 : 2;
        g.beginPath(); g.moveTo(gateX, midY); g.bezierCurveTo(gateX + 60, midY, gateX + 60, laneY[e], gateX + 120, laneY[e]);
        g.lineTo(exitX, laneY[e]); g.stroke();
        label(E[e].label + (d.router === e ? "  ← router's choice" : ""), gateX + 130, laneY[e] - 12,
          on ? col[e] : C.muted, "left", 13, on ? "700" : "");
      });
      // the router gate flips to its engine
      const flip = WR.ease(WR.seg(t, 0.12, tGate));
      const ang = (d.router === "adaptive" ? 1 : -1) * 0.55 * flip;
      g.save(); g.translate(gateX, midY); g.rotate(ang);
      g.fillStyle = C.amber; g.fillRect(0, -3, 46, 6); g.restore();
      g.fillStyle = C.amber; g.beginPath(); g.arc(gateX, midY, 9, 0, 7); g.fill();
      label(d.forced ? "forced engine" : "router", gateX, midY + 30, C.amber, "center", 12, "700");
      // the GPU box: glows while the batch runs, with a progress bar for the measured time
      const run = WR.seg(t, tGpu0, tGpu1);
      const y0 = laneY[used] - 26;
      g.fillStyle = run > 0 && run < 1 ? "rgba(94,234,212,.16)" : "rgba(255,255,255,.05)";
      g.strokeStyle = run > 0 && run < 1 ? col[used] : "rgba(255,255,255,.2)"; g.lineWidth = 2;
      g.fillRect(gpuX0, y0, gpuX1 - gpuX0, 52); g.strokeRect(gpuX0, y0, gpuX1 - gpuX0, 52);
      label("GPU", (gpuX0 + gpuX1) / 2, y0 - 6, C.ink, "center", 12, "700");
      g.fillStyle = col[used]; g.fillRect(gpuX0, y0 + 52, (gpuX1 - gpuX0) * run, 4);
      if (run > 0) label(`${WR.ms(E[used].ms * run)}`, (gpuX0 + gpuX1) / 2, y0 + 72, col[used], "center", 13, "700");
      // the dots
      let answered = 0;
      for (let i = 0; i < n; i++) {
        const start = 0.18 * (i / n) * 0.9;                     // staggered arrivals
        const p = WR.seg(t, start, start + 0.24);
        if (p <= 0) continue;
        const jy = (rnd(i, 1) - 0.5) * 34, jx = (rnd(i, 2) - 0.5) * 18;
        let x, y, c = "rgba(230,237,247,.85)";
        if (t < tGpu0) {                                          // walk to the gate, then into the GPU
          x = 14 + (gateX - 20) * WR.ease(p) + jx * 0.3;
          y = midY + jy;
          if (t > tGate) {
            const q = WR.seg(t, tGate, tGpu0);
            x = gateX + (gpuX0 + 6 + rnd(i, 3) * (gpuX1 - gpuX0 - 12) - gateX) * WR.ease(q);
            y = midY + (laneY[used] - midY) * WR.ease(q) + jy * (1 - q) + (rnd(i, 4) - 0.5) * 40 * q;
          }
        } else if (t < tGpu1) {                                   // waiting in the batch
          x = gpuX0 + 6 + rnd(i, 3) * (gpuX1 - gpuX0 - 12);
          y = laneY[used] + (rnd(i, 4) - 0.5) * 40;
        } else {                                                  // answered: leave to the right
          const q = t >= 1 ? 1 : WR.ease(WR.seg(t, tGpu1 + 0.1 * rnd(i, 5), tGpu1 + 0.1 * rnd(i, 5) + 0.1));
          x = gpuX0 + 6 + rnd(i, 3) * (gpuX1 - gpuX0 - 12) + (exitX - gpuX1) * q;
          y = laneY[used] + (rnd(i, 4) - 0.5) * 40;
          c = q > 0 ? col[used] : c;
          if (q >= 1) answered++;
        }
        g.fillStyle = c; g.beginPath(); g.arc(x, y, 2.6, 0, 7); g.fill();
      }
      label(`${WR.fmt(d.n)} users${d.per_dot > 1 ? ` (1 dot = ${d.per_dot})` : ""}`, 14, midY - 34, C.ink, "left", 13, "700");
      label(`answered ${WR.fmt(Math.min(d.n, answered * d.per_dot))}`, exitX, laneY[used] + 40, col[used], "right", 13, "700");
      // both engines on the same batch: time bars (shorter = faster)
      const bt = WR.seg(t, tGpu0, 1), bx = 150, bw = w - bx - 160;
      ["plain", "adaptive"].forEach((e, k) => {
        const y = 262 + k * 40, full = E[e].ms / slowest, p = Math.min(bt / Math.max(full, 1e-9), 1) * full;
        label(E[e].label, bx - 10, y + 15, e === used ? col[e] : C.muted, "right", 13, e === used ? "700" : "");
        g.fillStyle = "rgba(255,255,255,.06)"; g.fillRect(bx, y, bw, 20);
        g.fillStyle = col[e]; g.globalAlpha = e === used ? 1 : 0.55; g.fillRect(bx, y, bw * p, 20); g.globalAlpha = 1;
        label(`${WR.ms(E[e].ms * Math.min(bt / Math.max(full, 1e-9), 1))}  ·  ${WR.fmt(E[e].qps * (bt >= full ? 1 : 0))} q/s`,
          bx + bw + 8, y + 15, C.ink, "left", 12, "600");
      });
      label("same batch, both engines (shorter is faster)", bx, 250, C.muted, "left", 12);
      if (t >= 1) {
        const f = E[other].ms / E[used].ms;
        const verdict = f >= 1
          ? `${E[used].label} served this batch ${f.toFixed(2)}× faster than ${E[other].label}`
          : `${E[other].label} would have been ${(1 / f).toFixed(2)}× faster for this batch`;
        label(verdict, 14, H - 14, f >= 1 ? C.teal : C.amber, "left", 15, "700");
        if (d.crossover) label(`measured crossover: adaptive IVF from ${WR.fmt(d.crossover)} users`, w - 14, H - 14, C.muted, "right", 12);
      }
    });
  };
})();
