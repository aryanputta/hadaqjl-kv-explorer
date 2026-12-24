(() => {
  const D = window.HADAQJL_DATA;

  const VIEWS = [
    { id: "outliers", num: "01", name: "Outliers & Packing" },
    { id: "budget",   num: "02", name: "Memory Budget" },
    { id: "quality",  num: "03", name: "Pareto Quality" },
    { id: "qjl",      num: "04", name: "QJL Bias & GPU" },
  ];

  const PAL = {
    ink: "#161614",
    ink2: "#4A4944",
    muted: "#78756E",
    rule: "#E4E1D9",
    ruleStrong: "#C9C4B8",
    accent: "#1E3A5F",
    accentMid: "#4B6B94",
    accentLight: "#7F99B9",
    accentSoft: "#E8EEF5",
    rust: "#B53D2C",
    ochre: "#9A6B16",
    ok: "#2D6A4F",
    stone: "#CBC7BE",
  };

  const state = {
    view: "outliers",
    rhtAfter: false,
    histLog: true,
    packMode: "3b+QJL",
    modelId: "llama3-8b",
    ctx: 131072,
    batch: 1,
    includeWeights: false,
    selectedMethod: "HadaQJL 3b+QJL",
    colabJson: null,
    colabFileName: null,
  };

  const navEl = document.getElementById("nav-list");
  const mainEl = document.getElementById("main");
  const topGpuEl = document.getElementById("top-gpu-status");
  const ttEl = document.getElementById("tooltip");

  function showTooltip(evt, title, meta) {
    ttEl.innerHTML = `<div class="tt-t">${title}</div><div class="tt-m">${meta}</div>`;
    ttEl.hidden = false;
    const x = Math.min(window.innerWidth - 250, evt.clientX + 14);
    const y = Math.max(12, evt.clientY - 12);
    ttEl.style.left = x + "px";
    ttEl.style.top = y + "px";
  }
  function hideTooltip() {
    ttEl.hidden = true;
  }

  function fmtSigned(v, dec = 4) {
    return (v >= 0 ? "+" : "") + v.toFixed(dec);
  }

  function renderNav() {
    navEl.innerHTML = VIEWS.map(v => `
      <button class="tab-btn" role="tab" data-view="${v.id}" aria-selected="${state.view === v.id}">
        <span class="tab-num">${v.num}</span>
        <span>${v.name}</span>
      </button>
    `).join("");
    navEl.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        if (state.view === btn.dataset.view) return;
        state.view = btn.dataset.view;
        hideTooltip();
        render(true);
      });
    });
  }

  /* =========================================================
     VIEW 01 — Outlier Kurtosis & Byte-Packing Bitfield Strip
     ========================================================= */
  function buildStemGeometry(vec) {
    const W = 780, H = 200, padL = 40, padR = 16, padT = 16, padB = 26;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const maxAmp = 4.2;
    const midY = padT + plotH / 2;
    const barW = plotW / 128;
    return { W, H, padL, padR, padT, padB, plotW, plotH, maxAmp, midY, barW };
  }

  function updateStemsInPlace() {
    const dist = D.distribution;
    const vec = state.rhtAfter ? dist.rot_vec : dist.raw_vec;
    const g = buildStemGeometry(vec);
    const svg = document.getElementById("stem-svg");
    if (!svg) return;
    vec.forEach((val, i) => {
      const rect = svg.querySelector(`[data-stem="${i}"]`);
      if (!rect) return;
      const clamped = Math.max(-g.maxAmp, Math.min(g.maxAmp, val));
      const h = (Math.abs(clamped) / g.maxAmp) * (g.plotH / 2);
      const y = clamped >= 0 ? g.midY - h : g.midY;
      const isSpike = Math.abs(val) > 2.0;
      rect.setAttribute("y", y.toFixed(1));
      rect.setAttribute("height", Math.max(1.2, h).toFixed(1));
      rect.setAttribute("fill", isSpike ? PAL.rust : (state.rhtAfter ? PAL.accent : "#8C8980"));
      rect.dataset.val = val.toFixed(3);
    });
    const ghostGroup = document.getElementById("stem-ghosts");
    if (ghostGroup) ghostGroup.style.opacity = state.rhtAfter ? "0.22" : "0";
    const lgSw = document.getElementById("lg-main-swatch");
    const lgTx = document.getElementById("lg-main-text");
    const lgGh = document.getElementById("lg-ghost-item");
    if (lgSw) lgSw.style.background = state.rhtAfter ? PAL.accent : "#9B968B";
    if (lgTx) lgTx.textContent = state.rhtAfter ? "Rotated Gaussian-like channel" : "Normal channel (|k| ≤ 2.0)";
    if (lgGh) { lgGh.style.display = state.rhtAfter ? "inline-flex" : "none"; lgGh.style.opacity = state.rhtAfter ? "1" : "0"; }

    // Update KPI numbers cleanly
    const kVal = document.getElementById("kpi-kurt");
    const mVal = document.getElementById("kpi-max");
    const mNote = document.getElementById("kpi-vec-kurt");
    if (kVal) {
      kVal.textContent = (state.rhtAfter ? dist.rot_tensor_kurtosis : dist.raw_tensor_kurtosis).toFixed(2);
      kVal.className = "metric-val " + (state.rhtAfter ? "c-accent" : "c-rust");
    }
    if (mVal) mVal.textContent = (state.rhtAfter ? dist.rot_vec_max : dist.raw_vec_max).toFixed(2);
    if (mNote) mNote.textContent = `vector kurtosis = ${(state.rhtAfter ? dist.rot_vec_kurtosis : dist.raw_vec_kurtosis).toFixed(2)}`;

    // Toggle underline buttons
    const bRaw = document.getElementById("btn-raw");
    const bRot = document.getElementById("btn-rot");
    if (bRaw && bRot) {
      bRaw.setAttribute("aria-pressed", String(!state.rhtAfter));
      bRot.setAttribute("aria-pressed", String(state.rhtAfter));
      bRaw.parentElement.classList.toggle("rust-active", !state.rhtAfter);
    }

    // Re-render histogram only
    const histBox = document.getElementById("hist-container");
    if (histBox) histBox.innerHTML = renderHistSvg();
  }

  function renderHistSvg() {
    const dist = D.distribution;
    const hist = state.rhtAfter ? dist.hist_rot_pct : dist.hist_raw_pct;
    const edges = dist.hist_edges;
    const W = 780, H = 178, padL = 52, padR = 16, padT = 16, padB = 28;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const barW = plotW / hist.length;

    const minLog = -4, maxLog = 2; // 0.0001% to 100%
    const fracOf = pct => {
      if (state.histLog) {
        if (pct <= 0) return 0;
        const lg = Math.log10(Math.max(pct, 1e-4));
        return Math.max(0, Math.min(1, (lg - minLog) / (maxLog - minLog)));
      }
      return Math.min(1, pct / 70.0);
    };

    const yTicks = state.histLog
      ? [
          { v: 100, l: "100%" },
          { v: 10, l: "10%" },
          { v: 1, l: "1%" },
          { v: 0.1, l: "0.1%" },
          { v: 0.01, l: "0.01%" },
          { v: 0.001, l: "0.001%" },
        ]
      : [
          { v: 70, l: "70%" },
          { v: 50, l: "50%" },
          { v: 25, l: "25%" },
          { v: 0, l: "0%" },
        ];

    const gridSvg = yTicks.map(t => {
      const y = padT + plotH - fracOf(t.v) * plotH;
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${PAL.rule}" stroke-dasharray="${t.v === 0 ? "" : "2,3"}"/>
        <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" fill="${PAL.muted}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="end">${t.l}</text>
      `;
    }).join("");

    const barsSvg = hist.map((pct, i) => {
      const bh = fracOf(pct) * plotH;
      const x = padL + i * barW;
      const y = padT + plotH - bh;
      const lo = edges[i], hi = edges[i + 1];
      const isTail = lo >= 3.0;
      const fill = isTail ? (state.rhtAfter ? PAL.accent : PAL.rust) : "#A8A49B";
      const hOut = pct > 0 ? Math.max(1.5, bh) : 0;
      return `<rect x="${(x + 1.5).toFixed(1)}" y="${(padT + plotH - hOut).toFixed(1)}" width="${Math.max(3, barW - 3).toFixed(1)}" height="${hOut.toFixed(1)}" rx="1" fill="${fill}" opacity="${pct > 0 ? 0.92 : 0}"><title>|k| ∈ [${lo.toFixed(1)}, ${hi.toFixed(1)}): ${pct.toFixed(4)}%</title></rect>`;
    }).join("");

    const xTicks = [0, 4, 8, 12, 16, 20, 24].map(i => {
      const x = padL + i * barW;
      const val = edges[Math.min(i, edges.length - 1)];
      return `<text x="${x.toFixed(1)}" y="${H - 8}" fill="${PAL.muted}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="middle">${val.toFixed(0)}</text>`;
    }).join("");

    const tailX = padL + (3.0 / edges[edges.length - 1]) * plotW;
    return `
      <svg class="wide-svg" viewBox="0 0 ${W} ${H}" aria-label="Full tensor magnitude histogram">
        ${gridSvg}
        <line x1="${tailX.toFixed(1)}" y1="${padT}" x2="${tailX.toFixed(1)}" y2="${padT + plotH}" stroke="${state.rhtAfter ? PAL.accent : PAL.rust}" stroke-opacity="0.45" stroke-dasharray="3,3"/>
        <text x="${(tailX + 5).toFixed(1)}" y="${padT + 10}" fill="${state.rhtAfter ? PAL.accent : PAL.rust}" font-family="Inter,sans-serif" font-size="11" font-weight="500">tail |k| ≥ 3.0</text>
        ${barsSvg}
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="${PAL.ruleStrong}"/>
        ${xTicks}
      </svg>
    `;
  }

  function renderPackHtml() {
    const pd = D.pack_demos[state.packMode];
    const codesBytes = pd.code_words_hex.length * 4;
    const qjlBytes = pd.qjl_words_hex.length * 4;
    const scaleBytes = 2;
    const normBytes = 2;
    const totalK = pd.k_bytes;
    const baseK = 256;
    const pctTotal = (totalK / baseK) * 100;
    const wCodes = (codesBytes / totalK) * 100;
    const wQjl = (qjlBytes / totalK) * 100;
    const wScale = (scaleBytes / totalK) * 100;
    const wNorm = (normBytes / totalK) * 100;
    const kComp = (baseK / totalK).toFixed(2);
    const kvComp = (512 / pd.total_bytes).toFixed(2);
    const savedPct = (((baseK - totalK) / baseK) * 100).toFixed(1);

    return `
      <div class="pack-track-wrap">
        <div class="pack-track-head">
          <span><strong>FP16 baseline</strong> <span class="c-muted">— 128 channels × 2 bytes</span></span>
          <span class="mono c-muted">256 B / Key token · 512 B K+V</span>
        </div>
        <div class="pack-track">
          <div class="pack-base"><span class="mono">256 B uncompressed FP16 Key vector</span></div>
        </div>
      </div>

      <div class="pack-track-wrap" style="margin-bottom:0">
        <div class="pack-track-head">
          <span><strong>${state.packMode} packed Key</strong> <span class="c-accent mono pack-ratio">${kComp}× smaller K · ${kvComp}× K+V</span></span>
          <span class="mono"><strong>${totalK} B</strong> / Key (${pd.total_bytes} B K+V)</span>
        </div>
        <div class="pack-track">
          <div class="pack-fill" style="width:${pctTotal.toFixed(2)}%">
            <div class="pack-seg seg-codes" style="width:${wCodes.toFixed(2)}%" title="k_codes: ${codesBytes} B (${pd.code_words_hex.length}×u32)">${codesBytes >= 24 ? codesBytes + "B" : ""}</div>
            <div class="pack-seg seg-qjl" style="width:${wQjl.toFixed(2)}%" title="qjl_signs: ${qjlBytes} B (4×u32)">${qjlBytes >= 14 ? qjlBytes + "B" : ""}</div>
            <div class="pack-seg seg-scale" style="width:${Math.max(wScale, 2.2).toFixed(2)}%" title="k_scale fp16: 2 B"></div>
            <div class="pack-seg seg-norm" style="width:${Math.max(wNorm, 2.2).toFixed(2)}%" title="qjl_norm fp16: 2 B"></div>
          </div>
          <div class="pack-saved">−${savedPct}% (${baseK - totalK} B saved)</div>
        </div>
      </div>

      <div class="pack-legend">
        <span class="lg-item"><span class="lg-swatch seg-codes"></span><code>k_codes</code> <span class="mono">${codesBytes} B</span> (${pd.code_words_hex.length}×u32)</span>
        <span class="lg-item"><span class="lg-swatch seg-qjl"></span><code>qjl_signs</code> <span class="mono">${qjlBytes} B</span> (4×u32)</span>
        <span class="lg-item"><span class="lg-swatch seg-scale"></span><code>k_scale</code> <span class="mono">2 B</span> (fp16=${pd.k_scale.toFixed(5)})</span>
        <span class="lg-item"><span class="lg-swatch seg-norm"></span><code>qjl_norm</code> <span class="mono">2 B</span> (fp16=${pd.qjl_norm.toFixed(5)})</span>
      </div>

      <div class="pack-dot-check">
        <div class="pd-item">
          <div class="k">True FP32 dot product (q·k)</div>
          <div class="v">${fmtSigned(pd.true_dot, 5)}</div>
          <div class="s">single-token pack-demo, seed=7</div>
        </div>
        <div class="pd-item">
          <div class="k">${pd.bits}-bit centroids only</div>
          <div class="v">${fmtSigned(pd.base_dot, 5)}</div>
          <div class="s c-rust">err ${fmtSigned(pd.base_err, 5)}</div>
        </div>
        <div class="pd-item">
          <div class="k">${pd.bits}-bit + 1-bit QJL residual</div>
          <div class="v">${fmtSigned(pd.qjl_dot, 5)}</div>
          <div class="s c-accent">err ${fmtSigned(pd.qjl_err, 5)} (delta ${fmtSigned(pd.qjl_delta, 5)})</div>
        </div>
      </div>

      <details class="hex-tray">
        <summary>Inspect raw uint32 HBM hex words</summary>
        <div class="hex-body">
          <pre>k_codes[${pd.code_words_hex.length}xu32]: ${pd.code_words_hex.slice(0, 6).join(" ")}${pd.code_words_hex.length > 6 ? "\n                  " + pd.code_words_hex.slice(6, 12).join(" ") : ""}${pd.code_words_hex.length > 12 ? "\n                  " + pd.code_words_hex.slice(12).join(" ") : ""}
qjl_signs[4xu32]: ${pd.qjl_words_hex.join(" ")}</pre>
        </div>
      </details>
    `;
  }

  function renderOutliers(animate) {
    const dist = D.distribution;
    const vec = state.rhtAfter ? dist.rot_vec : dist.raw_vec;
    const g = buildStemGeometry(vec);

    const ghostBars = dist.raw_vec.map((val, i) => {
      const clamped = Math.max(-g.maxAmp, Math.min(g.maxAmp, val));
      const h = (Math.abs(clamped) / g.maxAmp) * (g.plotH / 2);
      const y = clamped >= 0 ? g.midY - h : g.midY;
      const x = g.padL + i * g.barW;
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, g.barW - 1.4).toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" fill="${Math.abs(val) > 2.0 ? PAL.rust : PAL.stone}"/>`;
    }).join("");

    const activeBars = vec.map((val, i) => {
      const clamped = Math.max(-g.maxAmp, Math.min(g.maxAmp, val));
      const h = (Math.abs(clamped) / g.maxAmp) * (g.plotH / 2);
      const y = clamped >= 0 ? g.midY - h : g.midY;
      const x = g.padL + i * g.barW;
      const fill = Math.abs(val) > 2.0 ? PAL.rust : (state.rhtAfter ? PAL.accent : "#8C8980");
      return `<rect class="stem-bar" data-stem="${i}" data-val="${val.toFixed(3)}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, g.barW - 1.4).toFixed(1)}" height="${Math.max(1.2, h).toFixed(1)}" rx="0.5" fill="${fill}" style="cursor:crosshair"/>`;
    }).join("");

    const yTicks = [-4, -2, 0, 2, 4].map(t => {
      const y = g.midY - (t / g.maxAmp) * (g.plotH / 2);
      return `
        <line x1="${g.padL}" y1="${y.toFixed(1)}" x2="${g.W - g.padR}" y2="${y.toFixed(1)}" stroke="${t === 0 ? PAL.ink : PAL.rule}" stroke-opacity="${t === 0 ? 0.5 : 1}" stroke-dasharray="${t === 0 ? "" : "2,3"}"/>
        <text x="${g.padL - 8}" y="${(y + 3.5).toFixed(1)}" fill="${PAL.muted}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="end">${t > 0 ? "+" + t : t}</text>
      `;
    }).join("");

    const xTicks = [0, 32, 64, 96, 127].map(c => {
      const x = g.padL + c * g.barW + g.barW / 2;
      return `<text x="${x.toFixed(1)}" y="${g.H - 7}" fill="${PAL.muted}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="middle">ch ${c}</text>`;
    }).join("");

    mainEl.innerHTML = `
      <div class="${animate ? "view-enter" : ""}">
        <div class="view-head">
          <div>
            <h2><span class="v-num">01</span>Why Naive Low-Bit Quantization Fails</h2>
            <p class="view-lead">Heavy-tailed outlier channels force uniform quantizers to stretch step sizes across empty range. An in-register warp-shuffle Walsh-Hadamard rotation (<code>__shfl_xor_sync</code>, 0 B shared memory) collapses kurtosis from <span class="mono">52.88</span> to <span class="mono">3.21</span> so Gaussian Lloyd-Max centroids fit cleanly.</p>
          </div>
          <div class="view-aside">
            <div>Synthetic outlier + RoPE KV</div>
            <div class="mono">B=2 · H_kv=8 · S=1024 · D=128</div>
          </div>
        </div>

        <section class="section">
          <div class="sec-head">
            <div>
              <h3 class="sec-title">Key channel rotation &amp; heavy-tail collapse</h3>
              <p class="sec-sub">Toggle to watch outlier spikes spread across all 128 channels inside warp registers.</p>
            </div>
            <div class="useg ${!state.rhtAfter ? "rust-active" : ""}" role="group" aria-label="RHT toggle">
              <button id="btn-raw" aria-pressed="${!state.rhtAfter}">Before RHT (<span class="mono">52.88</span>)</button>
              <button id="btn-rot" aria-pressed="${state.rhtAfter}">After warp-shuffle RHT (<span class="mono">3.21</span>)</button>
            </div>
          </div>

          <div class="metrics-row">
            <div class="metric">
              <div class="metric-lbl">Full-tensor kurtosis</div>
              <div class="metric-val ${state.rhtAfter ? "c-accent" : "c-rust"}" id="kpi-kurt">${(state.rhtAfter ? dist.rot_tensor_kurtosis : dist.raw_tensor_kurtosis).toFixed(2)}</div>
              <div class="metric-note">Gaussian reference = 3.00</div>
            </div>
            <div class="metric">
              <div class="metric-lbl">Single Key max |k|</div>
              <div class="metric-val" id="kpi-max">${(state.rhtAfter ? dist.rot_vec_max : dist.raw_vec_max).toFixed(2)}</div>
              <div class="metric-note" id="kpi-vec-kurt">vector kurtosis = ${(state.rhtAfter ? dist.rot_vec_kurtosis : dist.raw_vec_kurtosis).toFixed(2)}</div>
            </div>
            <div class="metric">
              <div class="metric-lbl">RHT shared memory</div>
              <div class="metric-val">0 B</div>
              <div class="metric-note"><code>__shfl_xor_sync</code> in registers</div>
            </div>
            <div class="metric">
              <div class="metric-lbl">Tensor elements measured</div>
              <div class="metric-val">${(dist.tensor_elements / 1e6).toFixed(2)}M</div>
              <div class="metric-note">C11 CPU export (seed=2026)</div>
            </div>
          </div>

          <div class="fig">
            <div class="fig-cap">
              <span class="fig-title">Single Key vector across 128 channels</span>
              <span class="fig-meta">Fixed y-axis [−4.2, +4.2] · spikes with |k| &gt; 2.0 in rust</span>
            </div>
            <div class="scroll-hint">Scroll chart horizontally →</div>
            <div class="fig-scroll">
              <svg class="wide-svg" id="stem-svg" viewBox="0 0 ${g.W} ${g.H}" aria-label="Single Key channel amplitudes">
                ${yTicks}
                <g id="stem-ghosts" style="opacity:${state.rhtAfter ? 0.22 : 0};transition:opacity 280ms var(--ease)">${ghostBars}</g>
                ${activeBars}
                ${xTicks}
              </svg>
            </div>
            <div class="fig-legend">
              <span class="lg-item"><span class="lg-swatch" style="background:${PAL.rust}"></span>Outlier channel (|k| &gt; 2.0)</span>
              <span class="lg-item"><span class="lg-swatch" id="lg-main-swatch" style="background:${state.rhtAfter ? PAL.accent : "#9B968B"}"></span><span id="lg-main-text">${state.rhtAfter ? "Rotated Gaussian-like channel" : "Normal channel (|k| ≤ 2.0)"}</span></span>
              <span class="lg-item" id="lg-ghost-item" style="opacity:${state.rhtAfter ? 1 : 0.35};display:${state.rhtAfter ? "inline-flex" : "none"}"><span class="lg-swatch" style="background:${PAL.rust};opacity:0.25"></span>Ghost of Before-RHT spikes</span>
            </div>
          </div>

          <div class="fig" style="margin-bottom:0">
            <div class="fig-cap">
              <span class="fig-title">Full-tensor |k| magnitude histogram (${dist.tensor_elements.toLocaleString()} values)</span>
              <div class="useg" role="group" aria-label="Histogram scale">
                <button id="h-log" aria-pressed="${state.histLog}">Log y-axis</button>
                <button id="h-lin" aria-pressed="${!state.histLog}">Linear y-axis</button>
              </div>
            </div>
            <div class="scroll-hint">Scroll chart horizontally →</div>
            <div class="fig-scroll" id="hist-container">${renderHistSvg()}</div>
            <div class="fig-meta" style="margin-top:6px">Log scale reveals the heavy tail spanning |k| = 3 to 12 that disappears under linear scaling.</div>
          </div>
        </section>

        <section class="section">
          <div class="sec-head">
            <div>
              <h3 class="sec-title">Proportional Key byte-packing layout</h3>
              <p class="sec-sub">Exact HBM footprint per token per KV head for <code>D=128</code> including fp16 metadata.</p>
            </div>
            <div class="useg" role="group" aria-label="Bit-width">
              ${["2b+QJL", "3b+QJL", "4b+QJL"].map(m => `<button class="pk-btn" data-mode="${m}" aria-pressed="${state.packMode === m}">${m}</button>`).join("")}
            </div>
          </div>

          <div class="pack-panel" id="pack-panel">${renderPackHtml()}</div>
        </section>
      </div>
    `;

    document.getElementById("btn-raw").addEventListener("click", () => { state.rhtAfter = false; updateStemsInPlace(); });
    document.getElementById("btn-rot").addEventListener("click", () => { state.rhtAfter = true; updateStemsInPlace(); });
    document.getElementById("h-log").addEventListener("click", () => {
      state.histLog = true;
      document.getElementById("h-log").setAttribute("aria-pressed", "true");
      document.getElementById("h-lin").setAttribute("aria-pressed", "false");
      document.getElementById("hist-container").innerHTML = renderHistSvg();
    });
    document.getElementById("h-lin").addEventListener("click", () => {
      state.histLog = false;
      document.getElementById("h-log").setAttribute("aria-pressed", "false");
      document.getElementById("h-lin").setAttribute("aria-pressed", "true");
      document.getElementById("hist-container").innerHTML = renderHistSvg();
    });
    mainEl.querySelectorAll(".pk-btn").forEach(b => {
      b.addEventListener("click", () => {
        state.packMode = b.dataset.mode;
        mainEl.querySelectorAll(".pk-btn").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.mode === state.packMode)));
        document.getElementById("pack-panel").innerHTML = renderPackHtml();
      });
    });

    const stemSvg = document.getElementById("stem-svg");
    stemSvg.addEventListener("mousemove", e => {
      const idx = e.target.getAttribute && e.target.getAttribute("data-stem");
      if (idx == null) { hideTooltip(); return; }
      const val = e.target.getAttribute("data-val");
      showTooltip(e, `Channel ${idx}`, `${state.rhtAfter ? "After RHT" : "Before RHT"}: k = ${val}`);
    });
    stemSvg.addEventListener("mouseleave", hideTooltip);
  }

  /* =========================================================
     VIEW 02 — Memory Budget & OOM Calculator (HTML/CSS Bars)
     ========================================================= */
  function renderBudget(animate) {
    const model = D.models.find(m => m.id === state.modelId);
    const wGib = state.includeWeights ? model.weights_bf16_gib : 0;
    const fp16Gib = (state.batch * model.layers * model.kv_heads * state.ctx * 512) / (1024 ** 3);

    const rows = D.modes_d128.map(m => {
      const kvGib = (state.batch * model.layers * model.kv_heads * state.ctx * m.bytes) / (1024 ** 3);
      const totalGib = kvGib + wGib;
      return {
        ...m,
        kvGib,
        totalGib,
        savedGib: fp16Gib - kvGib,
        vsFp16: 512 / m.bytes,
        fit16: totalGib <= 16 * 0.92,
        fit24: totalGib <= 24 * 0.92,
        fit80: totalGib <= 80 * 0.92,
      };
    });

    const maxVal = Math.max(26, ...rows.map(r => r.totalGib)) * 1.06;
    // Choose the primary tight GPU cap for visual overflow hatching
    const refCap = state.includeWeights && model.id === "llama3-8b" ? 24 : (maxVal > 30 ? 24 : 16);
    const usableCap = refCap * 0.92;

    const caps = [
      { gb: 16, lbl: "16G T4", cls: "cap-16" },
      { gb: 24, lbl: "24G L4", cls: "cap-24" },
      { gb: 80, lbl: "80G A100", cls: "" },
    ].filter(c => c.gb <= maxVal * 0.98);

    const refLinesHtml = caps.map(c => {
      const pct = (c.gb / maxVal) * 100;
      return `<div class="mem-bg-line ${c.cls}" style="left:${pct.toFixed(2)}%"><span class="mem-bg-tag ${c.cls}">${c.lbl}</span></div>`;
    }).join("");

    const modeColor = id => {
      if (id === "FP16") return "#3E3D39";
      if (id === "INT8") return "#9C9890";
      if (id === "4b+QJL") return "#6A86A8";
      if (id === "3b+QJL") return "#1E3A5F";
      if (id === "2b+QJL") return "#2C4F7C";
      return "#4E7098";
    };

    const barsHtml = rows.map(r => {
      const wPct = Math.min(100, (wGib / maxVal) * 100);
      const totalPct = Math.min(100, (r.totalGib / maxVal) * 100);
      const capPct = (usableCap / maxVal) * 100;
      const isOom = r.totalGib > usableCap;
      const kvFitEnd = Math.min(totalPct, capPct);
      const kvNormalPct = Math.max(0, kvFitEnd - wPct);
      const overflowPct = isOom ? Math.max(0, totalPct - Math.max(wPct, capPct)) : 0;
      const wFitPct = Math.min(wPct, totalPct);
      const fitsLabel = refCap === 16 ? (r.fit16 ? "T4 OK" : "T4 OOM") : (r.fit24 ? "L4 OK" : "L4 OOM");
      const fitsCls = refCap === 16 ? (r.fit16 ? "fit-ok" : "fit-oom") : (r.fit24 ? "fit-ok" : "fit-oom");

      return `
        <div class="mem-row">
          <div class="mem-lbl ${r.id === "INT8" ? "is-dim" : ""}">${r.id}</div>
          <div class="mem-track-area">
            <div class="mem-track">
              ${wFitPct > 0 ? `<div class="mem-seg mem-weights" style="width:${wFitPct.toFixed(2)}%" title="BF16 weights: ${wGib.toFixed(2)} GiB"></div>` : ""}
              ${kvNormalPct > 0 ? `<div class="mem-seg" style="width:${kvNormalPct.toFixed(2)}%;background:${modeColor(r.id)}" title="KV cache: ${r.kvGib.toFixed(2)} GiB"></div>` : ""}
              ${overflowPct > 0 ? `<div class="mem-seg mem-overflow" style="width:${overflowPct.toFixed(2)}%" title="Over ${refCap}G GPU usable headroom (${usableCap.toFixed(1)} GiB)"></div>` : ""}
            </div>
          </div>
          <div class="mem-val">
            <span>${r.totalGib.toFixed(2)} GiB</span>
            <span class="fit-pill ${fitsCls}">${fitsLabel}</span>
          </div>
        </div>
      `;
    }).join("");

    mainEl.innerHTML = `
      <div class="${animate ? "view-enter" : ""}">
        <div class="view-head">
          <div>
            <h2><span class="v-num">02</span>Memory Budget &amp; OOM Calculator</h2>
            <p class="view-lead">Exact byte-accurate KV arithmetic including all FP16 scales and QJL norms. Toggle BF16 weights to see where FP16 and INT8 overflow 16 GB T4 and 24 GB L4 headroom (92% usable) while <code>3b+QJL</code> and <code>2b+QJL</code> fit.</p>
          </div>
          <div class="view-aside">
            <div>${model.name}</div>
            <div class="mono">L=${model.layers} · H_kv=${model.kv_heads} · D=128</div>
          </div>
        </div>

        <section class="section">
          <div class="ctrl-bar">
            <div class="ctrl-group">
              <span class="ctrl-lbl">Model</span>
              <div class="useg">
                ${D.models.map(m => `<button class="m-btn" data-id="${m.id}" aria-pressed="${state.modelId === m.id}">${m.name}</button>`).join("")}
              </div>
            </div>
            <div class="ctrl-group">
              <span class="ctrl-lbl">Context</span>
              <div class="useg">
                ${[4096, 16384, 32768, 65536, 131072].map(c => `<button class="c-btn" data-ctx="${c}" aria-pressed="${state.ctx === c}">${c / 1024}K</button>`).join("")}
              </div>
            </div>
            <div class="ctrl-group">
              <span class="ctrl-lbl">Batch</span>
              <div class="useg">
                ${[1, 4, 8].map(b => `<button class="b-btn" data-b="${b}" aria-pressed="${state.batch === b}">B=${b}</button>`).join("")}
              </div>
            </div>
            <div class="ctrl-group">
              <span class="ctrl-lbl">Scope</span>
              <div class="useg">
                <button id="w-off" aria-pressed="${!state.includeWeights}">KV only</button>
                <button id="w-on" aria-pressed="${state.includeWeights}">KV + BF16 weights (${model.weights_bf16_gib}G)</button>
              </div>
            </div>
          </div>

          <div class="mem-chart">
            <div class="mem-grid-wrap">
              <div class="mem-lines-overlay">${refLinesHtml}</div>
              <div class="mem-grid">${barsHtml}</div>
            </div>
            <div class="fig-legend" style="margin-top:20px">
              <span class="lg-item"><span class="lg-swatch" style="background:${PAL.accent}"></span>HadaQJL KV cache</span>
              <span class="lg-item"><span class="lg-swatch" style="background:#3E3D39"></span>FP16 baseline</span>
              ${state.includeWeights ? `<span class="lg-item"><span class="lg-swatch" style="background:#D7D3CA"></span>BF16 model weights (${model.weights_bf16_gib} GiB)</span>` : ""}
              <span class="lg-item"><span class="lg-swatch mem-overflow"></span>Overflow past ${refCap}G usable cap (${usableCap.toFixed(1)} GiB)</span>
            </div>
          </div>

          <div class="scroll-hint">Scroll table horizontally for GPU fit columns →</div>
          <div class="tbl-scroll">
            <table class="booktabs">
              <thead>
                <tr>
                  <th>Mode</th>
                  <th>B / tok / h</th>
                  <th>KV GiB</th>
                  <th>${state.includeWeights ? "Total GiB" : "Saved vs FP16"}</th>
                  <th>vs FP16</th>
                  <th>16G T4</th>
                  <th>24G L4</th>
                  <th>80G A100</th>
                </tr>
              </thead>
              <tbody>
                ${rows.map(r => `
                  <tr class="${r.id === "3b+QJL" || r.id === "2b+QJL" ? "hl" : ""}">
                    <td>${r.id}</td>
                    <td>${r.bytes} B</td>
                    <td>${r.kvGib.toFixed(2)}</td>
                    <td>${state.includeWeights ? r.totalGib.toFixed(2) : "−" + r.savedGib.toFixed(2)}</td>
                    <td>${r.vsFp16.toFixed(2)}×</td>
                    <td class="${r.fit16 ? "c-ok" : "c-rust"}">${r.fit16 ? "OK" : "OOM"}</td>
                    <td class="${r.fit24 ? "c-ok" : "c-rust"}">${r.fit24 ? "OK" : "OOM"}</td>
                    <td class="${r.fit80 ? "c-ok" : "c-rust"}">${r.fit80 ? "OK" : "OOM"}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    `;

    mainEl.querySelectorAll(".m-btn").forEach(b => b.addEventListener("click", () => { state.modelId = b.dataset.id; renderBudget(false); }));
    mainEl.querySelectorAll(".c-btn").forEach(b => b.addEventListener("click", () => { state.ctx = Number(b.dataset.ctx); renderBudget(false); }));
    mainEl.querySelectorAll(".b-btn").forEach(b => b.addEventListener("click", () => { state.batch = Number(b.dataset.b); renderBudget(false); }));
    document.getElementById("w-off").addEventListener("click", () => { state.includeWeights = false; renderBudget(false); });
    document.getElementById("w-on").addEventListener("click", () => { state.includeWeights = true; renderBudget(false); });
  }

  /* =========================================================
     VIEW 03 — Quality vs Compression Pareto Frontier
     ========================================================= */
  function renderQuality(animate) {
    const rows = D.quality_d128_s1024;
    const W = 780, H = 310, padL = 66, padR = 28, padT = 24, padB = 42;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xMin = 40, xMax = 276;
    const yMinLog = -4.2, yMaxLog = 0.0;

    const xPos = b => padL + ((b - xMin) / (xMax - xMin)) * plotW;
    const yPos = kl => {
      const lg = Math.max(yMinLog, Math.min(yMaxLog, Math.log10(Math.max(kl, 1e-5))));
      return padT + ((yMaxLog - lg) / (yMaxLog - yMinLog)) * plotH;
    };

    // Compute true Pareto frontier (minimize bytes AND minimize attn_kl_div)
    const sorted = [...rows].sort((a, b) => a.bytes_per_tok_head - b.bytes_per_tok_head);
    const frontier = [];
    let bestKl = Infinity;
    for (const r of sorted) {
      if (r.attn_kl_div < bestKl) {
        frontier.push(r);
        bestKl = r.attn_kl_div;
      }
    }
    const frontierPath = frontier.map((r, i) => `${i === 0 ? "M" : "L"}${xPos(r.bytes_per_tok_head).toFixed(1)},${yPos(r.attn_kl_div).toFixed(1)}`).join(" ");

    // Dominated region polygon (above/right of frontier)
    const domPts = frontier.map(r => `${xPos(r.bytes_per_tok_head).toFixed(1)},${yPos(r.attn_kl_div).toFixed(1)}`);
    const lastF = frontier[frontier.length - 1];
    const firstF = frontier[0];
    const domPoly = `${xPos(firstF.bytes_per_tok_head).toFixed(1)},${padT} ${domPts.join(" ")} ${W - padR},${yPos(lastF.attn_kl_div).toFixed(1)} ${W - padR},${padT}`;

    const yGrid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0].map(v => {
      const y = yPos(v);
      const lbl = v >= 0.1 ? v.toFixed(1) : v.toExponential(0);
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${PAL.rule}" stroke-dasharray="2,3"/>
        <text x="${padL - 9}" y="${(y + 3.5).toFixed(1)}" fill="${PAL.muted}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="end">${lbl}</text>
      `;
    }).join("");

    const xGrid = [60, 100, 140, 180, 220, 260].map(v => {
      const x = xPos(v);
      return `
        <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="${PAL.rule}" stroke-dasharray="2,3"/>
        <text x="${x.toFixed(1)}" y="${H - 22}" fill="${PAL.muted}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="middle">${v} B</text>
      `;
    }).join("");

    // Clean explicit label placements + leader lines where needed
    const offsets = {
      "INT8 symmetric (no RHT)":   [-12, -10, "end", false],
      "Naive uniform 2b (no RHT)": [12, 4, "start", false],
      "Naive uniform 3b (no RHT)": [12, -5, "start", false],
      "Naive uniform 4b (no RHT)": [14, -12, "start", true],
      "HadaQJL 2b":                [4, -16, "start", false],
      "HadaQJL 2b+QJL":            [-10, 32, "end", true],
      "HadaQJL 3b":                [0, 34, "middle", true],
      "HadaQJL 3b+QJL":            [0, -22, "middle", true],
      "HadaQJL 4b":                [16, -14, "start", true],
      "HadaQJL 4b+QJL":            [0, 26, "middle", true],
    };

    const pointsSvg = rows.map(r => {
      const x = xPos(r.bytes_per_tok_head);
      const y = yPos(r.attn_kl_div);
      const isHada = r.method.startsWith("HadaQJL");
      const isQjl = r.method.includes("+QJL");
      const isSel = r.method === state.selectedMethod;
      const [dx, dy, anchor, leader] = offsets[r.method] || [10, -6, "start", false];
      const shortLbl = r.method
        .replace("Naive uniform ", "Unif ")
        .replace(" (no RHT)", "")
        .replace(" symmetric", "");

      let mark;
      if (isQjl) {
        mark = `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 5.8 : 4.6}" fill="${PAL.accent}" stroke="#FAF9F6" stroke-width="1.5"/>`;
      } else if (isHada) {
        mark = `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 5.5 : 4.4}" fill="#FAF9F6" stroke="${PAL.accent}" stroke-width="2"/>`;
      } else {
        mark = `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 5.5 : 4.4}" fill="#FAF9F6" stroke="${PAL.rust}" stroke-width="2"/>`;
      }

      const halo = isSel ? `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="10.5" fill="${PAL.accentSoft}"/>` : "";
      const leaderEl = leader
        ? `<line x1="${x.toFixed(1)}" y1="${y.toFixed(1)}" x2="${(x + dx * 0.75).toFixed(1)}" y2="${(y + dy * 0.72).toFixed(1)}" stroke="${PAL.ruleStrong}" stroke-width="1"/>`
        : "";

      return `
        <g class="pt" data-method="${r.method}" style="cursor:pointer">
          ${halo}
          ${leaderEl}
          ${mark}
          <text x="${(x + dx).toFixed(1)}" y="${(y + dy).toFixed(1)}" fill="${isSel ? PAL.ink : PAL.ink2}" font-family="Inter,sans-serif" font-size="11" font-weight="${isSel ? 600 : 400}" text-anchor="${anchor}">${shortLbl}</text>
        </g>
      `;
    }).join("");

    mainEl.innerHTML = `
      <div class="${animate ? "view-enter" : ""}">
        <div class="view-head">
          <div>
            <h2><span class="v-num">03</span>Quality vs Compression Pareto Frontier</h2>
            <p class="view-lead">Lower-left is strictly better: fewer HBM bytes per token and lower attention KL divergence. Click any plotted point or table row to highlight it across both views.</p>
          </div>
          <div class="view-aside">
            <div>FP16 baseline = <span class="mono">512 B/tok/h</span></div>
            <div class="mono">B=2 · H_q=32 · H_kv=8 · S=1024</div>
          </div>
        </div>

        <section class="section">
          <p class="insight"><strong>Key result:</strong> <code>HadaQJL 3b+QJL</code> (<span class="mono">118 B</span>, <span class="mono">0.00613 KL</span>, <span class="mono">93.8%</span> top-1) beats <code>Naive uniform 4b</code> (<span class="mono">136 B</span>, <span class="mono">0.01384 KL</span>, <span class="mono">76.6%</span> top-1) while using <strong>13.2% less memory</strong>. At 2-bit, adding RHT + QJL cuts KL <strong>23.5×</strong> vs uniform 2-bit.</p>

          <div class="fig">
            <div class="fig-cap">
              <span class="fig-title">Attention KL divergence (log scale) vs HBM bytes per token per KV head</span>
              <span class="fig-meta">Dashed curve traces the non-dominated Pareto frontier</span>
            </div>
            <div class="scroll-hint">Scroll plot horizontally →</div>
            <div class="fig-scroll">
              <svg class="wide-svg" id="pareto-svg" viewBox="0 0 ${W} ${H}" aria-label="Pareto scatter plot">
                <polygon points="${domPoly}" fill="#161614" fill-opacity="0.024"/>
                ${yGrid}
                ${xGrid}
                <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="${PAL.ruleStrong}"/>
                <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="${PAL.ruleStrong}"/>
                <path d="${frontierPath}" fill="none" stroke="${PAL.accent}" stroke-width="1.4" stroke-dasharray="4,4" opacity="0.7"/>
                ${pointsSvg}
                <text x="${padL + plotW / 2}" y="${H - 4}" fill="${PAL.muted}" font-family="Inter,sans-serif" font-size="11.5" text-anchor="middle">HBM bytes per token per KV head (lower-left is better)</text>
              </svg>
            </div>
            <div class="fig-legend">
              <span class="lg-item"><span class="lg-dot" style="background:${PAL.accent}"></span>HadaQJL + 1-bit QJL</span>
              <span class="lg-item"><span class="lg-dot" style="border:2px solid ${PAL.accent};background:#FAF9F6"></span>HadaQJL (RHT + Lloyd-Max)</span>
              <span class="lg-item"><span class="lg-dot" style="border:2px solid ${PAL.rust};background:#FAF9F6"></span>No-RHT baseline</span>
            </div>
          </div>

          <div class="scroll-hint">Scroll table horizontally →</div>
          <div class="tbl-scroll">
            <table class="booktabs">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>B / tok / h</th>
                  <th>vs FP16</th>
                  <th>Cosine sim</th>
                  <th>Rel L2</th>
                  <th>Attn KL div</th>
                  <th>Top-1 agree</th>
                </tr>
              </thead>
              <tbody>
                ${rows.map(r => `
                  <tr class="clickable q-row ${r.method === state.selectedMethod ? "hl" : ""}" data-method="${r.method}">
                    <td>${r.method}</td>
                    <td>${r.bytes_per_tok_head} B</td>
                    <td>${r.compression_vs_fp16.toFixed(2)}×</td>
                    <td>${r.cosine_sim.toFixed(5)}</td>
                    <td>${r.rel_l2.toFixed(5)}</td>
                    <td>${r.attn_kl_div.toFixed(5)}</td>
                    <td>${(r.top1_agree * 100).toFixed(1)}%</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    `;

    const selectMethod = m => {
      state.selectedMethod = m;
      renderQuality(false);
    };
    mainEl.querySelectorAll(".pt, .q-row").forEach(el => {
      el.addEventListener("click", () => selectMethod(el.dataset.method));
    });
    const svg = document.getElementById("pareto-svg");
    svg.querySelectorAll(".pt").forEach(pt => {
      const row = rows.find(r => r.method === pt.dataset.method);
      pt.addEventListener("mousemove", e => {
        showTooltip(e, row.method, `${row.bytes_per_tok_head} B · KL ${row.attn_kl_div.toFixed(5)} · Top-1 ${(row.top1_agree * 100).toFixed(1)}%`);
      });
      pt.addEventListener("mouseleave", hideTooltip);
    });
  }

  /* =========================================================
     VIEW 04 — QJL Bias Whisker Plot & Live Colab GPU Import
     ========================================================= */
  function renderQjl(animate) {
    const q2 = D.qjl_unbiasedness["2b"];
    const q3 = D.qjl_unbiasedness["3b"];

    // Visual whisker forest plot of inner-product bias around 0
    const W = 780, H = 188, padL = 132, padR = 36, padT = 26, padB = 34;
    const plotW = W - padL - padR;
    const xMin = -2.2, xMax = 5.6;
    const xPos = v => padL + ((v - xMin) / (xMax - xMin)) * plotW;
    const zeroX = xPos(0);

    const xTicks = [-2, -1, 0, 1, 2, 3, 4, 5].map(v => {
      const x = xPos(v);
      return `
        <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="${v === 0 ? PAL.ink : PAL.rule}" stroke-width="${v === 0 ? 1.4 : 1}" stroke-dasharray="${v === 0 ? "3,3" : "2,3"}" opacity="${v === 0 ? 0.65 : 1}"/>
        <text x="${x.toFixed(1)}" y="${H - 12}" fill="${v === 0 ? PAL.ink : PAL.muted}" font-family="IBM Plex Mono,monospace" font-size="10.5" font-weight="${v === 0 ? 500 : 400}" text-anchor="middle">${v > 0 ? "+" + v : v}</text>
      `;
    }).join("");

    const plotRows = [
      { label: "2-bit + QJL", y: 68, d: q2 },
      { label: "3-bit + QJL", y: 122, d: q3 },
    ].map(row => {
      const xNo = xPos(row.d.base_bias_no_qjl);
      const xQjl = xPos(row.d.qjl_empirical_bias);
      const xLo = xPos(row.d.qjl_empirical_bias - row.d.qjl_std_error);
      const xHi = xPos(row.d.qjl_empirical_bias + row.d.qjl_std_error);
      return `
        <line x1="${padL}" y1="${row.y}" x2="${W - padR}" y2="${row.y}" stroke="${PAL.rule}" stroke-width="1"/>
        <text x="${padL - 14}" y="${row.y + 4}" fill="${PAL.ink}" font-family="Inter,sans-serif" font-size="13" font-weight="500" text-anchor="end">${row.label}</text>

        <!-- No-QJL systematic bias -->
        <line x1="${zeroX.toFixed(1)}" y1="${row.y}" x2="${xNo.toFixed(1)}" y2="${row.y}" stroke="${PAL.rust}" stroke-width="1.5" opacity="0.45"/>
        <rect x="${(xNo - 4.5).toFixed(1)}" y="${row.y - 4.5}" width="9" height="9" fill="#FAF9F6" stroke="${PAL.rust}" stroke-width="2"/>
        <text x="${xNo.toFixed(1)}" y="${row.y - 12}" fill="${PAL.rust}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="middle">${fmtSigned(row.d.base_bias_no_qjl, 2)}</text>

        <!-- QJL empirical mean ± 1 SE -->
        <line x1="${xLo.toFixed(1)}" y1="${row.y}" x2="${xHi.toFixed(1)}" y2="${row.y}" stroke="${PAL.accent}" stroke-width="2.5"/>
        <line x1="${xLo.toFixed(1)}" y1="${row.y - 5}" x2="${xLo.toFixed(1)}" y2="${row.y + 5}" stroke="${PAL.accent}" stroke-width="1.5"/>
        <line x1="${xHi.toFixed(1)}" y1="${row.y - 5}" x2="${xHi.toFixed(1)}" y2="${row.y + 5}" stroke="${PAL.accent}" stroke-width="1.5"/>
        <circle cx="${xQjl.toFixed(1)}" cy="${row.y}" r="4.8" fill="${PAL.accent}"/>
        <text x="${xQjl.toFixed(1)}" y="${row.y + 20}" fill="${PAL.accent}" font-family="IBM Plex Mono,monospace" font-size="10.5" text-anchor="middle" style="paint-order:stroke;stroke:#FAF9F6;stroke-width:5px;stroke-linejoin:round">${fmtSigned(row.d.qjl_empirical_bias, 3)} ± ${row.d.qjl_std_error.toFixed(3)}</text>
      `;
    }).join("");

    let gpuHtml = "";
    if (!state.colabJson) {
      gpuHtml = `
        <div class="gpu-status-strip">
          <span class="dot dot-ochre"></span>
          <div><strong>Pending Colab GPU run.</strong> Zero GPU latency, HBM GB/s, or CUDA speedup figures are shown or estimated here. Run <code>notebooks/hadaqjl_kv_colab_bench.ipynb</code> on a Colab T4 / L4 / A100, then import the exported <code>colab_&lt;gpu&gt;_&lt;ts&gt;.json</code> above to render verified CUDA numbers.</div>
        </div>
      `;
    } else {
      const cj = state.colabJson;
      const benches = cj.benchmarks || cj.results || [];
      gpuHtml = `
        <p class="insight">Loaded <code>${state.colabFileName}</code>${cj.gpu_name ? ` — GPU: <strong>${cj.gpu_name}</strong>` : ""}</p>
        ${Array.isArray(benches) && benches.length ? `
          <div class="tbl-scroll">
            <table class="booktabs">
              <thead><tr><th>Config</th><th>Latency (ms)</th><th>Eff. GB/s</th><th>Speedup vs FP16</th></tr></thead>
              <tbody>
                ${benches.map(b => `
                  <tr>
                    <td>${b.name || b.mode || b.label || "row"}</td>
                    <td>${b.latency_ms != null ? Number(b.latency_ms).toFixed(3) : (b.ms != null ? Number(b.ms).toFixed(3) : "—")}</td>
                    <td>${b.gb_s != null ? Number(b.gb_s).toFixed(1) : "—"}</td>
                    <td>${b.speedup != null ? Number(b.speedup).toFixed(2) + "×" : "—"}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        ` : `<div class="hex-body"><pre>${JSON.stringify(cj, null, 2).slice(0, 1400)}</pre></div>`}
      `;
    }

    mainEl.innerHTML = `
      <div class="${animate ? "view-enter" : ""}">
        <div class="view-head">
          <div>
            <h2><span class="v-num">04</span>QJL Unbiasedness, GPU Import &amp; Caveats</h2>
            <p class="view-lead">Empirical check across <code>N = 2,000</code> independent RHT2 seeds (<code>D = 128</code>) verifying <code>E[qᵀk̂ + QJL(q, r)] = qᵀk</code>, alongside honest scope limits and a 1-click Colab JSON importer.</p>
          </div>
          <div class="view-aside">
            <div>CPU C11: <span class="mono">${(D.cpu_c11_throughput.c11_quantize_rows_per_sec / 1000).toFixed(1)}K tok·h/s</span></div>
            <div class="${state.colabJson ? "c-ok" : "c-ochre"}">${state.colabJson ? "Colab GPU JSON loaded" : "GPU timing pending Colab"}</div>
          </div>
        </div>

        <section class="section">
          <div class="sec-head">
            <div>
              <h3 class="sec-title">Inner-product bias convergence around zero</h3>
              <p class="sec-sub">Systematic error without QJL (rust squares) collapses onto zero error with 1-bit QJL (slate-cobalt dot ± 1 SE).</p>
            </div>
          </div>

          <div class="fig">
            <div class="scroll-hint">Scroll plot horizontally →</div>
            <div class="fig-scroll">
              <svg class="wide-svg" viewBox="0 0 ${W} ${H}" aria-label="QJL bias convergence error-bar plot">
                <text x="${zeroX.toFixed(1)}" y="16" fill="${PAL.ink}" font-family="Inter,sans-serif" font-size="11" font-weight="500" text-anchor="middle">0 error (true FP32 q·k)</text>
                ${xTicks}
                ${plotRows}
              </svg>
            </div>
            <div class="fig-legend">
              <span class="lg-item"><span class="lg-sq" style="border:2px solid ${PAL.rust};background:#FAF9F6"></span>Without QJL (systematic bias)</span>
              <span class="lg-item"><span class="lg-dot" style="background:${PAL.accent}"></span>With 1-bit QJL (mean ± 1 SE over N=2,000 seeds)</span>
            </div>
          </div>

          <div class="scroll-hint">Scroll table horizontally →</div>
          <div class="tbl-scroll">
            <table class="booktabs">
              <thead>
                <tr>
                  <th>Precision</th>
                  <th>True FP32 q·k</th>
                  <th>No-QJL bias</th>
                  <th>QJL mean est.</th>
                  <th>QJL mean bias</th>
                  <th>Std error</th>
                  <th>z-score</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>2-bit + QJL</td>
                  <td>${q2.true_dot.toFixed(4)}</td>
                  <td class="c-rust">${fmtSigned(q2.base_bias_no_qjl, 4)}</td>
                  <td>${q2.qjl_mean_est.toFixed(4)}</td>
                  <td class="c-ok">${fmtSigned(q2.qjl_empirical_bias, 4)}</td>
                  <td>±${q2.qjl_std_error.toFixed(4)}</td>
                  <td>${fmtSigned(q2.z_score, 2)}</td>
                </tr>
                <tr>
                  <td>3-bit + QJL</td>
                  <td>${q3.true_dot.toFixed(4)}</td>
                  <td class="c-rust">${fmtSigned(q3.base_bias_no_qjl, 4)}</td>
                  <td>${q3.qjl_mean_est.toFixed(4)}</td>
                  <td class="c-ok">${fmtSigned(q3.qjl_empirical_bias, 4)}</td>
                  <td>±${q3.qjl_std_error.toFixed(4)}</td>
                  <td>${fmtSigned(q3.z_score, 2)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="section">
          <div class="sec-head">
            <div>
              <h3 class="sec-title">Colab GPU benchmark results</h3>
              <p class="sec-sub">Import the exported JSON once you run the notebook on T4, L4, or A100.</p>
            </div>
            <div>
              <label class="btn-outline" for="colab-file">Import Colab JSON</label>
              <input id="colab-file" type="file" accept=".json" style="display:none">
            </div>
          </div>
          ${gpuHtml}
        </section>

        <section class="section">
          <div class="sec-head">
            <div>
              <h3 class="sec-title">Engineering caveats &amp; scope limits</h3>
              <p class="sec-sub">Reported plainly without inflated comparisons.</p>
            </div>
          </div>
          <div class="caveat-grid">
            <div class="caveat">
              <div class="caveat-num">01</div>
              <div><strong>Synthetic KV distribution on CPU.</strong> Quality metrics above come from a synthetic heavy-tailed channel-outlier + RoPE distribution (kurtosis 52.88). Real HuggingFace model KV states (Llama-3 / Qwen2.5) must be verified on Colab.</div>
            </div>
            <div class="caveat">
              <div class="caveat-num">02</div>
              <div><strong>GPU timings strictly pending hardware.</strong> CUDA kernels in <code>csrc/hadaqjl_kv.cu</code> mirror the C11 reference, but live <code>nvcc -Xptxas=-v</code> register pressure, cold-HBM 64 MB L2-flushed latency, and speedup vs FlashAttention/SDPA await Colab execution.</div>
            </div>
            <div class="caveat">
              <div class="caveat-num">03</div>
              <div><strong>Decode-only &amp; power-of-2 head dims.</strong> Built for bandwidth-bound autoregressive decode (<code>S_q = 1</code>, <code>D ∈ {64, 128}</code>) so the warp-shuffle FWHT stays completely inside registers with zero shared-memory bank conflicts.</div>
            </div>
            <div class="caveat">
              <div class="caveat-num">04</div>
              <div><strong>Single-token QJL variance.</strong> QJL eliminates systematic inner-product bias in expectation across seeds and heads; individual token dot products still carry unbiased variance proportional to residual L2 norm.</div>
            </div>
          </div>
        </section>
      </div>
    `;

    document.getElementById("colab-file").addEventListener("change", async e => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      try {
        const txt = await f.text();
        state.colabJson = JSON.parse(txt);
        state.colabFileName = f.name;
        topGpuEl.innerHTML = `<span class="dot dot-ok"></span>Colab JSON loaded`;
        renderQjl(false);
      } catch (err) {
        alert("Failed to parse JSON: " + err.message);
      }
    });
  }

  function render(animate = false) {
    renderNav();
    if (state.view === "outliers") renderOutliers(animate);
    else if (state.view === "budget") renderBudget(animate);
    else if (state.view === "quality") renderQuality(animate);
    else renderQjl(animate);
  }

  window.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    const map = { "1": "outliers", "2": "budget", "3": "quality", "4": "qjl" };
    if (map[e.key] && state.view !== map[e.key]) {
      state.view = map[e.key];
      hideTooltip();
      render(true);
    }
  });

  render(false);
})();
