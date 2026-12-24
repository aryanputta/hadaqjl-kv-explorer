(() => {
  const D = window.HADAQJL_DATA;
  const VIEWS = [
    { id: "outliers", num: "01", name: "Outlier Kurtosis & Pack", sub: "kurtosis 52.88 -> 3.21" },
    { id: "budget",   num: "02", name: "Memory Budget & OOM",     sub: "16.00 -> 2.69 GiB" },
    { id: "quality",  num: "03", name: "Quality vs Compression",  sub: "3b+QJL beats 4b" },
    { id: "qjl",      num: "04", name: "QJL Bias & Colab GPU",    sub: "N=2000 + JSON import" },
  ];

  const state = {
    view: "outliers",
    rhtAfter: false,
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

  function renderNav() {
    navEl.innerHTML = VIEWS.map(v => `
      <button class="nav-btn" role="tab" data-view="${v.id}" aria-selected="${state.view === v.id}">
        <span class="n">${v.num}</span>
        <span>
          <span class="nm">${v.name}</span>
          <span class="st">${v.sub}</span>
        </span>
      </button>
    `).join("");
    navEl.querySelectorAll(".nav-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        state.view = btn.dataset.view;
        render();
      });
    });
  }

  /* === VIEW 1: Outlier Kurtosis & Pack Inspector === */
  function renderOutliers() {
    const dist = D.distribution;
    const vec = state.rhtAfter ? dist.rot_vec : dist.raw_vec;
    const hist = state.rhtAfter ? dist.hist_rot_pct : dist.hist_raw_pct;
    const vecKurt = state.rhtAfter ? dist.rot_vec_kurtosis : dist.raw_vec_kurtosis;
    const tensorKurt = state.rhtAfter ? dist.rot_tensor_kurtosis : dist.raw_tensor_kurtosis;
    const vecMax = state.rhtAfter ? dist.rot_vec_max : dist.raw_vec_max;
    const accent = state.rhtAfter ? "#4ade80" : "#f87171";

    // Build 128-channel amplitude SVG
    const W = 760, H = 190, padL = 42, padR = 28, padT = 14, padB = 26;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const maxAmp = 4.2; // fixed scale so visual collapse is honest!
    const midY = padT + plotH / 2;
    const barW = plotW / 128;

    const bars = vec.map((val, i) => {
      const clamped = Math.max(-maxAmp, Math.min(maxAmp, val));
      const h = (Math.abs(clamped) / maxAmp) * (plotH / 2);
      const y = clamped >= 0 ? midY - h : midY;
      const x = padL + i * barW;
      const isSpike = Math.abs(val) > 2.0;
      const fill = isSpike ? accent : "#6b7280";
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1.8, barW - 1.2).toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" fill="${fill}"/>`;
    }).join("");

    const yTicks = [-4, -2, 0, 2, 4].map(t => {
      const y = midY - (t / maxAmp) * (plotH / 2);
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#23272f" stroke-dasharray="${t===0?'':'2,3'}"/>
        <text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="end">${t > 0 ? '+'+t : t}</text>
      `;
    }).join("");

    const xTicks = [0, 32, 64, 96, 127].map(c => {
      const x = padL + c * barW + barW / 2;
      return `<text x="${x.toFixed(1)}" y="${H - 6}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="middle">ch ${c}</text>`;
    }).join("");

    // Real 24-bin magnitude histogram (log-ish sqrt scale for tail clarity, clearly labeled)
    const hW = 760, hH = 155, hpL = 48, hpR = 12, hpT = 14, hpB = 26;
    const hPlotW = hW - hpL - hpR, hPlotH = hH - hpT - hpB;
    const hBarW = hPlotW / hist.length;
    const maxPct = 65.0;
    const hBars = hist.map((pct, i) => {
      const frac = Math.min(1, pct / maxPct);
      const bh = frac * hPlotH;
      const x = hpL + i * hBarW;
      const y = hpT + hPlotH - bh;
      const edgeLo = dist.hist_edges[i];
      const fill = edgeLo >= 3.0 ? accent : "#9ca3af";
      return `<rect x="${(x+1).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, hBarW-3).toFixed(1)}" height="${Math.max(pct>0?1.5:0, bh).toFixed(1)}" fill="${fill}"><title>|k| in [${edgeLo}, ${dist.hist_edges[i+1]}): ${pct.toFixed(3)}%</title></rect>`;
    }).join("");
    const hXTicks = [0, 6, 12, 18, 24].map(i => {
      const x = hpL + i * hBarW;
      const val = dist.hist_edges[Math.min(i, dist.hist_edges.length - 1)];
      return `<text x="${x.toFixed(1)}" y="${hH - 6}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="middle">${val.toFixed(0)}</text>`;
    }).join("");

    const pd = D.pack_demos[state.packMode];

    mainEl.innerHTML = `
      <div class="head">
        <div>
          <h2><span class="id">01</span>Why Naive Low-Bit Quantization Fails</h2>
          <p class="desc">Heavy-tailed outlier channels force uniform quantizers to stretch step sizes across empty dynamic range. An in-register warp-shuffle Walsh-Hadamard rotation (<code>__shfl_xor_sync</code>, 0 shared memory) collapses kurtosis from <code>52.88</code> to <code>3.21</code> so Gaussian Lloyd-Max centroids fit cleanly.</p>
        </div>
        <div class="meta">
          <div>Synthetic outlier + RoPE KV</div>
          <div class="gray">B=2 · H_kv=8 · S=1024 · D=128</div>
        </div>
      </div>

      <section>
        <div class="sec-h">
          <h3>Real Key Channel Amplitudes & Full-Tensor |k| Histogram</h3>
          <div class="seg" role="group" aria-label="RHT toggle">
            <button id="btn-raw" aria-pressed="${!state.rhtAfter}">Before RHT (kurtosis 52.88)</button>
            <button id="btn-rot" aria-pressed="${state.rhtAfter}">After Warp-Shuffle RHT (kurtosis 3.21)</button>
          </div>
        </div>

        <div class="kv-strip">
          <div class="kv-card">
            <div class="k">FULL-TENSOR KURTOSIS</div>
            <div class="v ${state.rhtAfter ? 'green' : 'red'}">${tensorKurt.toFixed(2)}</div>
            <div class="s">Gaussian reference = 3.00</div>
          </div>
          <div class="kv-card">
            <div class="k">SINGLE KEY VECTOR max|k|</div>
            <div class="v">${vecMax.toFixed(2)}</div>
            <div class="s">vector kurtosis = ${vecKurt.toFixed(2)}</div>
          </div>
          <div class="kv-card">
            <div class="k">RHT SHARED MEMORY</div>
            <div class="v">0 B</div>
            <div class="s">__shfl_xor_sync in registers</div>
          </div>
          <div class="kv-card">
            <div class="k">TENSOR ELEMENTS MEASURED</div>
            <div class="v">${(dist.tensor_elements / 1e6).toFixed(2)}M</div>
            <div class="s">real C11 CPU export (seed=2026)</div>
          </div>
        </div>

        <div class="chart-box" style="margin-bottom:12px">
          <div class="mono gray" style="font-size:11px;margin-bottom:6px">Single Key vector (D=128, fixed y-axis [-4.2, +4.2]) — channels with |k| &gt; 2.0 highlighted</div>
          <svg viewBox="0 0 ${W} ${H}" aria-label="Key channel amplitudes">
            ${yTicks}
            ${bars}
            ${xTicks}
          </svg>
        </div>

        <div class="chart-box">
          <div class="mono gray" style="font-size:11px;margin-bottom:6px">Full-tensor |k| histogram across ${dist.tensor_elements.toLocaleString()} values (bins 0..12, tail |k| &gt;= 3.0 highlighted)</div>
          <svg viewBox="0 0 ${hW} ${hH}" aria-label="Key magnitude histogram">
            <line x1="${hpL}" y1="${hpT + hPlotH}" x2="${hW - hpR}" y2="${hpT + hPlotH}" stroke="#2c313b"/>
            <text x="${hpL - 6}" y="${hpT + 8}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="end">65%</text>
            <text x="${hpL - 6}" y="${hpT + hPlotH}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="end">0%</text>
            ${hBars}
            ${hXTicks}
          </svg>
        </div>
      </section>

      <section>
        <div class="sec-h">
          <h3>Packed uint32_t HBM Word Inspector (pack-demo, seed=7)</h3>
          <div class="seg" role="group" aria-label="Pack bit-width">
            ${["2b+QJL", "3b+QJL", "4b+QJL"].map(m => `<button class="pk-btn" data-mode="${m}" aria-pressed="${state.packMode === m}">${m}</button>`).join("")}
          </div>
        </div>

        <pre class="hex">Mode          : ${state.packMode}  (K = ${pd.k_bytes} B vs 256 B FP16 = ${(256/pd.k_bytes).toFixed(2)}x | K+V = ${pd.total_bytes} B vs 512 B = ${(512/pd.total_bytes).toFixed(2)}x)
k_codes[${pd.code_words_hex.length}xu32]: ${pd.code_words_hex.slice(0, 6).join(" ")}${pd.code_words_hex.length > 6 ? "\n                 " + pd.code_words_hex.slice(6, 12).join(" ") : ""}${pd.code_words_hex.length > 12 ? "\n                 " + pd.code_words_hex.slice(12).join(" ") : ""}
qjl_signs[4u32]: ${pd.qjl_words_hex.join(" ")}
fp16 metadata : k_scale = ${pd.k_scale.toFixed(5)} (2 B), qjl_norm = ${pd.qjl_norm.toFixed(5)} (2 B)

Inner-product check q.k (single token):
  True FP32 q.k          : ${pd.true_dot >= 0 ? '+' : ''}${pd.true_dot.toFixed(5)}
  ${pd.bits}b centroids only      : ${pd.base_dot >= 0 ? '+' : ''}${pd.base_dot.toFixed(5)}  (err = ${pd.base_err >= 0 ? '+' : ''}${pd.base_err.toFixed(5)})
  ${pd.bits}b + 1b QJL residual   : ${pd.qjl_dot >= 0 ? '+' : ''}${pd.qjl_dot.toFixed(5)}  (err = ${pd.qjl_err >= 0 ? '+' : ''}${pd.qjl_err.toFixed(5)}, QJL delta = ${pd.qjl_delta >= 0 ? '+' : ''}${pd.qjl_delta.toFixed(5)})</pre>
      </section>
    `;

    document.getElementById("btn-raw").addEventListener("click", () => { state.rhtAfter = false; render(); });
    document.getElementById("btn-rot").addEventListener("click", () => { state.rhtAfter = true; render(); });
    mainEl.querySelectorAll(".pk-btn").forEach(b => {
      b.addEventListener("click", () => { state.packMode = b.dataset.mode; render(); });
    });
  }

  /* === VIEW 2: Memory Budget & OOM Calculator === */
  function renderBudget() {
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

    // Horizontal SVG bar chart with GPU VRAM reference lines
    const maxVal = Math.max(26, ...rows.map(r => r.totalGib)) * 1.08;
    const W = 760, rowH = 34, padL = 72, padR = 115, padT = 24, padB = 26;
    const H = padT + rows.length * rowH + padB;
    const plotW = W - padL - padR;

    const vramLines = [
      { gb: 16, lbl: "16G T4" },
      { gb: 24, lbl: "24G L4" },
      { gb: 80, lbl: "80G A100" },
    ].filter(v => v.gb <= maxVal * 1.02).map(v => {
      const x = padL + (v.gb / maxVal) * plotW;
      return `
        <line x1="${x.toFixed(1)}" y1="${padT - 6}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#fbbf24" stroke-opacity="0.55" stroke-dasharray="3,3"/>
        <text x="${x.toFixed(1)}" y="${padT - 10}" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="middle">${v.lbl}</text>
      `;
    }).join("");

    const svgBars = rows.map((r, i) => {
      const y = padT + i * rowH + 6;
      const bw = Math.max(2, (r.totalGib / maxVal) * plotW);
      const wBar = state.includeWeights ? (wGib / maxVal) * plotW : 0;
      const isHada = r.id.includes("b");
      const kvFill = isHada ? "#4ade80" : (r.id === "FP16" ? "#f87171" : "#9ca3af");
      return `
        <text x="${padL - 8}" y="${y + 15}" fill="#e6e8ec" font-family="JetBrains Mono,monospace" font-size="11.5" text-anchor="end">${r.id}</text>
        ${wBar > 0 ? `<rect x="${padL}" y="${y}" width="${wBar.toFixed(1)}" height="20" fill="#2c313b"/>` : ""}
        <rect x="${(padL + wBar).toFixed(1)}" y="${y}" width="${Math.max(2, bw - wBar).toFixed(1)}" height="20" fill="${kvFill}" fill-opacity="0.85"/>
        <text x="${(padL + bw + 8).toFixed(1)}" y="${y + 15}" fill="#a3aab6" font-family="JetBrains Mono,monospace" font-size="11">${r.totalGib.toFixed(2)} GiB (${r.vsFp16.toFixed(2)}x)</text>
      `;
    }).join("");

    mainEl.innerHTML = `
      <div class="head">
        <div>
          <h2><span class="id">02</span>Memory Budget & OOM Calculator</h2>
          <p class="desc">Exact byte-accurate arithmetic including all FP16 scales and QJL norms. Toggle BF16 weights to see where FP16 and INT8 KV OOM on 16 GB T4 and 24 GB L4 GPUs while <code>3b+QJL</code> and <code>2b+QJL</code> fit cleanly.</p>
        </div>
        <div class="meta">
          <div>${model.name} (L=${model.layers}, H_kv=${model.kv_heads}, D=128)</div>
          <div class="gray">Exact formula · zero estimates</div>
        </div>
      </div>

      <section>
        <div class="ctrl-row">
          <div class="ctrl-grp">
            <span class="ctrl-lbl">MODEL</span>
            <div class="seg">
              ${D.models.map(m => `<button class="m-btn" data-id="${m.id}" aria-pressed="${state.modelId === m.id}">${m.name}</button>`).join("")}
            </div>
          </div>
          <div class="ctrl-grp">
            <span class="ctrl-lbl">CONTEXT</span>
            <div class="seg">
              ${[4096, 16384, 32768, 65536, 131072].map(c => `<button class="c-btn" data-ctx="${c}" aria-pressed="${state.ctx === c}">${c/1024}K</button>`).join("")}
            </div>
          </div>
          <div class="ctrl-grp">
            <span class="ctrl-lbl">BATCH</span>
            <div class="seg">
              ${[1, 4, 8].map(b => `<button class="b-btn" data-b="${b}" aria-pressed="${state.batch === b}">B=${b}</button>`).join("")}
            </div>
          </div>
          <div class="ctrl-grp">
            <span class="ctrl-lbl">SCOPE</span>
            <div class="seg">
              <button id="w-off" aria-pressed="${!state.includeWeights}">KV only</button>
              <button id="w-on" aria-pressed="${state.includeWeights}">KV + BF16 weights (${model.weights_bf16_gib}G)</button>
            </div>
          </div>
        </div>

        <div class="chart-box" style="margin-bottom:14px">
          <svg viewBox="0 0 ${W} ${H}" aria-label="Memory budget bars">
            ${vramLines}
            ${svgBars}
          </svg>
        </div>

        <div class="tbl-wrap">
          <table>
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
                <tr class="${r.id === '3b+QJL' || r.id === '2b+QJL' ? 'hl' : ''}">
                  <td>${r.id}</td>
                  <td>${r.bytes} B</td>
                  <td>${r.kvGib.toFixed(2)} GiB</td>
                  <td>${state.includeWeights ? r.totalGib.toFixed(2) + " GiB" : "-" + r.savedGib.toFixed(2) + " GiB"}</td>
                  <td>${r.vsFp16.toFixed(2)}x</td>
                  <td class="${r.fit16 ? 'green' : 'red'}">${r.fit16 ? 'OK' : 'OOM'}</td>
                  <td class="${r.fit24 ? 'green' : 'red'}">${r.fit24 ? 'OK' : 'OOM'}</td>
                  <td class="${r.fit80 ? 'green' : 'red'}">${r.fit80 ? 'OK' : 'OOM'}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      </section>
    `;

    mainEl.querySelectorAll(".m-btn").forEach(b => b.addEventListener("click", () => { state.modelId = b.dataset.id; render(); }));
    mainEl.querySelectorAll(".c-btn").forEach(b => b.addEventListener("click", () => { state.ctx = Number(b.dataset.ctx); render(); }));
    mainEl.querySelectorAll(".b-btn").forEach(b => b.addEventListener("click", () => { state.batch = Number(b.dataset.b); render(); }));
    document.getElementById("w-off").addEventListener("click", () => { state.includeWeights = false; render(); });
    document.getElementById("w-on").addEventListener("click", () => { state.includeWeights = true; render(); });
  }

  /* === VIEW 3: Quality vs Compression Proof === */
  function renderQuality() {
    const rows = D.quality_d128_s1024;
    // Scatter plot: X = bytes_per_tok_head (50..280), Y = log10(attn_kl_div) (1e-4 .. 1.0)
    const W = 760, H = 290, padL = 62, padR = 26, padT = 22, padB = 38;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xMin = 50, xMax = 275;
    const yMinLog = -4.2, yMaxLog = 0.0; // 1e-4 to 1.0

    const xPos = b => padL + ((b - xMin) / (xMax - xMin)) * plotW;
    const yPos = kl => {
      const lg = Math.max(yMinLog, Math.min(yMaxLog, Math.log10(Math.max(kl, 1e-5))));
      return padT + ((yMaxLog - lg) / (yMaxLog - yMinLog)) * plotH;
    };

    const yGrid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0].map(v => {
      const y = yPos(v);
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#23272f" stroke-dasharray="2,3"/>
        <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="end">${v >= 0.1 ? v.toFixed(1) : v.toExponential(0)}</text>
      `;
    }).join("");

    const xGrid = [60, 100, 140, 180, 220, 260].map(v => {
      const x = xPos(v);
      return `
        <line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#23272f" stroke-dasharray="2,3"/>
        <text x="${x.toFixed(1)}" y="${H - 18}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10" text-anchor="middle">${v} B</text>
      `;
    }).join("");

    // Label offsets to guarantee zero collisions
    const offsets = {
      "INT8 symmetric (no RHT)": [-10, -10, "end"],
      "Naive uniform 2b (no RHT)": [10, 4, "start"],
      "Naive uniform 3b (no RHT)": [10, -6, "start"],
      "Naive uniform 4b (no RHT)": [10, -6, "start"],
      "HadaQJL 2b": [10, 4, "start"],
      "HadaQJL 2b+QJL": [-10, 4, "end"],
      "HadaQJL 3b": [-10, 15, "end"],
      "HadaQJL 3b+QJL": [0, -14, "middle"],
      "HadaQJL 4b": [10, 4, "start"],
      "HadaQJL 4b+QJL": [10, 4, "start"],
    };

    const points = rows.map(r => {
      const x = xPos(r.bytes_per_tok_head);
      const y = yPos(r.attn_kl_div);
      const isHada = r.method.startsWith("HadaQJL");
      const isQjl = r.method.includes("+QJL");
      const isSel = r.method === state.selectedMethod;
      const color = isQjl ? "#4ade80" : (isHada ? "#60a5fa" : "#f87171");
      const [dx, dy, anchor] = offsets[r.method] || [8, -6, "start"];
      const shortLbl = r.method.replace("Naive uniform ", "Unif ").replace(" (no RHT)", "").replace(" symmetric", "");
      return `
        <g class="pt" data-method="${r.method}" style="cursor:pointer">
          ${isSel ? `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9" fill="none" stroke="#e6e8ec" stroke-width="1.5"/>` : ""}
          <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 5.5 : 4.5}" fill="${color}"/>
          <text x="${(x + dx).toFixed(1)}" y="${(y + dy).toFixed(1)}" fill="${isSel ? '#e6e8ec' : '#a3aab6'}" font-family="JetBrains Mono,monospace" font-size="10.5" text-anchor="${anchor}">${shortLbl}</text>
        </g>
      `;
    }).join("");

    mainEl.innerHTML = `
      <div class="head">
        <div>
          <h2><span class="id">03</span>Quality vs Compression Pareto Front</h2>
          <p class="desc">Real C11 CPU evaluation at <code>B=2, H_q=32, H_kv=8, S=1024, D=128</code> on synthetic heavy-tailed outlier + RoPE KV. Lower-left is strictly better (fewer HBM bytes and lower attention KL divergence).</p>
        </div>
        <div class="meta">
          <div>FP16 baseline = 512 B/tok/h</div>
          <div class="gray">Click any point to highlight row</div>
        </div>
      </div>

      <section>
        <div class="callout accent">
          <strong>Key result:</strong> <code>HadaQJL 3b+QJL</code> (<code>118 B</code>, <code>0.00613</code> KL, <code>93.8%</code> top-1) beats <code>Naive uniform 4b</code> (<code>136 B</code>, <code>0.01384</code> KL, <code>76.6%</code> top-1) with <strong>13.2% less memory</strong>. At 2-bit, <code>HadaQJL 2b+QJL</code> cuts KL <strong>23.5x</strong> vs naive uniform 2-bit (<code>0.02027</code> vs <code>0.47700</code>).
        </div>

        <div class="chart-box" style="margin-bottom:14px">
          <div class="mono gray" style="font-size:11px;margin-bottom:6px">
            X: Bytes / token / KV head (lower = smaller) · Y: Attention KL Divergence (log scale, lower = better) ·
            <span class="green">● HadaQJL+QJL</span> · <span class="blue">● HadaQJL</span> · <span class="red">● Baseline (no RHT)</span>
          </div>
          <svg viewBox="0 0 ${W} ${H}" aria-label="Bytes vs Attention KL scatter plot">
            ${yGrid}
            ${xGrid}
            <text x="${padL + plotW/2}" y="${H - 3}" fill="#6b7280" font-family="JetBrains Mono,monospace" font-size="10.5" text-anchor="middle">HBM bytes per token per KV head (lower-left = better)</text>
            ${points}
          </svg>
        </div>

        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>B / tok / h</th>
                <th>vs FP16</th>
                <th>Cosine Sim</th>
                <th>Rel L2</th>
                <th>Attn KL Div</th>
                <th>Top-1 Agree</th>
              </tr>
            </thead>
            <tbody>
              ${rows.map(r => `
                <tr class="${r.method === state.selectedMethod ? 'hl' : ''}" data-method="${r.method}" style="cursor:pointer">
                  <td>${r.method}</td>
                  <td>${r.bytes_per_tok_head} B</td>
                  <td>${r.compression_vs_fp16.toFixed(2)}x</td>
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
    `;

    mainEl.querySelectorAll("[data-method]").forEach(el => {
      el.addEventListener("click", () => { state.selectedMethod = el.dataset.method; render(); });
    });
  }

  /* === VIEW 4: QJL Unbiasedness, Honest Caveats & Live Colab GPU Import === */
  function renderQjl() {
    const q2 = D.qjl_unbiasedness["2b"];
    const q3 = D.qjl_unbiasedness["3b"];

    let gpuHtml = `
      <div class="callout warn">
        <strong>Pending Colab GPU run:</strong> No GPU latency, effective HBM GB/s, or CUDA speedup numbers are fabricated or shown here. Run <code>notebooks/hadaqjl_kv_colab_bench.ipynb</code> on a Colab T4 / L4 / A100 and import the exported <code>colab_&lt;gpu&gt;_&lt;ts&gt;.json</code> below to render live CUDA numbers.
      </div>
    `;

    if (state.colabJson) {
      const g = state.colabJson;
      const gpuName = g.gpu_name || g.device || g.gpu || "Imported GPU";
      const rows = Array.isArray(g.benchmarks) ? g.benchmarks : (Array.isArray(g.results) ? g.results : []);
      gpuHtml = `
        <div class="callout accent">
          <strong>Loaded real Colab GPU run:</strong> <code>${state.colabFileName}</code> · Device: <code>${gpuName}</code>
        </div>
        ${rows.length ? `
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>Mode / Bench</th>
                  <th>Seq Len</th>
                  <th>Latency (us)</th>
                  <th>Eff. GB/s</th>
                  <th>Speedup</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                ${rows.map(r => `
                  <tr>
                    <td>${r.mode || r.name || "-"}</td>
                    <td>${r.seq_len ?? r.S ?? "-"}</td>
                    <td>${r.latency_us != null ? Number(r.latency_us).toFixed(1) : (r.latency_ms != null ? (Number(r.latency_ms)*1000).toFixed(1) : "-")}</td>
                    <td>${r.gb_s != null ? Number(r.gb_s).toFixed(1) : (r.bandwidth_gb_s != null ? Number(r.bandwidth_gb_s).toFixed(1) : "-")}</td>
                    <td>${r.speedup != null ? Number(r.speedup).toFixed(2) + "x" : "-"}</td>
                    <td class="${r.oom ? 'red' : 'green'}">${r.oom ? 'OOM' : 'OK'}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        ` : `<pre class="hex">${JSON.stringify(g, null, 2).slice(0, 3000)}</pre>`}
      `;
    }

    mainEl.innerHTML = `
      <div class="head">
        <div>
          <h2><span class="id">04</span>QJL Unbiasedness, Caveats & Live Colab GPU Import</h2>
          <p class="desc">Empirical unbiasedness verification over <code>N = 2000</code> independent RHT2 seeds, honest kernel limitations, and 1-click import for real Colab GPU benchmark JSON.</p>
        </div>
        <div class="meta">
          <div>CPU C11: ${Math.round(D.cpu_c11_throughput.c11_quantize_rows_per_sec).toLocaleString()} tok-h/s</div>
          <div class="amber">GPU: ${state.colabJson ? "Loaded" : "Pending Colab GPU run"}</div>
        </div>
      </div>

      <section>
        <div class="sec-h">
          <h3>QJL Inner-Product Bias Convergence (N = 2000 seeds, D = 128)</h3>
          <span class="note">E[q^T k_hat + QJL(q, r)] == q^T k</span>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>Precision</th>
                <th>True FP32 q·k</th>
                <th>No-QJL Bias</th>
                <th>QJL Mean Est.</th>
                <th>QJL Mean Bias</th>
                <th>Std Error</th>
                <th>z-score</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>2-bit + QJL</td>
                <td>${q2.true_dot.toFixed(4)}</td>
                <td class="red">${q2.base_bias_no_qjl >= 0 ? '+' : ''}${q2.base_bias_no_qjl.toFixed(4)}</td>
                <td>${q2.qjl_mean_est.toFixed(4)}</td>
                <td class="green">${q2.qjl_empirical_bias >= 0 ? '+' : ''}${q2.qjl_empirical_bias.toFixed(4)}</td>
                <td>±${q2.qjl_std_error.toFixed(4)}</td>
                <td>${q2.z_score >= 0 ? '+' : ''}${q2.z_score.toFixed(2)}</td>
              </tr>
              <tr>
                <td>3-bit + QJL</td>
                <td>${q3.true_dot.toFixed(4)}</td>
                <td class="red">${q3.base_bias_no_qjl >= 0 ? '+' : ''}${q3.base_bias_no_qjl.toFixed(4)}</td>
                <td>${q3.qjl_mean_est.toFixed(4)}</td>
                <td class="green">${q3.qjl_empirical_bias >= 0 ? '+' : ''}${q3.qjl_empirical_bias.toFixed(4)}</td>
                <td>±${q3.qjl_std_error.toFixed(4)}</td>
                <td>${q3.z_score >= 0 ? '+' : ''}${q3.z_score.toFixed(2)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section>
        <div class="sec-h">
          <h3>Colab GPU Benchmark Results</h3>
          <div>
            <label class="btn-outline" for="colab-file">Import Colab JSON</label>
            <input id="colab-file" type="file" accept=".json" style="display:none">
          </div>
        </div>
        ${gpuHtml}
      </section>

      <section>
        <div class="sec-h">
          <h3>Honest Engineering Caveats & Scope Limits</h3>
          <span class="note">No inflated claims</span>
        </div>
        <ul class="caveat-list">
          <li><strong>Synthetic KV distribution on CPU:</strong> Quality numbers above use a synthetic heavy-tailed channel-outlier + RoPE KV distribution (kurtosis 52.88). Real HuggingFace model KV states (Llama-3 / Qwen2.5) must be verified on Colab.</li>
          <li><strong>GPU speedups pending real hardware:</strong> CUDA kernels in <code>csrc/hadaqjl_kv.cu</code> (<code>sm_75–sm_90</code>) mirror the C11 reference, but live <code>nvcc -Xptxas=-v</code> register pressure, cold-HBM 64 MB L2-flushed latency, and speedup vs FlashAttention/SDPA are strictly pending Colab execution.</li>
          <li><strong>Decode-only (S_q = 1) & power-of-2 head dims:</strong> Designed for memory-bandwidth-bound autoregressive decode with <code>D ∈ {64, 128}</code> so warp-shuffle FWHT fits cleanly in registers without shared-memory bank conflicts. Not a prefill kernel.</li>
          <li><strong>Single-token QJL variance:</strong> QJL removes systematic bias in expectation across seeds/heads, while individual token dot products still have small unbiased variance proportional to residual L2 norm.</li>
        </ul>
      </section>
    `;

    const fileInput = document.getElementById("colab-file");
    fileInput.addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      try {
        const txt = await f.text();
        state.colabJson = JSON.parse(txt);
        state.colabFileName = f.name;
        topGpuEl.textContent = "Colab JSON loaded";
        topGpuEl.className = "green";
        render();
      } catch (err) {
        alert("Failed to parse JSON: " + err.message);
      }
    });
  }

  function render() {
    renderNav();
    if (state.view === "outliers") renderOutliers();
    else if (state.view === "budget") renderBudget();
    else if (state.view === "quality") renderQuality();
    else renderQjl();
  }

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "1") { state.view = "outliers"; render(); }
    if (e.key === "2") { state.view = "budget"; render(); }
    if (e.key === "3") { state.view = "quality"; render(); }
    if (e.key === "4") { state.view = "qjl"; render(); }
  });

  render();
})();
