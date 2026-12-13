/* SENECA Live Portal (Interactive Charts, Live Fleet, Model Evolution, 15s Auto-Refresh) */
(function () {
  const API_BASE = window.SENECA_API_BASE || "";

  const PREVIEW_OVERVIEW = {
    run_id: "seneca-v4-poc",
    title: "SENECA LoopedLM v4 · 450M",
    arch: "looped_v4_450m",
    current_round: 14,
    global_tokens: 385_024_000,
    target_tokens: 25_000_000_000,
    progress_pct: 1.54,
    latest_val_ppl: 90.26,
    active_gpus: 4,
    community_tok_per_sec: 46_200,
    total_contributors: 1,
    round_quorum: 4,
    pending_submissions: 2,
    accepted_submissions: 47,
    quarantined_submissions: 0,
  };

  const PREVIEW_ROUNDS = Array.from({ length: 14 }, (_, i) => {
    const r = i + 1;
    const ppl = +(2080 * Math.pow(0.76, r - 1) + 45).toFixed(2);
    return {
      round: r,
      global_tokens: r * 27_500_000,
      mean_inner_loss: +(Math.log(ppl) + 0.15).toFixed(3),
      val_ppl_after: ppl,
      accepted_count: 4,
      quarantined_count: 0,
      bisection_triggered: false,
      community_tok_per_sec: 46000,
      created_at: new Date(Date.now() - (14 - r) * 12 * 60000).toISOString(),
    };
  });

  const PREVIEW_LEADERBOARD = [
    { handle: "DrLuc", provider: "github", rank: "Sentinel", trust_score: 100.0, rounds_accepted: 47, total_tokens: 385_024_000 },
  ];

  const chartPrefs = {
    scale: "log",     // log | lin
    xaxis: "tokens",  // tokens | round
    range: "all",     // all | skip1 | last25
    ema: true,
  };

  let lastData = null;
  let selectedSampleRound = null;
  let selectedRunId = new URLSearchParams(window.location.search).get("run") || null;
  let allRunsCache = [];

  const ARCH_LABELS = {
    looped_v4_450m: "LOOPED_V4_450M · 1–5× ADAPTIVE LOOPS (22–78L)",
    seneca_x_e0_dense: "SENECA-X E0 · 139.6M 16L DENSE 4K BASELINE",
    seneca_x_e1_looped: "SENECA-X E1 · 89.3M LOOPED 3× UNIFORM (2+4×3+2 = 16L)",
    seneca_x_e2_mor: "SENECA-X E2 · 89.3M PER-TOKEN MoR (1–4× ADAPTIVE LOOPS)",
    seneca_x_e3_deltanet: "SENECA-X E3 · 93.5M 3:1 GATED DELTANET + SOFTMAX + MoR",
    seneca_x_e4_engram: "SENECA-X E4 · 127.4M DELTANET + MoR + COMPACT ENGRAM TABLE",
    seneca_x_e5_blockdiff: "SENECA-X E5 · 88.1M LOOPED BLOCK-DIFFUSION (B=16, 4×)",
  };

  function fmtTokens(n) {
    n = Number(n || 0);
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " k";
    return String(Math.round(n));
  }

  function fmtTokensShort(n) {
    n = Number(n || 0);
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(0) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(0) + "k";
    return String(Math.round(n));
  }

  function fmtAge(iso) {
    if (!iso) return "—";
    const t = Date.parse(iso.endsWith("Z") ? iso : iso + "Z");
    if (!isFinite(t)) return "—";
    const sec = Math.max(0, Math.floor((Date.now() - t) / 1000));
    if (sec < 60) return `${sec}s ago`;
    if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
    if (sec < 86400) return `${(sec / 3600).toFixed(1)}h ago`;
    return `${(sec / 86400).toFixed(1)}d ago`;
  }

  function fmtEta(remTokens, tokPerSec) {
    if (!tokPerSec || tokPerSec <= 10 || remTokens <= 0) return "—";
    const hrs = remTokens / (tokPerSec * 3600);
    if (hrs < 1) return `${Math.round(hrs * 60)} min`;
    if (hrs < 48) return `${hrs.toFixed(1)} h`;
    return `${(hrs / 24).toFixed(1)} days`;
  }

  function rankClass(rank) {
    const r = String(rank || "").toLowerCase();
    if (r.includes("sentinel")) return "gold";
    if (r.includes("core")) return "ok";
    if (r.includes("verified")) return "cyan";
    return "";
  }

  function escHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function filterRounds(rounds) {
    if (!rounds || !rounds.length) return [];
    let out = rounds.slice();
    if (chartPrefs.range === "skip1" && out.length > 2) {
      out = out.filter((r) => r.round > 1);
    } else if (chartPrefs.range === "last25" && out.length > 25) {
      out = out.slice(-25);
    }
    return out;
  }

  function renderCharts(ov, allRounds) {
    const filtered = filterRounds(allRounds);
    const useTok = chartPrefs.xaxis === "tokens";
    const xVal = (r) => (useTok ? (r.global_tokens || r.round * 16e6) : r.round);
    const xFmt = useTok ? fmtTokensShort : (v) => "R" + Math.round(v);

    // Precompute delta % for tooltips
    const prevPplMap = {};
    let prev = null;
    for (const r of allRounds) {
      if (r.val_ppl_after != null) {
        prevPplMap[r.round] = prev != null ? ((r.val_ppl_after - prev) / prev) * 100 : null;
        prev = r.val_ppl_after;
      }
    }

    const pplPts = filtered
      .filter((r) => r.val_ppl_after != null && r.val_ppl_after > 0)
      .map((r) => ({ x: xVal(r), y: r.val_ppl_after, meta: r }));
    const lossPts = filtered
      .filter((r) => r.mean_inner_loss != null && r.mean_inner_loss > 0)
      .map((r) => ({ x: xVal(r), y: r.mean_inner_loss, meta: r }));
    const tpsPts = filtered
      .filter((r) => (r.community_tok_per_sec || 0) > 0)
      .map((r) => ({ x: xVal(r), y: r.community_tok_per_sec, meta: r }));

    const metaRange = document.getElementById("metaPplRange");
    if (metaRange) {
      metaRange.textContent = `${chartPrefs.scale === "log" ? "log" : "linear"} · ${useTok ? "tokens" : "rounds"} · hover for details`;
    }

    const mkTip = (p, metricLabel, metricVal) => {
      const r = p.meta || {};
      const dp = prevPplMap[r.round];
      const dpStr = dp != null ? ` (<span style="color:${dp <= 0 ? "#34d399" : "#f87171"}">${dp > 0 ? "+" : ""}${dp.toFixed(1)}%</span>)` : "";
      return (
        `<strong>Round #${r.round ?? "?"}</strong> <span class="muted">· ${fmtAge(r.created_at)}</span><br>` +
        `Tokens: ${fmtTokens(r.global_tokens || 0)}<br>` +
        `${metricLabel}: <strong>${metricVal}</strong>${metricLabel === "Val-PPL" ? dpStr : ""}<br>` +
        `<span class="muted">Speed: ${Math.round(r.community_tok_per_sec || 0).toLocaleString()} tok/s · OK ${r.accepted_count ?? 0}</span>`
      );
    };

    window.SenecaCharts.drawLineChart(
      document.getElementById("chartPpl"),
      [{ points: pplPts, color: "#34d399" }],
      {
        logScale: chartPrefs.scale === "log",
        showEma: chartPrefs.ema,
        xFormat: xFmt,
        decimals: 1,
        tooltipHtml: (p) => mkTip(p, "Val-PPL", Number(p.y).toFixed(2)),
      }
    );

    window.SenecaCharts.drawLineChart(
      document.getElementById("chartLoss"),
      [{ points: lossPts, color: "#d4af5f" }],
      {
        logScale: false,
        showEma: chartPrefs.ema,
        xFormat: xFmt,
        decimals: 2,
        tooltipHtml: (p) => mkTip(p, "Inner Loss", Number(p.y).toFixed(4)),
      }
    );

    window.SenecaCharts.drawLineChart(
      document.getElementById("chartTps"),
      [{ points: tpsPts, color: "#60a5fa" }],
      {
        logScale: false,
        showEma: chartPrefs.ema,
        xFormat: xFmt,
        yFormat: (v) => (v >= 1000 ? (v / 1000).toFixed(1) + "k" : Math.round(v)),
        tooltipHtml: (p) => mkTip(p, "Throughput", `${Math.round(p.y).toLocaleString()} tok/s`),
      }
    );

    // Live ETA meta
    const etaEl = document.getElementById("etaMeta");
    if (etaEl && ov) {
      const liveTps = Number(ov.community_tok_per_sec || 0);
      const curTok = Number(ov.global_tokens || 0);
      const targetTok = Number(ov.target_tokens || 25e9);
      const mTokH = ((liveTps * 3600) / 1e6).toFixed(1);
      const nextMilestone = [1e9, 2.5e9, 5e9, 10e9, 25e9].find((m) => m > curTok) || targetTok;
      etaEl.textContent =
        liveTps > 10
          ? `${mTokH}M tok/h · ETA to ${fmtTokensShort(nextMilestone)}: ${fmtEta(nextMilestone - curTok, liveTps)} · Full ${fmtTokensShort(targetTok)}: ${fmtEta(targetTok - curTok, liveTps)}`
          : "Waiting for active cluster throughput …";
    }
  }

  function renderFleet(fleetData) {
    const chips = document.getElementById("fleetChips");
    if (!chips) return;
    const list = (fleetData && fleetData.fleet) || [];
    if (!list.length) {
      chips.innerHTML = `<span class="muted" style="font-size:12px">No active GPUs in the last 20 minutes — join with <code>seneca-node join --anon</code></span>`;
      return;
    }
    chips.innerHTML = list
      .map(
        (g) =>
          `<span class="fleet-chip"><strong>${g.count}×</strong> ${escHtml(g.gpu_name)} <small>${g.vram_gb}GB ${escHtml(g.backend.toUpperCase())} · ${Math.round(g.tok_per_sec).toLocaleString()} tok/s</small></span>`
      )
      .join("");
  }

  function renderSamples(snapshots) {
    const tabsEl = document.getElementById("sampleTabs");
    const gridEl = document.getElementById("sampleGrid");
    const metaEl = document.getElementById("sampleMeta");
    if (!tabsEl || !gridEl) return;

    if (!snapshots || !snapshots.length) {
      tabsEl.innerHTML = "";
      gridEl.innerHTML = `<div class="muted" style="font-size:12.5px">Samples are generated automatically every 5 rounds right after checkpoint publish.</div>`;
      return;
    }

    if (selectedSampleRound == null || !snapshots.some((s) => s.round === selectedSampleRound)) {
      selectedSampleRound = snapshots[0].round;
    }

    tabsEl.innerHTML = snapshots
      .map(
        (s) =>
          `<button class="pill-btn ${s.round === selectedSampleRound ? "active" : ""}" data-sample-round="${s.round}">R#${s.round} · ${fmtTokensShort(s.global_tokens)}${s.val_ppl != null ? ` · PPL ${Number(s.val_ppl).toFixed(1)}` : ""}</button>`
      )
      .join("");

    tabsEl.querySelectorAll("[data-sample-round]").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedSampleRound = Number(btn.dataset.sampleRound);
        renderSamples(snapshots);
      });
    });

    const cur = snapshots.find((s) => s.round === selectedSampleRound) || snapshots[0];
    if (metaEl) {
      metaEl.textContent = `Round #${cur.round} · ${fmtTokens(cur.global_tokens)} tok · ${cur.val_ppl != null ? "Val-PPL " + Number(cur.val_ppl).toFixed(2) + " · " : ""}${fmtAge(cur.created_at)}`;
    }
    const items = cur.samples || [];
    gridEl.innerHTML = items
      .map(
        (it) => `<div class="sample-card">
          <div class="sample-head"><span class="tag gold">${escHtml(it.lang || "TXT")}</span><span class="muted">temp 0.75 · top-k 40</span></div>
          <pre class="sample-text"><span class="sample-prompt">${escHtml(it.prompt || "")}</span>${escHtml(it.output || "")}</pre>
        </div>`
      )
      .join("");
  }

  const BENCH_SPECS = [
    { key: "avg", label: "6-Suite Avg", color: "#ffffff", width: 2.4 },
    { key: "lambada", label: "LAMBADA", color: "#34d399", width: 1.7 },
    { key: "hellaswag", label: "HellaSwag", color: "#d4af5f", width: 1.7 },
    { key: "piqa", label: "PIQA", color: "#60a5fa", width: 1.7 },
    { key: "arc_easy", label: "ARC-Easy", color: "#f472b6", width: 1.7 },
    { key: "winogrande", label: "WinoGrande", color: "#a78bfa", width: 1.7 },
    { key: "mmlu", label: "MMLU", color: "#fb923c", width: 1.7 },
  ];

  function renderBenchmarks(benchList) {
    const chipsEl = document.getElementById("benchChips");
    const metaEl = document.getElementById("benchMeta");
    const canvas = document.getElementById("chartBench");
    if (!chipsEl || !canvas) return;

    const list = Array.isArray(benchList) ? benchList : [];
    if (!list.length) {
      chipsEl.innerHTML = `<span class="muted" style="font-size:12px">First automated 6-suite benchmark run in progress (runs automatically every 4h on CPU) …</span>`;
      window.SenecaCharts.drawLineChart(canvas, [], { emptyText: "First benchmark snapshot running …" });
      return;
    }

    const latest = list[list.length - 1];
    if (metaEl) {
      metaEl.textContent = `Latest: Round #${latest.round} (${fmtTokensShort(latest.global_tokens)} tok · n=${latest.n_samples}) · ${fmtAge(latest.created_at)}`;
    }
    const sc = latest.scores || {};
    chipsEl.innerHTML = BENCH_SPECS.map((sp) => {
      const val = sp.key === "avg" ? latest.avg_score : sc[sp.key];
      const valStr = val != null ? `${Number(val).toFixed(1)}%` : "—";
      return `<span class="bench-chip"><span class="bench-dot" style="background:${sp.color}"></span><span>${sp.label}</span><strong>${valStr}</strong></span>`;
    }).join("");

    const useTok = chartPrefs.xaxis === "tokens";
    const xVal = (b) => (useTok ? (b.global_tokens || b.round * 16e6) : b.round);
    const xFmt = useTok ? fmtTokensShort : (v) => "R" + Math.round(v);

    const series = BENCH_SPECS.map((sp) => ({
      color: sp.color,
      width: sp.width,
      noArea: sp.key !== "avg",
      points: list
        .map((b) => {
          const y = sp.key === "avg" ? b.avg_score : (b.scores || {})[sp.key];
          return y != null ? { x: xVal(b), y: Number(y), meta: b } : null;
        })
        .filter(Boolean),
    })).filter((s) => s.points.length > 0);

    window.SenecaCharts.drawLineChart(canvas, series, {
      logScale: false,
      showEma: false,
      xFormat: xFmt,
      yFormat: (v) => `${Math.round(v)}%`,
      tooltipHtml: (p) => {
        const b = p.meta || {};
        const bsc = b.scores || {};
        const rows = BENCH_SPECS.map((sp) => {
          const v = sp.key === "avg" ? b.avg_score : bsc[sp.key];
          return v != null
            ? `<div><span class="bench-dot" style="background:${sp.color};margin-right:5px"></span>${sp.label}: <strong>${Number(v).toFixed(1)}%</strong></div>`
            : "";
        }).join("");
        return `<strong>Round #${b.round}</strong> <span class="muted">(${fmtTokensShort(b.global_tokens)} · n=${b.n_samples})</span>${rows}`;
      },
    });
  }

  const comparePrefs = {
    metric: "ppl",    // ppl | loss
    scale: "log",     // log | lin
    skipEarly: true,  // zoom >100M tokens for crisp convergence view
    hidden: new Set([
      "seneca-x-e2-mor",
      "seneca-x-e3-deltanet",
      "seneca-x-e4-engram",
      "seneca-x-e5-blockdiff",
    ]),
  };

  const RUN_COLORS = {
    "seneca-x-e0-dense": "#94a3b8",
    "seneca-x-e0b-dense-muon": "#e2e8f0",
    "seneca-x-e1-looped": "#34d399",
    "seneca-x-e6-deltanet": "#f59e0b",
    "seneca-x-e7-engram": "#38bdf8",
    "seneca-x-e8-deltanet-engram": "#c084fc",
    "seneca-x-e9-causal-mor": "#fb7185",
    "seneca-x-e10-deltanet-127m": "#22d3ee",
    "seneca-x-e2-mor": "#60a5fa",
    "seneca-x-e3-deltanet": "#d97706",
    "seneca-x-e4-engram": "#a855f7",
    "seneca-x-e5-blockdiff": "#f472b6",
  };

  const RUN_SHORT = {
    "seneca-x-e0-dense": "E0 Dense AdamW (140M)",
    "seneca-x-e0b-dense-muon": "E0b Dense Muon (140M)",
    "seneca-x-e1-looped": "E1 Looped 3× (89M)",
    "seneca-x-e6-deltanet": "E6 DeltaNet (93M)",
    "seneca-x-e7-engram": "E7 +Engram (123M)",
    "seneca-x-e8-deltanet-engram": "E8 DeltaNet+Engram (127M)",
    "seneca-x-e9-causal-mor": "E9 +Causal MoR (127M)",
    "seneca-x-e10-deltanet-127m": "E10 DeltaNet Wide (127M)",
    "seneca-x-e2-mor": "E2 MoR V1 (89M)",
    "seneca-x-e3-deltanet": "E3 DeltaNet V1 (93M)",
    "seneca-x-e4-engram": "E4 Engram V1 (127M)",
    "seneca-x-e5-blockdiff": "E5 BlockDiff V1 (88M)",
  };

  let compareDataCache = null;

  function renderCompareChart(compareData) {
    const canvas = document.getElementById("chartCompare");
    const legEl = document.getElementById("compareLegend");
    if (!canvas || !legEl) return;
    const rawList = (compareData && Array.isArray(compareData.series)) ? compareData.series : [];
    const activeSeries = rawList.filter((s) => Array.isArray(s.rounds) && s.rounds.length > 0);

    if (!activeSeries.length) {
      legEl.innerHTML = `<span class="muted" style="font-size:12px">Waiting for SENECA-X rounds …</span>`;
      window.SenecaCharts.drawLineChart(canvas, [], { emptyText: "Waiting for SENECA-X rounds …" });
      return;
    }

    const usePpl = comparePrefs.metric === "ppl";
    const useTok = chartPrefs.xaxis === "tokens";
    const minTok = comparePrefs.skipEarly ? 100_000_000 : 0;

    legEl.innerHTML = activeSeries
      .map((s) => {
        const col = RUN_COLORS[s.run_id] || "#d4af5f";
        const lbl = RUN_SHORT[s.run_id] || s.run_id;
        const isOff = comparePrefs.hidden.has(s.run_id);
        const lastR = s.rounds[s.rounds.length - 1];
        const val = usePpl ? s.latest_val_ppl : (lastR ? lastR.mean_inner_loss : null);
        const valStr = val != null ? (usePpl ? Number(val).toFixed(2) : Number(val).toFixed(3)) : "—";
        const liveDot = s.status === "active" ? " ●" : "";
        return `<button type="button" class="bench-chip" data-toggle-run="${escHtml(s.run_id)}" style="cursor:pointer;color:#ededef;background:#111113;opacity:${isOff ? 0.35 : 1};border-color:${isOff ? "var(--border)" : col + "88"}"><span class="bench-dot" style="background:${col}"></span><span style="color:#d4d4d8">${escHtml(lbl)}${liveDot}</span><strong style="color:#ffffff">${valStr}</strong></button>`;
      })
      .join("");

    legEl.querySelectorAll("[data-toggle-run]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rid = btn.dataset.toggleRun;
        if (comparePrefs.hidden.has(rid)) comparePrefs.hidden.delete(rid);
        else comparePrefs.hidden.add(rid);
        renderCompareChart(compareDataCache);
      });
    });

    const chartSeries = activeSeries
      .filter((s) => !comparePrefs.hidden.has(s.run_id))
      .map((s) => {
        const pts = s.rounds
          .filter((r) => {
            const y = usePpl ? r.val_ppl_after : r.mean_inner_loss;
            if (y == null || y <= 0) return false;
            if (minTok > 0 && Number(r.global_tokens || 0) < minTok) return false;
            return true;
          })
          .map((r) => ({
            x: useTok ? Number(r.global_tokens || 0) : Number(r.round || 0),
            y: Number(usePpl ? r.val_ppl_after : r.mean_inner_loss),
            meta: r,
          }));
        return {
          run_id: s.run_id,
          label: RUN_SHORT[s.run_id] || s.run_id,
          color: RUN_COLORS[s.run_id] || "#d4af5f",
          width: s.status === "active" ? 2.6 : 2.0,
          noArea: true,
          points: pts,
        };
      })
      .filter((s) => s.points.length > 0);

    window.SenecaCharts.drawLineChart(canvas, chartSeries, {
      logScale: usePpl && comparePrefs.scale === "log",
      showEma: false,
      multiHover: true,
      xFormat: useTok ? fmtTokensShort : (v) => "R" + Math.round(v),
      decimals: usePpl ? 1 : 2,
      emptyText: "Toggle a model above or disable Zoom >100M",
      multiTooltipHtml: (targetX, matches) => {
        const hdr = useTok ? `@ ${fmtTokens(targetX)} tok` : `@ Round #${Math.round(targetX)}`;
        const sorted = matches.slice().sort((a, b) => a.point.y - b.point.y);
        const rows = sorted
          .map((m) => {
            const vStr = usePpl ? m.point.y.toFixed(2) : m.point.y.toFixed(4);
            const rNum = m.point.meta?.round ?? "?";
            return `<div><span class="bench-dot" style="background:${m.series.color};margin-right:5px"></span>${escHtml(m.series.label)}: <strong>${vStr}</strong> <span class="muted">(R#${rNum})</span></div>`;
          })
          .join("");
        return `<strong>${hdr}</strong>${rows}`;
      },
    });
  }

  function renderRunsComparison(runsList, currentRunId) {
    const switcher = document.getElementById("runSwitcher");
    const card = document.getElementById("senecaXCompareCard");
    const body = document.getElementById("compareBody");
    const list = Array.isArray(runsList) ? runsList : [];

    if (switcher) {
      if (list.length > 1) {
        switcher.style.display = "inline-block";
        switcher.innerHTML = list
          .map((r) => {
            const st = r.status === "active" ? "● LIVE" : "❚❚ PAUSED";
            return `<option value="${escHtml(r.run_id)}" ${r.run_id === currentRunId ? "selected" : ""}>${st} · ${escHtml(r.title || r.run_id)}</option>`;
          })
          .join("");
      } else {
        switcher.style.display = "none";
      }
    }

    if (!card || !body) return;
    if (list.length <= 1) {
      card.style.display = "none";
      return;
    }
    card.style.display = "block";
    body.innerHTML = list
      .map((r) => {
        const isSel = r.run_id === currentRunId;
        const isAct = r.status === "active";
        const tagCls = isAct ? "ok" : "paused";
        const tagTxt = isAct ? "LIVE" : String(r.status || "paused").toUpperCase();
        return `<tr class="compare-row ${isSel ? "selected" : ""}" data-pick-run="${escHtml(r.run_id)}">
          <td><strong>${escHtml(r.title || r.run_id)}</strong><br><span class="meta">${escHtml(r.run_id)}</span></td>
          <td><span class="tag ${tagCls}">${tagTxt}</span></td>
          <td><code>${escHtml(r.arch || "—")}</code></td>
          <td>#${r.current_round ?? 0}</td>
          <td>${fmtTokens(r.global_tokens || 0)} / ${fmtTokens(r.target_tokens || 0)} <span class="meta">(${Number(r.progress_pct || 0).toFixed(1)}%)</span></td>
          <td><strong>${r.latest_val_ppl != null ? Number(r.latest_val_ppl).toFixed(2) : "—"}</strong></td>
          <td>${r.latest_inner_loss != null ? Number(r.latest_inner_loss).toFixed(3) : "—"}</td>
          <td class="meta">${r.effective_inner_lr != null ? Number(r.effective_inner_lr).toExponential(2) : "—"}</td>
          <td>${(r.latest_benchmark?.avg_score ?? r.latest_bench_avg) != null ? Number(r.latest_benchmark?.avg_score ?? r.latest_bench_avg).toFixed(1) + "%" : "—"}</td>
        </tr>`;
      })
      .join("");

    body.querySelectorAll("[data-pick-run]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const rid = tr.dataset.pickRun;
        if (rid && rid !== selectedRunId) {
          selectedRunId = rid;
          selectedSampleRound = null;
          const u = new URL(window.location.href);
          u.searchParams.set("run", rid);
          window.history.replaceState({}, "", u.toString());
          refreshTelemetry();
        }
      });
    });
  }

  function renderDashboard(ov, rounds, leaderboard, fleetData, samplesData, benchData, runsList, isLive) {
    lastData = { ov, rounds, leaderboard, fleetData, samplesData, benchData, runsList, isLive };

    const pill = document.getElementById("connPill");
    const txt = document.getElementById("connText");
    pill.classList.toggle("live", isLive);
    txt.textContent = isLive ? (ov.status === "paused" ? "paused" : "live") : "preview";

    const stBadge = document.getElementById("runStatusBadge");
    if (stBadge) {
      if (isLive && ov.status && ov.status !== "active") {
        stBadge.style.display = "inline-block";
        stBadge.className = "tag paused";
        stBadge.textContent = String(ov.status).toUpperCase();
      } else if (isLive && ov.status === "active") {
        stBadge.style.display = "inline-block";
        stBadge.className = "tag ok";
        stBadge.textContent = "LIVE";
      } else {
        stBadge.style.display = "none";
      }
    }

    const archKey = String(ov.arch || "looped_v4_450m");
    document.getElementById("runArchBadge").textContent =
      ARCH_LABELS[archKey] || `${archKey.toUpperCase()} · SENECA DILOCO`;
    document.getElementById("runTitle").textContent = ov.title || "SENECA LoopedLM v4 · 450M";
    renderRunsComparison(runsList, ov.run_id);
    document.getElementById("progressPct").textContent = `${Number(ov.progress_pct || 0).toFixed(2)}%`;
    document.getElementById("progressBar").style.width = `${Math.min(100, Math.max(0, Number(ov.progress_pct || 0)))}%`;
    document.getElementById("globalTokens").textContent = `${fmtTokens(ov.global_tokens || 0)} / ${fmtTokens(ov.target_tokens || 25e9)} tok`;
    document.getElementById("quorumBadge").textContent = `Quorum ${ov.pending_submissions || 0} / ${ov.round_quorum || 4}`;
    document.getElementById("kpiRound").textContent = `Round #${ov.current_round ?? 0}`;

    document.getElementById("kpiGpus").textContent = String(ov.active_gpus ?? 0);
    document.getElementById("kpiContributors").textContent = `${ov.total_contributors ?? 0} nodes`;
    const tps = Number(ov.community_tok_per_sec || 0);
    document.getElementById("kpiToks").textContent = Math.round(tps).toLocaleString();
    const paceEl = document.getElementById("kpiPace");
    if (paceEl) paceEl.textContent = tps > 0 ? `tok/s · ${((tps * 3600) / 1e6).toFixed(1)}M tok/h` : "tok / sec";

    document.getElementById("kpiPpl").textContent = ov.latest_val_ppl != null ? Number(ov.latest_val_ppl).toFixed(2) : "—";
    const pplWithVals = rounds.filter((r) => r.val_ppl_after != null);
    const deltaEl = document.getElementById("kpiPplDelta");
    if (deltaEl) {
      if (pplWithVals.length >= 2) {
        const last = pplWithVals[pplWithVals.length - 1].val_ppl_after;
        const prev = pplWithVals[pplWithVals.length - 2].val_ppl_after;
        const pct = ((last - prev) / prev) * 100;
        deltaEl.textContent = `${pct > 0 ? "+" : ""}${pct.toFixed(1)}% vs R#${pplWithVals[pplWithVals.length - 2].round}`;
      } else {
        deltaEl.textContent = "Layer-4 canary";
      }
    }

    document.getElementById("kpiShield").textContent = `${ov.accepted_submissions ?? 0} / ${(ov.accepted_submissions ?? 0) + (ov.quarantined_submissions ?? 0)}`;
    document.getElementById("kpiShieldSub").textContent = `${ov.quarantined_submissions ?? 0} blocked`;

    renderFleet(fleetData);
    renderCharts(ov, rounds);
    renderBenchmarks((benchData && benchData.benchmarks) || []);
    renderSamples((samplesData && samplesData.snapshots) || []);

    document.getElementById("leaderboardBody").innerHTML = leaderboard.length
      ? leaderboard
          .map(
            (u, i) => `<tr>
              <td>${i + 1}</td>
              <td>@${escHtml(u.handle)}</td>
              <td><span class="tag ${rankClass(u.rank)}">${escHtml(u.rank)}</span></td>
              <td>${Number(u.trust_score).toFixed(1)}</td>
              <td>${u.rounds_accepted}</td>
              <td>${fmtTokens(u.total_tokens)}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="6" style="color:var(--muted)">No rounds yet</td></tr>`;

    // Enriched Round Audit table with Δ PPL, tokens, speed & age
    const prevPpl = {};
    let pLast = null;
    for (const r of rounds) {
      if (r.val_ppl_after != null) {
        prevPpl[r.round] = pLast != null ? ((r.val_ppl_after - pLast) / pLast) * 100 : null;
        pLast = r.val_ppl_after;
      }
    }
    const recent = rounds.slice().reverse().slice(0, 15);
    document.getElementById("auditBody").innerHTML = recent.length
      ? recent
          .map((r) => {
            const dp = prevPpl[r.round];
            const dpHtml =
              dp != null
                ? `<span class="${dp <= 0 ? "delta-good" : "delta-bad"}">${dp > 0 ? "+" : ""}${dp.toFixed(1)}%</span>`
                : "—";
            return `<tr>
              <td>#${r.round}</td>
              <td>${fmtTokensShort(r.global_tokens || 0)}</td>
              <td>${r.val_ppl_after != null ? Number(r.val_ppl_after).toFixed(2) : "—"}</td>
              <td>${dpHtml}</td>
              <td>${r.community_tok_per_sec ? Math.round(r.community_tok_per_sec / 1000) + "k/s" : "—"}</td>
              <td><span style="color:var(--ok)">${r.accepted_count}</span> / <span style="color:${r.quarantined_count > 0 ? "var(--bad)" : "var(--muted)"}">${r.quarantined_count}</span></td>
              <td style="color:var(--muted)">${fmtAge(r.created_at)}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="7" style="color:var(--muted)">No rounds yet</td></tr>`;

    const refMeta = document.getElementById("liveRefreshMeta");
    if (refMeta) {
      const t = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
      refMeta.textContent = `auto 15s · ${t}`;
    }
  }

  async function refreshTelemetry() {
    try {
      const runsR = await fetch(`${API_BASE}/v1/public/runs`);
      if (runsR.ok) {
        const runsJson = await runsR.json();
        allRunsCache = runsJson.runs || [];
        if (selectedRunId && !allRunsCache.some((r) => r.run_id === selectedRunId)) {
          selectedRunId = null;
        }
      }
      const qRun = selectedRunId ? `run_id=${encodeURIComponent(selectedRunId)}` : "";
      const qJoin = (extra) => (qRun ? `?${qRun}&${extra}` : `?${extra}`);
      const qOnly = qRun ? `?${qRun}` : "";

      const [ovR, rdR, lbR, flR, spR, bnR, cmpR] = await Promise.all([
        fetch(`${API_BASE}/v1/public/overview${qOnly}`),
        fetch(`${API_BASE}/v1/public/rounds${qJoin("limit=500")}`),
        fetch(`${API_BASE}/v1/public/leaderboard${qJoin("limit=15")}`),
        fetch(`${API_BASE}/v1/public/fleet${qOnly}`),
        fetch(`${API_BASE}/v1/public/samples${qJoin("limit=12")}`),
        fetch(`${API_BASE}/v1/public/benchmarks${qJoin("limit=100")}`),
        fetch(`${API_BASE}/v1/public/compare?prefix=seneca-x-`),
      ]);
      if (!ovR.ok) throw new Error("unreachable");
      const ov = await ovR.json();
      const rd = rdR.ok ? (await rdR.json()).rounds || [] : [];
      const lb = lbR.ok ? (await lbR.json()).contributors || [] : [];
      const fl = flR.ok ? await flR.json() : { fleet: [] };
      const sp = spR.ok ? await spR.json() : { snapshots: [] };
      const bn = bnR.ok ? await bnR.json() : { benchmarks: [] };
      compareDataCache = cmpR.ok ? await cmpR.json() : null;
      renderDashboard(ov, rd, lb, fl, sp, bn, allRunsCache, true);
      renderCompareChart(compareDataCache);
    } catch (_err) {
      renderDashboard(PREVIEW_OVERVIEW, PREVIEW_ROUNDS, PREVIEW_LEADERBOARD, { fleet: [] }, { snapshots: [] }, { benchmarks: [] }, [], false);
    }
  }

  const runSwitcherEl = document.getElementById("runSwitcher");
  if (runSwitcherEl) {
    runSwitcherEl.addEventListener("change", () => {
      selectedRunId = runSwitcherEl.value || null;
      selectedSampleRound = null;
      const u = new URL(window.location.href);
      if (selectedRunId) u.searchParams.set("run", selectedRunId);
      else u.searchParams.delete("run");
      window.history.replaceState({}, "", u.toString());
      refreshTelemetry();
    });
  }

  // Compare Chart Controls
  document.querySelectorAll("[data-cmp-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      comparePrefs.metric = btn.dataset.cmpMetric;
      document.querySelectorAll("[data-cmp-metric]").forEach((b) => b.classList.toggle("active", b === btn));
      renderCompareChart(compareDataCache);
    });
  });
  document.querySelectorAll("[data-cmp-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      comparePrefs.scale = btn.dataset.cmpScale;
      document.querySelectorAll("[data-cmp-scale]").forEach((b) => b.classList.toggle("active", b === btn));
      renderCompareChart(compareDataCache);
    });
  });
  const cmpSkipBtn = document.getElementById("btnCmpSkipEarly");
  if (cmpSkipBtn) {
    cmpSkipBtn.addEventListener("click", () => {
      comparePrefs.skipEarly = !comparePrefs.skipEarly;
      cmpSkipBtn.classList.toggle("active", comparePrefs.skipEarly);
      renderCompareChart(compareDataCache);
    });
  }

  // Chart Toolbar Bindings
  document.querySelectorAll("[data-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      chartPrefs.scale = btn.dataset.scale;
      document.querySelectorAll("[data-scale]").forEach((b) => b.classList.toggle("active", b === btn));
      if (lastData) renderCharts(lastData.ov, lastData.rounds);
    });
  });
  document.querySelectorAll("[data-xaxis]").forEach((btn) => {
    btn.addEventListener("click", () => {
      chartPrefs.xaxis = btn.dataset.xaxis;
      document.querySelectorAll("[data-xaxis]").forEach((b) => b.classList.toggle("active", b === btn));
      if (lastData) {
        renderCharts(lastData.ov, lastData.rounds);
        renderBenchmarks((lastData.benchData && lastData.benchData.benchmarks) || []);
        renderCompareChart(compareDataCache);
      }
    });
  });
  document.querySelectorAll("[data-range]").forEach((btn) => {
    btn.addEventListener("click", () => {
      chartPrefs.range = btn.dataset.range;
      document.querySelectorAll("[data-range]").forEach((b) => b.classList.toggle("active", b === btn));
      if (lastData) renderCharts(lastData.ov, lastData.rounds);
    });
  });
  const emaBtn = document.getElementById("btnEma");
  if (emaBtn) {
    emaBtn.addEventListener("click", () => {
      chartPrefs.ema = !chartPrefs.ema;
      emaBtn.classList.toggle("active", chartPrefs.ema);
      if (lastData) renderCharts(lastData.ov, lastData.rounds);
    });
  }

  // Tabs
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "live") refreshTelemetry();
    });
  });

  // Interactive Loop-Depth Picker (1x..5x -> 22..78 effective layers)
  document.querySelectorAll(".lp-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = Number(btn.dataset.k);
      const eff = 4 + 14 * k + 4;
      document.querySelectorAll(".lp-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("loopDepthOut").textContent = `${eff} eff. layers`;
      document.getElementById("svgLoopLabel").textContent = `Variable k ∈ 1..5 passes · currently ${k}× (${eff} effective layers, 0 extra weights)`;
    });
  });

  // Join Wizard
  const wizState = { os: "windows", auth: "anon", mode: "idle" };
  function updateWizard() {
    const { os, auth, mode } = wizState;
    const idleFlag = mode === "idle" ? " --idle-only" : "";
    const authCmd =
      auth === "anon"
        ? `seneca-node join --anon${idleFlag}`
        : `seneca-node login --provider github --token <TOKEN>\nseneca-node join${idleFlag}`;

    const install =
      os === "windows"
        ? `irm https://raw.githubusercontent.com/seneca-lm/seneca-lm/main/infra/install-windows.ps1 | iex`
        : `curl -fsSL https://raw.githubusercontent.com/seneca-lm/seneca-lm/main/infra/install-unix.sh | bash`;

    const shellName = os === "windows" ? "PowerShell" : os === "macos" ? "macOS Terminal" : "Linux Bash";
    const hwHint = os === "macos" ? "Auto-Detect Apple MPS (fp32)" : os === "windows" ? "Auto-Detect CUDA (bf16/fp16/fp32)" : "Auto-Detect CUDA / ROCm (bf16/fp16/fp32)";
    document.getElementById("cmdLabel").textContent = `${shellName} · ${hwHint}`;
    document.getElementById("cmdOutput").textContent = `${install}\nseneca-node benchmark\n${authCmd}`;
  }

  document.querySelectorAll(".seg").forEach((seg) => {
    const key = seg.dataset.wiz;
    seg.querySelectorAll(".seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        wizState[key] = b.dataset.val;
        seg.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        updateWizard();
      });
    });
  });

  document.getElementById("copyCmdBtn").addEventListener("click", () => {
    navigator.clipboard?.writeText(document.getElementById("cmdOutput").textContent);
    const btn = document.getElementById("copyCmdBtn");
    btn.textContent = "Copied";
    setTimeout(() => (btn.textContent = "Copy"), 1200);
  });

  updateWizard();
  refreshTelemetry();
  setInterval(() => {
    if (!document.hidden && document.getElementById("tab-live").classList.contains("active")) {
      refreshTelemetry();
    }
  }, 15000);
  window.addEventListener("resize", () => {
    if (lastData && document.getElementById("tab-live").classList.contains("active")) {
      renderCharts(lastData.ov, lastData.rounds);
      renderCompareChart(compareDataCache);
    }
  });
})();
