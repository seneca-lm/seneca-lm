/* SENECA Live Portal */
(function () {
  const API_BASE = window.SENECA_API_BASE || "";

  const PREVIEW_OVERVIEW = {
    run_id: "seneca-v4-poc",
    title: "SENECA LoopedLM v4 · 450M",
    arch: "looped_v4_450m",
    current_round: 14,
    global_tokens: 3_670_016_000,
    target_tokens: 50_000_000_000,
    progress_pct: 7.34,
    latest_val_ppl: 12.84,
    active_gpus: 26,
    community_tok_per_sec: 148_400,
    total_contributors: 19,
    round_quorum: 8,
    pending_submissions: 5,
    accepted_submissions: 112,
    quarantined_submissions: 3,
  };

  const PREVIEW_ROUNDS = Array.from({ length: 14 }, (_, i) => {
    const r = i + 1;
    const ppl = +(26.5 * Math.pow(0.945, r) + 1.4).toFixed(2);
    return {
      round: r,
      mean_inner_loss: +(Math.log(ppl) + 0.08).toFixed(3),
      val_ppl_after: ppl,
      accepted_count: 8,
      quarantined_count: r === 6 ? 2 : r === 11 ? 1 : 0,
      bisection_triggered: r === 11,
    };
  });

  const PREVIEW_LEADERBOARD = [
    { handle: "drluc-r9700", provider: "github", rank: "Sentinel", trust_score: 96.5, rounds_accepted: 14, total_tokens: 580_000_000 },
    { handle: "perry-node42", provider: "github", rank: "Trusted Core", trust_score: 82.0, rounds_accepted: 11, total_tokens: 412_000_000 },
    { handle: "athenian-gpu", provider: "discord", rank: "Trusted Core", trust_score: 74.5, rounds_accepted: 9, total_tokens: 318_000_000 },
    { handle: "sol-positron", provider: "github", rank: "Verified Node", trust_score: 58.0, rounds_accepted: 6, total_tokens: 196_000_000 },
    { handle: "anon-7a9c1f", provider: "anon", rank: "Cadet", trust_score: 24.0, rounds_accepted: 3, total_tokens: 65_000_000 },
  ];

  function fmtTokens(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " k";
    return String(n);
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

  function renderDashboard(ov, rounds, leaderboard, isLive) {
    const pill = document.getElementById("connPill");
    const txt = document.getElementById("connText");
    pill.classList.toggle("live", isLive);
    txt.textContent = isLive ? "live" : "preview";

    document.getElementById("runArchBadge").textContent = `${String(ov.arch || "LOOPED_V4_450M").toUpperCase()} · 1–5× ADAPTIVE LOOPS (22–78L)`;
    document.getElementById("runTitle").textContent = ov.title || "SENECA LoopedLM v4 · 450M";
    document.getElementById("progressPct").textContent = `${Number(ov.progress_pct || 0).toFixed(2)}%`;
    document.getElementById("progressBar").style.width = `${Math.min(100, Math.max(0, Number(ov.progress_pct || 0)))}%`;
    document.getElementById("globalTokens").textContent = `${fmtTokens(ov.global_tokens || 0)} / ${fmtTokens(ov.target_tokens || 50e9)} tok`;
    document.getElementById("quorumBadge").textContent = `Quorum ${ov.pending_submissions || 0} / ${ov.round_quorum || 8}`;
    document.getElementById("kpiRound").textContent = `Round #${ov.current_round ?? 0}`;

    document.getElementById("kpiGpus").textContent = String(ov.active_gpus ?? 0);
    document.getElementById("kpiContributors").textContent = `${ov.total_contributors ?? 0} nodes`;
    document.getElementById("kpiToks").textContent = Number(ov.community_tok_per_sec || 0).toLocaleString();
    document.getElementById("kpiPpl").textContent = ov.latest_val_ppl != null ? Number(ov.latest_val_ppl).toFixed(2) : "—";
    document.getElementById("kpiShield").textContent = `${ov.accepted_submissions ?? 0} / ${(ov.accepted_submissions ?? 0) + (ov.quarantined_submissions ?? 0)}`;
    document.getElementById("kpiShieldSub").textContent = `${ov.quarantined_submissions ?? 0} blocked`;

    const pplPts = rounds.filter((r) => r.val_ppl_after != null).map((r) => ({ x: r.round, y: r.val_ppl_after }));
    const lossPts = rounds.map((r) => ({ x: r.round, y: r.mean_inner_loss }));

    window.SenecaCharts.drawLineChart(document.getElementById("chartPpl"), [{ points: pplPts, color: "#34d399" }], { decimals: 2 });
    window.SenecaCharts.drawLineChart(document.getElementById("chartLoss"), [{ points: lossPts, color: "#d4af5f" }], { decimals: 2 });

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

    const recent = rounds.slice().reverse().slice(0, 10);
    document.getElementById("auditBody").innerHTML = recent.length
      ? recent
          .map(
            (r) => `<tr>
              <td>#${r.round}</td>
              <td>${r.val_ppl_after != null ? Number(r.val_ppl_after).toFixed(2) : "—"}</td>
              <td style="color:var(--ok)">${r.accepted_count}</td>
              <td style="color:${r.quarantined_count > 0 ? "var(--bad)" : "var(--muted)"}">${r.quarantined_count}</td>
              <td>${r.bisection_triggered ? '<span class="tag gold">Isolated</span>' : "—"}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="5" style="color:var(--muted)">No rounds yet</td></tr>`;
  }

  async function refreshTelemetry() {
    try {
      const [ovR, rdR, lbR] = await Promise.all([
        fetch(`${API_BASE}/v1/public/overview`),
        fetch(`${API_BASE}/v1/public/rounds?limit=60`),
        fetch(`${API_BASE}/v1/public/leaderboard?limit=15`),
      ]);
      if (!ovR.ok) throw new Error("unreachable");
      const ov = await ovR.json();
      const rd = rdR.ok ? (await rdR.json()).rounds || [] : [];
      const lb = lbR.ok ? (await lbR.json()).contributors || [] : [];
      renderDashboard(ov, rd, lb, true);
    } catch (_err) {
      renderDashboard(PREVIEW_OVERVIEW, PREVIEW_ROUNDS, PREVIEW_LEADERBOARD, false);
    }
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

  // Join Wizard (installer auto-detects NVIDIA CUDA, AMD ROCm, Apple Silicon MPS)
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
  window.addEventListener("resize", () => {
    if (document.getElementById("tab-live").classList.contains("active")) refreshTelemetry();
  });
})();
