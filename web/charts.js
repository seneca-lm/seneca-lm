/* SENECA Interactive Retina Canvas Chart (Log/Linear, Tokens/Rounds, EMA, Hover Tooltip) */
(function (global) {
  function computeEMA(points, alpha) {
    if (!points || points.length < 3) return [];
    let ema = points[0].y;
    return points.map((p, i) => {
      ema = i === 0 ? p.y : alpha * p.y + (1 - alpha) * ema;
      return { x: p.x, y: ema, meta: p.meta };
    });
  }

  function hexToRgba(hex, a) {
    const h = String(hex || "#d4af5f").replace("#", "");
    if (h.length !== 6) return `rgba(212,175,95,${a})`;
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${a})`;
  }

  function ensureTip(canvas) {
    let wrap = canvas.parentElement;
    if (!wrap) return null;
    let tip = wrap.querySelector(".chart-tip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tip";
      tip.hidden = true;
      wrap.appendChild(tip);
    }
    return tip;
  }

  function drawLineChart(canvas, seriesList, opts) {
    if (!canvas) return;
    opts = opts || {};
    const dpr = Math.max(1, global.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.floor(rect.width || 500));
    const h = Math.max(145, Math.floor(rect.height || 220));
    canvas.width = w * dpr;
    canvas.height = h * dpr;

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const pad = { top: 14, right: 16, bottom: 26, left: 54 };
    const cw = w - pad.left - pad.right;
    const ch = h - pad.top - pad.bottom;

    const rawSeries = (seriesList || []).filter((s) => s.points && s.points.length > 0);
    if (rawSeries.length === 0) {
      ctx.fillStyle = "#8b8b94";
      ctx.font = "12px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.fillText(opts.emptyText || "No rounds yet", w / 2, h / 2);
      canvas._senecaState = null;
      return;
    }

    const useLog = Boolean(opts.logScale);
    const mapY = (v) => (useLog ? Math.log10(Math.max(1e-6, v)) : v);
    const unmapY = (lv) => (useLog ? Math.pow(10, lv) : lv);

    // Optional EMA overlay on primary series
    const drawSeries = rawSeries.slice();
    if (opts.showEma && rawSeries[0].points.length >= 4) {
      drawSeries.push({
        points: computeEMA(rawSeries[0].points, opts.emaAlpha || 0.3),
        color: opts.emaColor || "#ffffff",
        dashed: true,
        width: 1.4,
        noArea: true,
        isOverlay: true,
      });
    }

    let minX = Infinity, maxX = -Infinity, minTY = Infinity, maxTY = -Infinity;
    for (const s of drawSeries) {
      for (const p of s.points) {
        if (useLog && p.y <= 0) continue;
        const ty = mapY(p.y);
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (ty < minTY) minTY = ty;
        if (ty > maxTY) maxTY = ty;
      }
    }
    if (!isFinite(minX)) return;
    if (maxX === minX) maxX += 1;
    const spanY = Math.max(1e-4, maxTY - minTY);
    minTY -= spanY * 0.08;
    maxTY += spanY * 0.08;

    const toX = (x) => pad.left + ((x - minX) / (maxX - minX)) * cw;
    const toY = (y) => pad.top + ch - ((mapY(y) - minTY) / (maxTY - minTY)) * ch;

    const fmtY = opts.yFormat || ((v) => {
      if (Math.abs(v) >= 1000) return (v / 1000).toFixed(1) + "k";
      if (Math.abs(v) >= 100) return v.toFixed(0);
      return v.toFixed(opts.decimals !== undefined ? opts.decimals : 2);
    });
    const fmtX = opts.xFormat || ((v) => "R" + Math.round(v));

    // Horizontal gridlines & Y ticks
    ctx.strokeStyle = "#1c1c20";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#8b8b94";
    ctx.font = "10.5px JetBrains Mono, monospace";
    for (let i = 0; i <= 4; i++) {
      const tv = minTY + (i / 4) * (maxTY - minTY);
      const yv = unmapY(tv);
      const yp = pad.top + ch - (i / 4) * ch;
      ctx.beginPath();
      ctx.moveTo(pad.left, yp);
      ctx.lineTo(w - pad.right, yp);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(fmtY(yv), pad.left - 8, yp + 3);
    }

    // X ticks
    ctx.textAlign = "center";
    const xTicks = 5;
    for (let i = 0; i < xTicks; i++) {
      const xv = minX + (i / (xTicks - 1)) * (maxX - minX);
      ctx.fillText(fmtX(xv), toX(xv), h - 7);
    }

    // Series lines & subtle area fill
    for (const s of drawSeries) {
      const pts = s.points.filter((p) => !useLog || p.y > 0);
      if (!pts.length) continue;
      const color = s.color || "#d4af5f";

      if (!s.noArea && !s.isOverlay && pts.length >= 2) {
        const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ch);
        grad.addColorStop(0, hexToRgba(color, 0.22));
        grad.addColorStop(1, hexToRgba(color, 0.0));
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const xp = toX(p.x), yp = toY(p.y);
          if (idx === 0) ctx.moveTo(xp, yp);
          else ctx.lineTo(xp, yp);
        });
        ctx.lineTo(toX(pts[pts.length - 1].x), pad.top + ch);
        ctx.lineTo(toX(pts[0].x), pad.top + ch);
        ctx.closePath();
        ctx.fillStyle = grad;
        ctx.fill();
      }

      ctx.save();
      if (s.dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const xp = toX(p.x), yp = toY(p.y);
        if (idx === 0) ctx.moveTo(xp, yp);
        else ctx.lineTo(xp, yp);
      });
      ctx.strokeStyle = s.isOverlay ? "rgba(255,255,255,0.55)" : color;
      ctx.lineWidth = s.width || 2.0;
      ctx.stroke();
      ctx.restore();

      // Subtle dots when series is short
      if (!s.isOverlay && pts.length <= 35) {
        ctx.fillStyle = color;
        for (const p of pts) {
          ctx.beginPath();
          ctx.arc(toX(p.x), toY(p.y), 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Hover crosshair if active
    const hoverIdx = opts._hoverIdx;
    const hoverX = opts._hoverX;
    const primaryPts = rawSeries[0].points.filter((p) => !useLog || p.y > 0);
    if (opts.multiHover && hoverX != null) {
      const hx = toX(hoverX);
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + ch);
      ctx.stroke();
      ctx.restore();

      for (const s of rawSeries) {
        const pts = s.points.filter((p) => !useLog || p.y > 0);
        if (!pts.length) continue;
        let best = null, bestD = Infinity;
        for (const p of pts) {
          const d = Math.abs(p.x - hoverX);
          if (d < bestD) { bestD = d; best = p; }
        }
        if (best && Math.abs(toX(best.x) - hx) <= 28) {
          ctx.beginPath();
          ctx.arc(toX(best.x), toY(best.y), 4.5, 0, Math.PI * 2);
          ctx.fillStyle = s.color || "#d4af5f";
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#09090b";
          ctx.stroke();
        }
      }
    } else if (hoverIdx != null && primaryPts[hoverIdx]) {
      const hp = primaryPts[hoverIdx];
      const hx = toX(hp.x);
      const hy = toY(hp.y);
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + ch);
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = rawSeries[0].color || "#d4af5f";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#09090b";
      ctx.stroke();
    }

    // Save state for hover interaction
    canvas._senecaState = { seriesList, rawSeries, opts, primaryPts, toX, toY, minX, maxX, cw, pad, w, h, useLog };

    if (!canvas._senecaBound) {
      canvas._senecaBound = true;
      const onMove = (ev) => {
        const st = canvas._senecaState;
        if (!st || !st.rawSeries.length) return;
        const r = canvas.getBoundingClientRect();
        const clientX = ev.touches ? ev.touches[0].clientX : ev.clientX;
        const mx = clientX - r.left;

        if (st.opts.multiHover) {
          const frac = Math.max(0, Math.min(1, (mx - st.pad.left) / Math.max(1, st.cw)));
          const targetX = st.minX + frac * (st.maxX - st.minX);
          drawLineChart(canvas, st.seriesList, Object.assign({}, st.opts, { _hoverX: targetX }));
          const tip = ensureTip(canvas);
          if (tip && st.opts.multiTooltipHtml) {
            const matches = [];
            for (const s of st.rawSeries) {
              const pts = s.points.filter((p) => !st.useLog || p.y > 0);
              if (!pts.length) continue;
              let best = null, bestD = Infinity;
              for (const p of pts) {
                const d = Math.abs(p.x - targetX);
                if (d < bestD) { bestD = d; best = p; }
              }
              if (best && Math.abs(st.toX(best.x) - mx) <= 36) {
                matches.push({ series: s, point: best });
              }
            }
            if (matches.length) {
              tip.innerHTML = st.opts.multiTooltipHtml(targetX, matches);
              tip.hidden = false;
              const px = st.toX(targetX);
              const tipW = tip.offsetWidth || 210;
              const left = px + 14 + tipW > st.w ? Math.max(8, px - tipW - 14) : px + 14;
              tip.style.left = left + "px";
              tip.style.top = "14px";
            } else {
              tip.hidden = true;
            }
          }
          return;
        }

        if (!st.primaryPts.length) return;
        let bestIdx = 0;
        let bestDist = Infinity;
        for (let i = 0; i < st.primaryPts.length; i++) {
          const d = Math.abs(st.toX(st.primaryPts[i].x) - mx);
          if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
          }
        }
        if (st.opts._hoverIdx !== bestIdx) {
          drawLineChart(canvas, st.seriesList, Object.assign({}, st.opts, { _hoverIdx: bestIdx }));
        }
        const tip = ensureTip(canvas);
        if (tip && st.opts.tooltipHtml) {
          const p = st.primaryPts[bestIdx];
          tip.innerHTML = st.opts.tooltipHtml(p);
          tip.hidden = false;
          const px = st.toX(p.x);
          const py = st.toY(p.y);
          const tipW = tip.offsetWidth || 180;
          const left = px + 14 + tipW > st.w ? Math.max(8, px - tipW - 14) : px + 14;
          const top = Math.max(8, Math.min(st.h - (tip.offsetHeight || 60) - 8, py - 24));
          tip.style.left = left + "px";
          tip.style.top = top + "px";
        }
      };
      const onLeave = () => {
        const st = canvas._senecaState;
        const tip = ensureTip(canvas);
        if (tip) tip.hidden = true;
        if (st && (st.opts._hoverIdx != null || st.opts._hoverX != null)) {
          drawLineChart(canvas, st.seriesList, Object.assign({}, st.opts, { _hoverIdx: null, _hoverX: null }));
        }
      };
      canvas.addEventListener("mousemove", onMove);
      canvas.addEventListener("touchmove", onMove, { passive: true });
      canvas.addEventListener("mouseleave", onLeave);
      canvas.addEventListener("touchend", onLeave);
    }
  }

  global.SenecaCharts = { drawLineChart };
})(window);
