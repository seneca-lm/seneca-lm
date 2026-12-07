/* SENECA Minimal Retina Line Chart */
(function (global) {
  function drawLineChart(canvas, seriesList, opts) {
    if (!canvas) return;
    const dpr = Math.max(1, global.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.floor(rect.width || 500));
    const h = Math.max(170, Math.floor(rect.height || 220));
    canvas.width = w * dpr;
    canvas.height = h * dpr;

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const pad = { top: 14, right: 14, bottom: 24, left: 44 };
    const cw = w - pad.left - pad.right;
    const ch = h - pad.top - pad.bottom;

    const validSeries = (seriesList || []).filter((s) => s.points && s.points.length > 0);
    if (validSeries.length === 0) {
      ctx.fillStyle = "#8b8b94";
      ctx.font = "12px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.fillText("No rounds yet", w / 2, h / 2);
      return;
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const s of validSeries) {
      for (const p of s.points) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
    }
    if (maxX === minX) maxX += 1;
    const spanY = Math.max(1e-4, maxY - minY);
    minY -= spanY * 0.08;
    maxY += spanY * 0.08;

    const toX = (x) => pad.left + ((x - minX) / (maxX - minX)) * cw;
    const toY = (y) => pad.top + ch - ((y - minY) / (maxY - minY)) * ch;

    ctx.strokeStyle = "#1c1c20";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#8b8b94";
    ctx.font = "10.5px JetBrains Mono, monospace";
    for (let i = 0; i <= 4; i++) {
      const yv = minY + (i / 4) * (maxY - minY);
      const yp = toY(yv);
      ctx.beginPath();
      ctx.moveTo(pad.left, yp);
      ctx.lineTo(w - pad.right, yp);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(yv.toFixed(opts && opts.decimals !== undefined ? opts.decimals : 2), pad.left - 8, yp + 3);
    }

    ctx.textAlign = "center";
    const xTicks = Math.min(5, Math.max(2, Math.round(maxX - minX + 1)));
    for (let i = 0; i < xTicks; i++) {
      const xv = minX + (i / (xTicks - 1)) * (maxX - minX);
      ctx.fillText("R" + Math.round(xv), toX(xv), h - 6);
    }

    for (const s of validSeries) {
      ctx.beginPath();
      s.points.forEach((p, idx) => {
        const xp = toX(p.x), yp = toY(p.y);
        if (idx === 0) ctx.moveTo(xp, yp);
        else ctx.lineTo(xp, yp);
      });
      ctx.strokeStyle = s.color || "#d4af5f";
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
  }

  global.SenecaCharts = { drawLineChart };
})(window);
