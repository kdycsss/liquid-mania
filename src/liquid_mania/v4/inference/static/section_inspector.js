(() => {
  "use strict";

  const SF_COLORS = {
    intro: "#3b82f6",
    verse: "#10b981",
    "pre-chorus": "#eab308",
    chorus: "#ef4444",
    bridge: "#a855f7",
    inst: "#06b6d4",
    outro: "#64748b",
    silence: "#334155",
  };

  const MAJOR_COLORS = {
    stream: "#0284c7",
    chordstream: "#059669",
    jacks: "#d97706",
    auto: "#475569",
  };

  const TRACKS = {
    axis: { y: 0, h: 24 },
    sfRaw: { y: 26, h: 56 },
    refined: { y: 88, h: 68 },
    nps: { y: 164, h: 112 },
    fft: { y: 284, h: 148 },
    totalH: 438,
  };

  const LABEL_PAD_LEFT = 86;
  const PAD_RIGHT = 14;

  const state = {
    charts: [],
    selectedChartId: null,
    data: null,
    zoom: 1,
    activeSectionIdx: -1,
    hoverSec: null,
    filter: { type: "all", val: "" },
    specOffscreen: null,
    rafId: null,
  };

  // DOM refs
  const el = {
    healthBadge: document.getElementById("healthBadge"),
    songSummary: document.getElementById("songSummary"),
    searchInput: document.getElementById("searchInput"),
    sfOnlyCheck: document.getElementById("sfOnlyCheck"),
    randomBtn: document.getElementById("randomBtn"),
    listCount: document.getElementById("listCount"),
    chartList: document.getElementById("chartList"),
    playPauseBtn: document.getElementById("playPauseBtn"),
    stopBtn: document.getElementById("stopBtn"),
    prevSecBtn: document.getElementById("prevSecBtn"),
    nextSecBtn: document.getElementById("nextSecBtn"),
    loopSectionCheck: document.getElementById("loopSectionCheck"),
    rateSelect: document.getElementById("rateSelect"),
    volumeSlider: document.getElementById("volumeSlider"),
    showSpecCheck: document.getElementById("showSpecCheck"),
    showSsmCheck: document.getElementById("showSsmCheck"),
    showSfProbsCheck: document.getElementById("showSfProbsCheck"),
    timeReadout: document.getElementById("timeReadout"),
    activeSectionReadout: document.getElementById("activeSectionReadout"),
    statsReadout: document.getElementById("statsReadout"),
    timelineScroll: document.getElementById("timelineScroll"),
    canvas: document.getElementById("timelineCanvas"),
    loadingOverlay: document.getElementById("loadingOverlay"),
    hoverTooltip: document.getElementById("hoverTooltip"),
    sectionTableBody: document.getElementById("sectionTableBody"),
    audio: document.getElementById("audioEl"),
  };

  const ctx = el.canvas.getContext("2d");

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "00:00.00";
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function canvasPlotWidth() {
    const base = Math.max(760, el.timelineScroll.clientWidth - 2);
    return Math.round(base * state.zoom);
  }

  function secToX(sec) {
    const dur = Math.max(1e-3, state.data?.duration_sec || 1);
    const w = canvasPlotWidth() - LABEL_PAD_LEFT - PAD_RIGHT;
    return LABEL_PAD_LEFT + (Math.max(0, Math.min(dur, sec)) / dur) * w;
  }

  function xToSec(x) {
    const dur = Math.max(1e-3, state.data?.duration_sec || 1);
    const w = canvasPlotWidth() - LABEL_PAD_LEFT - PAD_RIGHT;
    return Math.max(0, Math.min(dur, ((x - LABEL_PAD_LEFT) / Math.max(1, w)) * dur));
  }

  function findSectionAtTime(sec) {
    const secs = state.data?.refined_sections || [];
    for (let i = 0; i < secs.length; i++) {
      if (sec >= secs[i].start_sec && sec < secs[i].end_sec) return i;
    }
    return secs.length > 0 && sec >= secs[secs.length - 1].start_sec ? secs.length - 1 : -1;
  }

  function findRawSfAtTime(sec) {
    const segs = state.data?.songformer?.raw_segments || [];
    for (const s of segs) {
      if (sec >= s.start_sec && sec < s.end_sec) return s;
    }
    return null;
  }

  function sampleSeries(times, values, sec) {
    if (!times || !values || times.length === 0) return 0;
    let lo = 0;
    let hi = times.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (times[mid] < sec) lo = mid + 1;
      else hi = mid;
    }
    return values[lo] ?? 0;
  }

  function buildSpectrogramOffscreen(fft) {
    state.specOffscreen = null;
    if (!fft || !fft.spec_mel24_u8 || !fft.spec_times_sec || fft.spec_times_sec.length === 0) return;
    const nT = fft.spec_times_sec.length;
    const nB = fft.spec_n_bins || 24;
    const off = document.createElement("canvas");
    off.width = nT;
    off.height = nB;
    const octx = off.getContext("2d");
    const img = octx.createImageData(nT, nB);
    const raw = fft.spec_mel24_u8;
    for (let t = 0; t < nT; t++) {
      for (let b = 0; b < nB; b++) {
        const v = raw[t * nB + b] || 0;
        const y = nB - 1 - b; // low freq at bottom, high freq at top
        const p = (y * nT + t) * 4;
        // Subtle dark blue -> cyan -> warm amber intensity map
        img.data[p] = Math.min(255, Math.round(v * 0.45 + Math.max(0, v - 150) * 1.4));
        img.data[p + 1] = Math.min(255, Math.round(v * 0.58));
        img.data[p + 2] = Math.min(255, Math.round(28 + v * 0.72));
        img.data[p + 3] = 175;
      }
    }
    octx.putImageData(img, 0, 0);
    state.specOffscreen = off;
  }

  function drawHatch(c, x, y, w, h) {
    c.save();
    c.beginPath();
    c.rect(x, y, w, h);
    c.clip();
    c.strokeStyle = "rgba(148, 163, 184, 0.28)";
    c.lineWidth = 1;
    for (let dx = -h; dx < w + h; dx += 8) {
      c.beginPath();
      c.moveTo(x + dx, y + h);
      c.lineTo(x + dx + h, y);
      c.stroke();
    }
    c.restore();
  }

  function drawTrackLabel(y, h, line1, line2) {
    ctx.fillStyle = "#121722";
    ctx.fillRect(0, y, LABEL_PAD_LEFT - 2, h);
    ctx.strokeStyle = "#263042";
    ctx.beginPath();
    ctx.moveTo(LABEL_PAD_LEFT - 1, y);
    ctx.lineTo(LABEL_PAD_LEFT - 1, y + h);
    ctx.stroke();

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(line1, LABEL_PAD_LEFT - 8, y + h * (line2 ? 0.38 : 0.5));
    if (line2) {
      ctx.fillStyle = "#7c8aa3";
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText(line2, LABEL_PAD_LEFT - 8, y + h * 0.68);
    }
  }

  function renderTimeline() {
    const cssW = canvasPlotWidth();
    const cssH = TRACKS.totalH;
    const dpr = window.devicePixelRatio || 1;
    if (el.canvas.width !== Math.round(cssW * dpr) || el.canvas.height !== Math.round(cssH * dpr)) {
      el.canvas.width = Math.round(cssW * dpr);
      el.canvas.height = Math.round(cssH * dpr);
      el.canvas.style.width = `${cssW}px`;
      el.canvas.style.height = `${cssH}px`;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b0e14";
    ctx.fillRect(0, 0, cssW, cssH);

    if (!state.data) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("请从左侧选择一首谱面加载分析", cssW / 2, cssH / 2);
      return;
    }

    const dur = Math.max(1e-3, state.data.duration_sec);
    const plotX = LABEL_PAD_LEFT;
    const plotW = cssW - LABEL_PAD_LEFT - PAD_RIGHT;

    // 1. Time Axis
    ctx.fillStyle = "#121722";
    ctx.fillRect(0, TRACKS.axis.y, cssW, TRACKS.axis.h);
    const stepCandidates = [1, 2, 5, 10, 15, 30, 60];
    const targetTicks = Math.max(6, Math.floor(plotW / 80));
    const tickStep = stepCandidates.find((s) => dur / s <= targetTicks) || 60;
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let t = 0; t <= dur + 0.01; t += tickStep) {
      const x = secToX(t);
      ctx.strokeStyle = "#1f2937";
      ctx.beginPath();
      ctx.moveTo(x, TRACKS.axis.h);
      ctx.lineTo(x, cssH);
      ctx.stroke();

      const mm = Math.floor(t / 60);
      const ss = Math.floor(t % 60);
      ctx.fillText(`${mm}:${String(ss).padStart(2, "0")}`, x, 12);
    }

    // 2. Track 1 — Raw SongFormer 8-Class + boundary_prob (+ optional stacked probs)
    const sfTr = TRACKS.sfRaw;
    drawTrackLabel(sfTr.y, sfTr.h, "SongFormer", "原始8类+边界");
    ctx.fillStyle = "#111622";
    ctx.fillRect(plotX, sfTr.y, plotW, sfTr.h);

    const sf = state.data.songformer;
    if (sf && sf.raw_segments) {
      if (el.showSfProbsCheck.checked && sf.section_probs && sf.section_probs.length > 1) {
        const labels = sf.labels;
        const fTimes = sf.frame_times_sec;
        for (let i = 0; i < fTimes.length - 1; i++) {
          const x0 = secToX(fTimes[i]);
          const x1 = secToX(fTimes[i + 1]);
          let accY = sfTr.y + sfTr.h;
          const row = sf.section_probs[i];
          for (let c = 0; c < labels.length; c++) {
            const ph = (row[c] || 0) * sfTr.h;
            if (ph < 0.5) continue;
            ctx.fillStyle = SF_COLORS[labels[c]] || "#64748b";
            ctx.globalAlpha = 0.72;
            ctx.fillRect(x0, accY - ph, Math.max(1, x1 - x0), ph);
            accY -= ph;
          }
        }
        ctx.globalAlpha = 1.0;
      } else {
        for (const seg of sf.raw_segments) {
          const x0 = secToX(seg.start_sec);
          const x1 = secToX(seg.end_sec);
          const bw = Math.max(1, x1 - x0);
          ctx.fillStyle = SF_COLORS[seg.label] || "#64748b";
          ctx.globalAlpha = 0.38;
          ctx.fillRect(x0, sfTr.y + 2, bw - 1, sfTr.h - 4);
          ctx.globalAlpha = 1.0;
          ctx.strokeStyle = SF_COLORS[seg.label] || "#94a3b8";
          ctx.strokeRect(x0 + 0.5, sfTr.y + 2.5, Math.max(1, bw - 2), sfTr.h - 5);
          if (bw >= 34) {
            ctx.fillStyle = "#f1f5f9";
            ctx.font = "600 11px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(seg.label, x0 + bw / 2, sfTr.y + sfTr.h * 0.42);
            if (bw >= 56) {
              ctx.fillStyle = "#cbd5e1";
              ctx.font = "10px ui-monospace, monospace";
              ctx.fillText(`${seg.duration_sec.toFixed(1)}s`, x0 + bw / 2, sfTr.y + sfTr.h * 0.72);
            }
          }
        }
      }
      // Boundary prob curve overlay
      if (sf.boundary_prob && sf.frame_times_sec) {
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let i = 0; i < sf.frame_times_sec.length; i++) {
          const x = secToX(sf.frame_times_sec[i]);
          const y = sfTr.y + sfTr.h - 3 - (sf.boundary_prob[i] || 0) * (sfTr.h - 8);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.lineWidth = 1;
      }
    } else {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("该曲目未预提取 SongFormer 缓存（勾选左侧“仅已提取 SongFormer”可看完整 60 首样本）", plotX + plotW / 2, sfTr.y + sfTr.h / 2);
    }

    // 3. Track 2 — Final Post-Processed Sections (Snapped + EDM Sub-split + REST + Per-Section MMA)
    const refTr = TRACKS.refined;
    drawTrackLabel(refTr.y, refTr.h, "最终段落", "REST+键型");
    ctx.fillStyle = "#111622";
    ctx.fillRect(plotX, refTr.y, plotW, refTr.h);

    const refined = state.data.refined_sections || [];
    for (let i = 0; i < refined.length; i++) {
      const s = refined[i];
      const x0 = secToX(s.start_sec);
      const x1 = secToX(s.end_sec);
      const bw = Math.max(2, x1 - x0);
      const isAct = i === state.activeSectionIdx;

      if (s.is_rest) {
        ctx.fillStyle = "#1e2532";
        ctx.fillRect(x0, refTr.y + 3, bw - 1, refTr.h - 6);
        drawHatch(ctx, x0, refTr.y + 3, bw - 1, refTr.h - 6);
        ctx.strokeStyle = isAct ? "#ffffff" : "#94a3b8";
        ctx.lineWidth = isAct ? 2 : 1;
        ctx.strokeRect(x0 + 0.5, refTr.y + 3.5, Math.max(1, bw - 2), refTr.h - 7);
      } else {
        const col = MAJOR_COLORS[s.sec_major || "auto"] || MAJOR_COLORS.auto;
        ctx.fillStyle = col;
        ctx.globalAlpha = isAct ? 0.62 : 0.36;
        ctx.fillRect(x0, refTr.y + 3, bw - 1, refTr.h - 6);
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = isAct ? "#ffffff" : col;
        ctx.lineWidth = isAct ? 2 : 1;
        ctx.strokeRect(x0 + 0.5, refTr.y + 3.5, Math.max(1, bw - 2), refTr.h - 7);
        // Magenta top bar for +tech
        if (s.sec_tech) {
          ctx.fillStyle = "#f43f5e";
          ctx.fillRect(x0 + 1, refTr.y + 3, Math.max(1, bw - 3), 4);
        }
      }
      ctx.lineWidth = 1;

      // EDM sub-split dashed orange marker on left edge
      if (s.snap_start_source === "edm_subsplit" || s.snap_start_source === "edm_drop_step") {
        ctx.save();
        ctx.strokeStyle = "#fb923c";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(x0, refTr.y);
        ctx.lineTo(x0, TRACKS.fft.y + TRACKS.fft.h);
        ctx.stroke();
        ctx.restore();
      }

      // Text label inside block
      if (bw >= 30) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0 + 2, refTr.y + 4, bw - 4, refTr.h - 8);
        ctx.clip();
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const cx = x0 + bw / 2;
        if (s.is_rest) {
          ctx.fillStyle = "#e2e8f0";
          ctx.font = "700 11px system-ui, sans-serif";
          ctx.fillText("REST", cx, refTr.y + refTr.h * 0.38);
          if (bw >= 54) {
            ctx.fillStyle = "#94a3b8";
            ctx.font = "10px ui-monospace, monospace";
            ctx.fillText(`${s.mean_nps.toFixed(1)} nps`, cx, refTr.y + refTr.h * 0.70);
          }
        } else {
          ctx.fillStyle = "#f8fafc";
          ctx.font = "700 11px system-ui, sans-serif";
          ctx.fillText(s.style_label, cx, refTr.y + refTr.h * 0.38);
          if (bw >= 58) {
            ctx.fillStyle = "#dbeafe";
            ctx.font = "10px ui-monospace, monospace";
            ctx.fillText(`#${s.index + 1} · ${s.mean_nps.toFixed(1)} NPS`, cx, refTr.y + refTr.h * 0.70);
          }
        }
        ctx.restore();
      }
    }

    // 4. Track 3 — Human Chart NPS Curve
    const npsTr = TRACKS.nps;
    const nps = state.data.nps;
    const maxNps = Math.max(8, (nps.max_nps || 10) * 1.12);
    drawTrackLabel(npsTr.y, npsTr.h, "谱面 NPS", `顶=${maxNps.toFixed(0)}`);
    ctx.fillStyle = "#0e131d";
    ctx.fillRect(plotX, npsTr.y, plotW, npsTr.h);

    // Subtle shaded background for REST sections across NPS & FFT tracks!
    for (const s of refined) {
      if (!s.is_rest) continue;
      const rx0 = secToX(s.start_sec);
      const rx1 = secToX(s.end_sec);
      ctx.fillStyle = "rgba(148, 163, 184, 0.08)";
      ctx.fillRect(rx0, npsTr.y, rx1 - rx0, npsTr.h);
      ctx.fillRect(rx0, TRACKS.fft.y, rx1 - rx0, TRACKS.fft.h);
    }

    const npsToY = (v) => npsTr.y + npsTr.h - 4 - (Math.min(maxNps, Math.max(0, v)) / maxNps) * (npsTr.h - 10);

    // Active median & 25% REST threshold lines
    const medY = npsToY(nps.active_median_nps);
    const restY = npsToY(nps.rest_threshold_nps);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
    ctx.beginPath();
    ctx.moveTo(plotX, medY);
    ctx.lineTo(plotX + plotW, medY);
    ctx.stroke();

    ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
    ctx.beginPath();
    ctx.moveTo(plotX, restY);
    ctx.lineTo(plotX + plotW, restY);
    ctx.stroke();
    ctx.restore();

    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillStyle = "rgba(226, 232, 240, 0.65)";
    ctx.fillText(`中位 ${nps.active_median_nps.toFixed(1)}`, plotX + 4, Math.max(npsTr.y + 12, medY - 2));
    ctx.fillStyle = "rgba(251, 191, 36, 0.85)";
    ctx.fillText(`REST 25% (${nps.rest_threshold_nps.toFixed(1)})`, plotX + 4, Math.min(npsTr.y + npsTr.h - 2, restY - 2));

    // Filled 1s NPS curve
    if (nps.times_sec.length > 1) {
      ctx.beginPath();
      ctx.moveTo(secToX(nps.times_sec[0]), npsTr.y + npsTr.h - 4);
      for (let i = 0; i < nps.times_sec.length; i++) {
        ctx.lineTo(secToX(nps.times_sec[i]), npsToY(nps.nps_1s[i]));
      }
      ctx.lineTo(secToX(nps.times_sec[nps.times_sec.length - 1]), npsTr.y + npsTr.h - 4);
      ctx.closePath();
      ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
      ctx.fill();

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < nps.times_sec.length; i++) {
        const x = secToX(nps.times_sec[i]);
        const y = npsToY(nps.nps_1s[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // 2s smooth curve (used by EDM sub-splitter)
      ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < nps.times_sec.length; i++) {
        const x = secToX(nps.times_sec[i]);
        const y = npsToY(nps.nps_2s[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // 5. Track 4 — Audio FFT Multi-Band Curves + Optional Spectrogram + Audio-SSM Novelty
    const fftTr = TRACKS.fft;
    drawTrackLabel(fftTr.y, fftTr.h, "音频 FFT", "低/中/高+RMS");
    ctx.fillStyle = "#0e131d";
    ctx.fillRect(plotX, fftTr.y, plotW, fftTr.h);

    if (el.showSpecCheck.checked && state.specOffscreen) {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(state.specOffscreen, plotX, fftTr.y + 2, plotW, fftTr.h - 4);
      ctx.restore();
    }

    // Audio-SSM bar novelty spikes
    if (el.showSsmCheck.checked && state.data.ssm && state.data.ssm.bar_times_sec) {
      const bt = state.data.ssm.bar_times_sec;
      const bn = state.data.ssm.bar_novelty;
      ctx.strokeStyle = "rgba(192, 132, 252, 0.65)";
      ctx.lineWidth = 1.5;
      for (let i = 0; i < bt.length; i++) {
        if ((bn[i] || 0) < 1.2) continue;
        const x = secToX(bt[i]);
        const h = Math.min(1.0, bn[i] / 4.0) * (fftTr.h - 10);
        ctx.beginPath();
        ctx.moveTo(x, fftTr.y + fftTr.h - 2);
        ctx.lineTo(x, fftTr.y + fftTr.h - 2 - h);
        ctx.stroke();
      }
      ctx.lineWidth = 1;
    }

    const fft = state.data.fft;
    const val01ToY = (v) => fftTr.y + fftTr.h - 6 - Math.min(1, Math.max(0, v)) * (fftTr.h - 14);
    const drawCurve = (times, vals, color, lw) => {
      if (!times || times.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      for (let i = 0; i < times.length; i++) {
        const x = secToX(times[i]);
        const y = val01ToY(vals[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };

    if (fft && fft.times_sec) {
      const rmsNorm = fft.rms_db.map((db) => Math.max(0, Math.min(1, (db + 48) / 44)));
      drawCurve(fft.times_sec, fft.fft_low, "#fb7185", 1.5);
      drawCurve(fft.times_sec, fft.fft_mid, "#4ade80", 1.35);
      drawCurve(fft.times_sec, fft.fft_high, "#60a5fa", 1.25);
      drawCurve(fft.times_sec, rmsNorm, "rgba(248, 250, 252, 0.88)", 1.4);
    }

    // 6. Vertical hover crosshair
    if (state.hoverSec !== null) {
      const hx = secToX(state.hoverSec);
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, TRACKS.axis.h);
      ctx.lineTo(hx, cssH);
      ctx.stroke();
      ctx.restore();
    }

    // 7. Live Playhead
    const curT = el.audio.currentTime || 0;
    const px = secToX(curT);
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, cssH);
    ctx.stroke();
    ctx.fillStyle = "#f43f5e";
    ctx.beginPath();
    ctx.moveTo(px - 5, 0);
    ctx.lineTo(px + 5, 0);
    ctx.lineTo(px, 8);
    ctx.closePath();
    ctx.fill();
    ctx.lineWidth = 1;
  }

  function updateReadouts() {
    if (!state.data) return;
    const curT = el.audio.currentTime || 0;
    const dur = state.data.duration_sec || 0;
    el.timeReadout.textContent = `${fmtTime(curT)} / ${fmtTime(dur)}`;

    const idx = findSectionAtTime(curT);
    if (idx !== state.activeSectionIdx) {
      state.activeSectionIdx = idx;
      highlightActiveTableRow(idx);
    }
    if (idx >= 0) {
      const s = state.data.refined_sections[idx];
      const npsNow = sampleSeries(state.data.nps.times_sec, state.data.nps.nps_1s, curT);
      el.activeSectionReadout.textContent =
        `当前段 #${s.index + 1}: [${s.sf_label} → ${s.style_label}] (${fmtTime(s.start_sec)}–${fmtTime(s.end_sec)}) · 瞬时NPS ${npsNow.toFixed(1)}`;
    } else {
      el.activeSectionReadout.textContent = "点击时间轴任意段落或波形即可播放";
    }
  }

  function startRafLoop() {
    if (state.rafId !== null) return;
    const tick = () => {
      if (state.data && el.loopSectionCheck.checked && state.activeSectionIdx >= 0 && !el.audio.paused) {
        const s = state.data.refined_sections[state.activeSectionIdx];
        if (s && el.audio.currentTime >= s.end_sec - 0.03) {
          el.audio.currentTime = s.start_sec;
        }
      }
      updateReadouts();
      renderTimeline();
      if (!el.audio.paused) {
        state.rafId = requestAnimationFrame(tick);
      } else {
        state.rafId = null;
      }
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function playAt(sec, sectionIdx = -1) {
    if (!state.data) return;
    const target = Math.max(0, Math.min(state.data.duration_sec - 0.05, sec));
    if (sectionIdx >= 0) {
      state.activeSectionIdx = sectionIdx;
      highlightActiveTableRow(sectionIdx);
    } else {
      state.activeSectionIdx = findSectionAtTime(target);
      highlightActiveTableRow(state.activeSectionIdx);
    }
    el.audio.currentTime = target;
    el.audio.playbackRate = Number(el.rateSelect.value || 1);
    el.audio.volume = Number(el.volumeSlider.value || 0.8);
    el.audio.play().catch(() => {});
    el.playPauseBtn.textContent = "⏸ 暂停";
    updateReadouts();
    renderTimeline();
    startRafLoop();
  }

  function jumpToSection(idx) {
    const secs = state.data?.refined_sections || [];
    if (idx < 0 || idx >= secs.length) return;
    playAt(secs[idx].start_sec, idx);
    // Scroll timeline gently if zoomed in and offscreen
    const sx = secToX(secs[idx].start_sec);
    if (sx < el.timelineScroll.scrollLeft || sx > el.timelineScroll.scrollLeft + el.timelineScroll.clientWidth - 80) {
      el.timelineScroll.scrollLeft = Math.max(0, sx - 120);
    }
  }

  function highlightActiveTableRow(idx) {
    for (const tr of el.sectionTableBody.querySelectorAll("tr")) {
      tr.classList.toggle("active-row", Number(tr.dataset.secIdx) === idx);
    }
  }

  function renderSectionTable() {
    const secs = state.data?.refined_sections || [];
    if (secs.length === 0) {
      el.sectionTableBody.innerHTML = '<tr><td colspan="10" class="empty-cell">当前谱面无 SongFormer 分段数据</td></tr>';
      return;
    }
    const rowsHtml = secs
      .map((s) => {
        const snapInfo =
          s.snap_start_source === "edm_subsplit"
            ? '<span class="badge badge-edm">✂ EDM 稀疏/Drop切分</span>'
            : s.snap_start_source === "edm_drop_step"
            ? '<span class="badge badge-edm">✂ EDM 能量跳变切分</span>'
            : `${escapeHtml(s.snap_start_source)} (${s.snap_start_delta_sec >= 0 ? "+" : ""}${s.snap_start_delta_sec.toFixed(2)}s)`;

        const restCell = s.is_rest
          ? `<span class="badge badge-rest">REST</span> <span class="hint-text">${escapeHtml(s.rest_reason || "")}</span>`
          : '<span class="hint-text">活跃段</span>';

        let styleBadge = '<span class="badge badge-muted">auto</span>';
        if (s.is_rest) {
          styleBadge = '<span class="badge badge-rest">REST (休息段)</span>';
        } else if (s.sec_mode === "style" && s.sec_major) {
          const mCls = `badge-${s.sec_major}`;
          const base = s.sec_subtype ? `${s.sec_major}/${s.sec_subtype}` : s.sec_major;
          styleBadge = `<span class="badge ${mCls}">${escapeHtml(base)}</span>` + (s.sec_tech ? ' <span class="badge badge-tech">+tech</span>' : "");
        }

        return `
          <tr data-sec-idx="${s.index}" class="${s.is_rest ? "rest-row" : ""}">
            <td class="mono">${s.index + 1}</td>
            <td><button type="button" class="btn btn-xs play-sec-btn" data-sec-idx="${s.index}" aria-label="播放第 ${s.index + 1} 段">▶</button></td>
            <td class="mono">${fmtTime(s.start_sec)} – ${fmtTime(s.end_sec)} (${s.duration_sec.toFixed(1)}s)</td>
            <td><span class="badge badge-muted">${escapeHtml(s.sf_label)}</span></td>
            <td>${snapInfo}</td>
            <td class="mono">${s.mean_nps.toFixed(1)} (${Math.round(s.density_ratio_vs_median * 100)}%)</td>
            <td class="mono">${Math.round(s.note_span_coverage * 100)}% / ${s.max_empty_gap_sec.toFixed(1)}s</td>
            <td>${restCell}</td>
            <td class="mono">${escapeHtml(s.mma_rc_category || "-")}</td>
            <td>${styleBadge}</td>
          </tr>
        `;
      })
      .join("");
    el.sectionTableBody.innerHTML = rowsHtml;
  }

  function renderChartList() {
    el.listCount.textContent = `共 ${state.charts.length} 首谱面`;
    if (state.charts.length === 0) {
      el.chartList.innerHTML = '<li class="empty-cell">无匹配谱面</li>';
      return;
    }
    el.chartList.innerHTML = state.charts
      .map((c) => {
        const sel = c.chart_id === state.selectedChartId ? "selected" : "";
        const mCls = c.v43_major ? `badge-${c.v43_major}` : "badge-muted";
        return `
          <li>
            <button type="button" class="chart-item ${sel}" data-chart-id="${escapeHtml(c.chart_id)}">
              <div class="chart-title" title="${escapeHtml(c.artist)} - ${escapeHtml(c.title)} [${escapeHtml(c.version)}]">
                ${escapeHtml(c.artist)} - ${escapeHtml(c.title)} [${escapeHtml(c.version)}]
              </div>
              <div class="chart-meta">
                ${c.has_structure ? '<span class="badge badge-sf">SF</span>' : ""}
                ${c.is_edm ? '<span class="badge badge-edm">EDM</span>' : ""}
                <span class="badge ${mCls}">${escapeHtml(c.v43_label)}</span>
                <span class="mono">${c.sunny_sr.toFixed(2)}★</span>
                <span>${escapeHtml(c.source_tier)}</span>
              </div>
            </button>
          </li>
        `;
      })
      .join("");
  }

  async function fetchCharts() {
    const params = new URLSearchParams();
    if (el.searchInput.value.trim()) params.set("q", el.searchInput.value.trim());
    params.set("has_sf_only", el.sfOnlyCheck.checked ? "true" : "false");
    if (state.filter.type === "edm") params.set("edm_only", "true");
    if (state.filter.type === "tier") params.set("tier", state.filter.val);
    if (state.filter.type === "major") params.set("major", state.filter.val);
    params.set("limit", "200");

    const resp = await fetch(`/api/charts?${params.toString()}`);
    const json = await resp.json();
    state.charts = json.charts || [];
    renderChartList();
  }

  async function loadChart(chartId) {
    if (!chartId) return;
    state.selectedChartId = chartId;
    renderChartList();
    el.audio.pause();
    el.playPauseBtn.textContent = "▶ 播放";
    el.loadingOverlay.classList.remove("hidden");

    try {
      const resp = await fetch(`/api/chart/${encodeURIComponent(chartId)}/analysis`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.data = data;
      state.activeSectionIdx = -1;
      buildSpectrogramOffscreen(data.fft);

      el.audio.src = data.audio_url;
      el.audio.load();
      el.playPauseBtn.disabled = false;
      el.stopBtn.disabled = false;
      el.prevSecBtn.disabled = false;
      el.nextSecBtn.disabled = false;

      const m = data.meta;
      const st = data.stats;
      el.songSummary.textContent =
        `${m.artist} - ${m.title} [${m.version}] · ${m.sunny_sr.toFixed(2)}★ · ${m.dominant_bpm} BPM · 全局: ${m.v43_label}`;
      el.statsReadout.textContent =
        `SF原始 ${st.raw_sf_count} 段 → 最终 ${st.refined_count} 段（REST ${st.rest_count} / EDM二次切分 ${st.edm_subsplit_count} / MMA键型 ${st.mma_labeled_count}）`;

      renderSectionTable();
      updateReadouts();
      renderTimeline();
    } catch (err) {
      el.songSummary.textContent = `加载失败: ${err.message}`;
    } finally {
      el.loadingOverlay.classList.add("hidden");
    }
  }

  // Event bindings
  el.chartList.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".chart-item");
    if (btn) loadChart(btn.dataset.chartId);
  });

  el.sectionTableBody.addEventListener("click", (ev) => {
    const tr = ev.target.closest("tr[data-sec-idx]");
    if (tr) jumpToSection(Number(tr.dataset.secIdx));
  });

  let searchTimer = null;
  el.searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(fetchCharts, 180);
  });
  el.sfOnlyCheck.addEventListener("change", fetchCharts);

  for (const chip of document.querySelectorAll(".chip")) {
    chip.addEventListener("click", () => {
      for (const c of document.querySelectorAll(".chip")) c.classList.remove("active");
      chip.classList.add("active");
      state.filter = { type: chip.dataset.filterType || "all", val: chip.dataset.val || "" };
      fetchCharts();
    });
  }

  el.randomBtn.addEventListener("click", () => {
    if (state.charts.length === 0) return;
    const pick = state.charts[Math.floor(Math.random() * state.charts.length)];
    loadChart(pick.chart_id);
  });

  el.playPauseBtn.addEventListener("click", () => {
    if (!state.data) return;
    if (el.audio.paused) {
      el.audio.playbackRate = Number(el.rateSelect.value || 1);
      el.audio.volume = Number(el.volumeSlider.value || 0.8);
      el.audio.play().catch(() => {});
      el.playPauseBtn.textContent = "⏸ 暂停";
      startRafLoop();
    } else {
      el.audio.pause();
      el.playPauseBtn.textContent = "▶ 播放";
    }
  });

  el.stopBtn.addEventListener("click", () => {
    el.audio.pause();
    el.audio.currentTime = 0;
    el.playPauseBtn.textContent = "▶ 播放";
    updateReadouts();
    renderTimeline();
  });

  el.prevSecBtn.addEventListener("click", () => {
    const secs = state.data?.refined_sections || [];
    if (!secs.length) return;
    const cur = state.activeSectionIdx >= 0 ? state.activeSectionIdx : 0;
    jumpToSection(Math.max(0, cur - 1));
  });

  el.nextSecBtn.addEventListener("click", () => {
    const secs = state.data?.refined_sections || [];
    if (!secs.length) return;
    const cur = state.activeSectionIdx >= 0 ? state.activeSectionIdx : -1;
    jumpToSection(Math.min(secs.length - 1, cur + 1));
  });

  el.rateSelect.addEventListener("change", () => {
    el.audio.playbackRate = Number(el.rateSelect.value || 1);
  });
  el.volumeSlider.addEventListener("input", () => {
    el.audio.volume = Number(el.volumeSlider.value || 0.8);
  });

  for (const btn of document.querySelectorAll(".zoom-btn")) {
    btn.addEventListener("click", () => {
      for (const b of document.querySelectorAll(".zoom-btn")) b.classList.remove("active");
      btn.classList.add("active");
      state.zoom = Number(btn.dataset.zoom || 1);
      renderTimeline();
    });
  }

  for (const chk of [el.showSpecCheck, el.showSsmCheck, el.showSfProbsCheck]) {
    chk.addEventListener("change", renderTimeline);
  }

  el.audio.addEventListener("ended", () => {
    el.playPauseBtn.textContent = "▶ 播放";
    updateReadouts();
    renderTimeline();
  });
  el.audio.addEventListener("pause", () => {
    el.playPauseBtn.textContent = "▶ 播放";
  });
  el.audio.addEventListener("play", () => {
    el.playPauseBtn.textContent = "⏸ 暂停";
    startRafLoop();
  });

  // Canvas click -> play clicked section (if clicking on SF or Refined track) OR seek exact timestamp (on NPS/FFT/Axis)
  el.canvas.addEventListener("click", (ev) => {
    if (!state.data) return;
    const rect = el.canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    if (x < LABEL_PAD_LEFT) return;
    const sec = xToSec(x);

    if (y >= TRACKS.refined.y && y <= TRACKS.refined.y + TRACKS.refined.h) {
      const idx = findSectionAtTime(sec);
      if (idx >= 0) {
        jumpToSection(idx);
        return;
      }
    } else if (y >= TRACKS.sfRaw.y && y <= TRACKS.sfRaw.y + TRACKS.sfRaw.h) {
      const rawSeg = findRawSfAtTime(sec);
      if (rawSeg) {
        playAt(rawSeg.start_sec);
        return;
      }
    }
    playAt(sec);
  });

  el.canvas.addEventListener("mousemove", (ev) => {
    if (!state.data) return;
    const rect = el.canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    if (x < LABEL_PAD_LEFT) {
      state.hoverSec = null;
      el.hoverTooltip.classList.add("hidden");
      renderTimeline();
      return;
    }
    const sec = xToSec(x);
    state.hoverSec = sec;
    renderTimeline();

    const sfRaw = findRawSfAtTime(sec);
    const refIdx = findSectionAtTime(sec);
    const ref = refIdx >= 0 ? state.data.refined_sections[refIdx] : null;
    const nps1 = sampleSeries(state.data.nps.times_sec, state.data.nps.nps_1s, sec);
    const rmsDb = sampleSeries(state.data.fft.times_sec, state.data.fft.rms_db, sec);
    const fLow = sampleSeries(state.data.fft.times_sec, state.data.fft.fft_low, sec);
    const fMid = sampleSeries(state.data.fft.times_sec, state.data.fft.fft_mid, sec);
    const fHigh = sampleSeries(state.data.fft.times_sec, state.data.fft.fft_high, sec);

    let html = `<div><strong class="mono">${fmtTime(sec)}</strong> · NPS: <strong>${nps1.toFixed(1)}</strong> · RMS: ${rmsDb.toFixed(1)} dB</div>`;
    html += `<div>FFT 低/中/高: ${(fLow * 100).toFixed(0)}% / ${(fMid * 100).toFixed(0)}% / ${(fHigh * 100).toFixed(0)}%</div>`;
    if (sfRaw) {
      html += `<div>SF 原始: <strong>${escapeHtml(sfRaw.label)}</strong> (${fmtTime(sfRaw.start_sec)}–${fmtTime(sfRaw.end_sec)})</div>`;
    }
    if (ref) {
      html += `<div>最终段 #${ref.index + 1}: <strong>${escapeHtml(ref.style_label)}</strong> (${escapeHtml(ref.snap_start_source)})</div>`;
      if (ref.is_rest) html += `<div>REST 原因: ${escapeHtml(ref.rest_reason || "")}</div>`;
      else if (ref.mma_rc_category) html += `<div>MMA 原始: ${escapeHtml(ref.mma_rc_category)}</div>`;
    }

    el.hoverTooltip.innerHTML = html;
    el.hoverTooltip.classList.remove("hidden");
    const tx = Math.min(window.innerWidth - 350, ev.clientX + 14);
    const ty = Math.min(window.innerHeight - 130, ev.clientY + 14);
    el.hoverTooltip.style.left = `${Math.max(8, tx)}px`;
    el.hoverTooltip.style.top = `${Math.max(8, ty)}px`;
  });

  el.canvas.addEventListener("mouseleave", () => {
    state.hoverSec = null;
    el.hoverTooltip.classList.add("hidden");
    renderTimeline();
  });

  window.addEventListener("resize", () => renderTimeline());

  // Keyboard shortcuts (ignore when typing in search input)
  window.addEventListener("keydown", (ev) => {
    if (ev.target && ["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      el.playPauseBtn.click();
    } else if (ev.key === "[") {
      el.prevSecBtn.click();
    } else if (ev.key === "]") {
      el.nextSecBtn.click();
    } else if (ev.key.toLowerCase() === "l") {
      el.loopSectionCheck.checked = !el.loopSectionCheck.checked;
    }
  });

  // Boot
  async function init() {
    try {
      const h = await (await fetch("/api/health")).json();
      el.healthBadge.textContent = `已缓存 SF: ${h.structure_cached_songs} 曲 (${h.rc_charts_with_structure} 谱) / 全库 ${h.rc_charts_with_audio} RC 谱`;
      await fetchCharts();
      if (state.charts.length > 0) {
        await loadChart(state.charts[0].chart_id);
      }
    } catch (err) {
      el.healthBadge.textContent = `初始化失败: ${err.message}`;
    }
  }

  init();
})();
