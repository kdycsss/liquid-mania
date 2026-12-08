/**
 * @fileoverview Liquid-Mania v4 Studio frontend controller.
 * Offline zero-CDN ES module coordinating REST inference APIs, reactive shader
 * backdrop, 60fps 4K playfield, interactive waveform/FFT/density scrubber,
 * 8-dim Layer-A SVG Radar HUD, Slot A/B compare, and top-layer history drawer.
 */

import {LiquidBackdropEngine} from '/static/shader.js';
import {ManiaPlayfieldEngine} from '/static/playfield.js';

const POLL_INTERVAL_MS = 800;
const HISTORY_PAGE_SIZE = 20;
const MAX_STYLE_TAGS = 4;
const RADAR_CX = 160;
const RADAR_CY = 150;
const RADAR_RADIUS = 116;

const PIPELINE_STAGES = [
  'queued',
  'timing',
  'demucs',
  'generating',
  'evaluating',
  'packaging',
];

const STAGE_LABELS = {
  queued: 'Queued for GPU inference worker',
  timing: 'Verifying ArrowVortex beat grid',
  demucs: 'Separating 4 audio stems (D1 htdemucs)',
  generating: 'Synthesizing 4K neural chart on GPU',
  evaluating: 'Measuring Sunny SR & Layer-A craft diagnostics',
  packaging: 'Packaging .osz, WAV previews & 4K preview JSON',
  done: 'Synthesis completed cleanly',
  failed: 'Generation failed',
};

const STYLE_PRESETS = [
  {id: 'unk', label: 'Auto / UNK', pos: [], neg: [], cfg: null},
  {
    id: 'tech_mj',
    label: 'Tech + Minijack',
    pos: ['tech', 'minijack'],
    neg: ['stream', 'speed'],
    cfg: 1.8,
  },
  {
    id: 'tech_poly',
    label: 'Tech + Polystream',
    pos: ['tech', 'polystream', 'stream', 'speed'],
    neg: ['chordjack', 'minijack'],
    cfg: 1.6,
  },
  {
    id: 'cj_mj',
    label: 'Chordjack + Minijack',
    pos: ['chordjack', 'minijack'],
    neg: ['stream', 'speed'],
    cfg: 1.6,
  },
  {
    id: 'speed_stream',
    label: 'Speed Stream',
    pos: ['speed', 'stream'],
    neg: ['chordjack', 'minijack', 'tech'],
    cfg: 1.6,
  },
];

/**
 * Clamps a numeric value to [0, 1].
 * @param {number} val
 * @return {number}
 */
function clamp01(val) {
  if (!Number.isFinite(val)) {
    return 0;
  }
  return Math.max(0, Math.min(1, val));
}

/**
 * Formats a ratio [0..1] as a percentage string.
 * @param {number} val
 * @return {string}
 */
function fmtPct(val) {
  return `${(val * 100).toFixed(1)}%`;
}

/**
 * Formats a correlation float with explicit sign.
 * @param {number} val
 * @return {string}
 */
function fmtSigned2(val) {
  const prefix = val > 0 ? '+' : '';
  return `${prefix}${val.toFixed(2)}`;
}

/**
 * Formats active gap beats.
 * @param {number} val
 * @return {string}
 */
function fmtBeats(val) {
  return `${val.toFixed(2)} beats`;
}

/**
 * Formats mechanical loop bars.
 * @param {number} val
 * @return {string}
 */
function fmtBars(val) {
  return `${Math.round(val)} bars`;
}

const RADAR_DIMS = [
  {
    key: 'prec_no_air',
    label: 'Precision',
    format: fmtPct,
    norm: (v) => clamp01(v),
  },
  {
    key: 'recall_skeleton',
    label: 'Recall',
    format: fmtPct,
    norm: (v) => clamp01(v),
  },
  {
    key: 'accent_corr',
    label: 'Accent',
    format: fmtSigned2,
    norm: (v) => clamp01(Math.max(0, v)),
  },
  {
    key: 'layer_consistency',
    label: 'Layer',
    format: fmtPct,
    norm: (v) => clamp01(v),
  },
  {
    key: 'section_consistency',
    label: 'Section',
    format: fmtPct,
    norm: (v) => clamp01(v),
  },
  {
    key: 'pr_corr',
    label: 'PR Corr',
    format: fmtSigned2,
    norm: (v) => clamp01(Math.max(0, v)),
  },
  {
    key: 'max_active_gap_beats',
    label: 'Max Gap',
    format: fmtBeats,
    norm: (v) => clamp01(1 - Math.min(Math.max(0, v), 16) / 16),
  },
  {
    key: 'mechanical_loop_bars',
    label: 'Loops',
    format: fmtBars,
    norm: (v) => clamp01(1 - Math.min(Math.max(0, v), 12) / 12),
  },
];

const REDUCED_MOTION_QUERY = window.matchMedia(
    '(prefers-reduced-motion: reduce)');

/**
 * Generates an RFC 4122 UUID4 using crypto.randomUUID with getRandomValues
 * fallback for non-secure local contexts.
 * @return {string}
 */
function generateUuid4() {
  if (typeof crypto !== 'undefined' &&
      typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  if (typeof crypto !== 'undefined' &&
      typeof crypto.getRandomValues === 'function') {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0'));
  return `${hex.slice(0, 4).join('')}-${hex.slice(4, 6).join('')}-` +
      `${hex.slice(6, 8).join('')}-${hex.slice(8, 10).join('')}-` +
      `${hex.slice(10, 16).join('')}`;
}

/**
 * Formats seconds as MM:SS.t timecode.
 * @param {number} sec
 * @return {string}
 */
function formatTimecode(sec) {
  const safe = Number.isFinite(sec) && sec > 0 ? sec : 0;
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${String(mins).padStart(2, '0')}:` +
      `${String(whole).padStart(2, '0')}.${tenths}`;
}

/**
 * Formats a Difficulty union for compact display.
 * @param {{type: string, tier?: string, value?: number}|null} diff
 * @return {string}
 */
function formatDifficulty(diff) {
  if (!diff) {
    return '--';
  }
  if (diff.type === 'dan') {
    return `Dan ${diff.tier || '--'}`;
  }
  const val = typeof diff.value === 'number' ? diff.value.toFixed(2) : '--';
  return `Sunny ${val}`;
}

/**
 * Formats a snake_case style tag for compact readable chip labels.
 * @param {string} tag
 * @return {string}
 */
function formatTagLabel(tag) {
  return tag.replaceAll('_', ' ');
}

/**
 * Extracts a clean error message from an ErrorEnvelope response payload.
 * @param {*} payload
 * @param {string} fallback
 * @return {string}
 */
function extractErrorMessage(payload, fallback) {
  if (payload && typeof payload === 'object') {
    const err = payload.error;
    if (err && typeof err === 'object' && typeof err.message === 'string') {
      return err.message;
    }
    if (typeof payload.detail === 'string') {
      return payload.detail;
    }
  }
  return fallback;
}

/**
 * Performs a JSON API request and returns parsed data or throws a descriptive
 * Error.
 * @param {string} url
 * @param {!RequestInit=} options
 * @return {!Promise<*>}
 */
async function apiFetchJson(url, options = {}) {
  const response = await fetch(url, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (err) {
    payload = null;
  }
  if (!response.ok) {
    const msg = extractErrorMessage(
        payload,
        `Request failed with status ${response.status}`,
    );
    const error = new Error(msg);
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

/**
 * Main Studio application controller.
 */
class LiquidStudioApp {
  /** Initializes state, DOM bindings, graphics engines, and initial load. */
  constructor() {
    this.dom = this.collectDom();
    this.state = {
      info: null,
      timing: null,
      osuImport: null,
      styleTags: [],
      negativeStyleTags: [],
      isAnalyzing: false,
      isSwitchingModel: false,
      isGenerating: false,
      activePollJobId: null,
      pollTimerId: null,
      jobStartTimeMs: 0,
      currentJob: null,
      currentPreview: null,
      previewCache: new Map(),
      jobCache: new Map(),
      slotAJobId: null,
      slotBJobId: null,
      activeSlot: 'A',
      compareMode: false,
      audioMix: 'keysound_only',
      historyPage: 1,
      historyTotalPages: 1,
      historyItems: [],
      drawerOpening: false,
      waveformHoverFrac: null,
      isScrubbing: false,
      playfieldOptions: {
        direction: 'downscroll',
        approachMs: 500,
        skin: 'bar',
        visualOffsetMs: 0,
        metronomeEnabled: false,
        slotAccent: 'A',
      },
    };

    this.backdrop = null;
    this.playfield = null;
    this.audioCtx = null;
    this.mediaSource = null;
    this.analyser = null;
    this.fftBins = null;
    this.waveformRafId = 0;
    this.waveformResizeObserver = null;
    this.drawerObserver = null;
    this.openFallbackPopover = null;
    this.pendingAudioMetaHandler = null;
  }

  /**
   * Collects references to all static DOM elements once at boot.
   * @return {!Object<string, ?Element>}
   */
  collectDom() {
    const byId = (id) => document.getElementById(id);
    return {
      sprite: byId('icon-sprite'),
      backdropCanvas: byId('liquid-backdrop'),
      badgeModel: byId('badge-model'),
      infoModelText: byId('info-model-text'),
      badgeDevice: byId('badge-device'),
      infoDeviceText: byId('info-device-text'),
      badgeDemucs: byId('badge-demucs'),
      infoDemucsText: byId('info-demucs-text'),
      badgeCalibration: byId('badge-calibration'),
      infoCalibrationText: byId('info-calibration-text'),
      badgeRosu: byId('badge-rosu'),
      infoRosuText: byId('info-rosu-text'),
      checkpointWrap: byId('checkpoint-switcher-wrap'),
      checkpointSelect: byId('checkpoint-select'),
      headerAbSwitch: byId('header-ab-switch'),
      headerSlotA: byId('header-slot-a'),
      headerSlotB: byId('header-slot-b'),
      historyOpenBtn: byId('history-open-btn'),
      historyCountBadge: byId('history-count-badge'),
      toastRegion: byId('toast-region'),
      errorLiveRegion: byId('error-live-region'),
      navStep1: byId('nav-step-1'),
      navStep2: byId('nav-step-2'),
      navStep3: byId('nav-step-3'),
      step1State: byId('step-1-state'),
      step2State: byId('step-2-state'),
      step3State: byId('step-3-state'),
      step1Panel: byId('step-1-panel'),
      step1Heading: byId('step-1-heading'),
      step2Panel: byId('step-2-panel'),
      step2Heading: byId('step-2-heading'),
      step3Panel: byId('step-3-panel'),
      step3Heading: byId('step-3-heading'),
      audioFormatPill: byId('audio-format-pill'),
      audioDropzone: byId('audio-dropzone'),
      audioFileInput: byId('audio-file-input'),
      audioBrowseBtn: byId('audio-browse-btn'),
      uploadLimitsHint: byId('upload-limits-hint'),
      bpmMinInput: byId('bpm-min-input'),
      bpmMaxInput: byId('bpm-max-input'),
      timingLoading: byId('timing-loading'),
      timingResult: byId('timing-result'),
      timingFilename: byId('timing-filename'),
      timingDuration: byId('timing-duration'),
      timingConfidenceBadge: byId('timing-confidence-badge'),
      timingConfidenceText: byId('timing-confidence-text'),
      timingBpmValue: byId('timing-bpm-value'),
      timingOffsetValue: byId('timing-offset-value'),
      timingBackendValue: byId('timing-backend-value'),
      variableBpmBanner: byId('variable-bpm-banner'),
      timingCandidatesList: byId('timing-candidates-list'),
      clearTimingOverrideBtn: byId('clear-timing-override-btn'),
      bpmOverrideInput: byId('bpm-override-input'),
      offsetOverrideInput: byId('offset-override-input'),
      osuFileInput: byId('osu-file-input'),
      osuImportBtn: byId('osu-import-btn'),
      osuImportSummary: byId('osu-import-summary'),
      osuImportMeta: byId('osu-import-meta'),
      mp3DelayBanner: byId('mp3-delay-banner'),
      mp3PhaseDelta: byId('mp3-phase-delta'),
      mp3DelayMessage: byId('mp3-delay-message'),
      applyAlignedOffsetBtn: byId('apply-aligned-offset-btn'),
      mp3SuggestedValue: byId('mp3-suggested-value'),
      generationForm: byId('generation-form'),
      diffModeDan: byId('diff-mode-dan'),
      diffModeSunny: byId('diff-mode-sunny'),
      danTargetPane: byId('dan-target-pane'),
      sunnyTargetPane: byId('sunny-target-pane'),
      danTierSelect: byId('dan-tier-select'),
      sunnySrSlider: byId('sunny-sr-slider'),
      sunnySrOutput: byId('sunny-sr-output'),
      styleSelectionCount: byId('style-selection-count'),
      stylePresetsStrip: byId('style-presets-strip'),
      positiveStyleChips: byId('positive-style-chips'),
      negativeStyleChips: byId('negative-style-chips'),
      cfgSlider: byId('cfg-scale-slider'),
      cfgStatusBadge: byId('cfg-status-badge'),
      cfgOutput: byId('cfg-scale-output'),
      cfgDisabledNote: byId('cfg-disabled-note'),
      rcModeDeco: byId('rc-mode-deco'),
      rcModeRice: byId('rc-mode-rice'),
      temperatureSlider: byId('temperature-slider'),
      temperatureOutput: byId('temperature-output'),
      seedInput: byId('seed-input'),
      titleInput: byId('title-input'),
      artistInput: byId('artist-input'),
      synthesizeBtn: byId('synthesize-btn'),
      synthesizeBtnLabel: byId('synthesize-btn-label'),
      synthesizeGuardHint: byId('synthesize-guard-hint'),
      pipelineRail: byId('pipeline-rail'),
      pipelineStatusLabel: byId('pipeline-status-label'),
      pipelineElapsed: byId('pipeline-elapsed'),
      pinSlotABtn: byId('pin-slot-a-btn'),
      pinSlotBBtn: byId('pin-slot-b-btn'),
      toggleCompareBtn: byId('toggle-compare-btn'),
      toggleCompareLabel: byId('toggle-compare-label'),
      regenSameSongBtn: byId('regen-same-song-btn'),
      downloadOszLink: byId('download-osz-link'),
      activeChartStrip: byId('active-chart-strip'),
      activeSlotTag: byId('active-slot-tag'),
      stageChartTitle: byId('stage-chart-title'),
      stageChartMeta: byId('stage-chart-meta'),
      compareSummaryStrip: byId('compare-summary-strip'),
      compareSlotALabel: byId('compare-slot-a-label'),
      compareSlotBLabel: byId('compare-slot-b-label'),
      playfieldCanvas: byId('playfield-canvas'),
      playfieldStandby: byId('playfield-standby-overlay'),
      pfDirDown: byId('pf-dir-down'),
      pfDirUp: byId('pf-dir-up'),
      pfSkinBar: byId('pf-skin-bar'),
      pfSkinCircle: byId('pf-skin-circle'),
      pfSkinArrow: byId('pf-skin-arrow'),
      pfMetronomeBtn: byId('pf-metronome-btn'),
      pfSpeedSlider: byId('pf-speed-slider'),
      pfSpeedOutput: byId('pf-speed-output'),
      pfOffsetSlider: byId('pf-offset-slider'),
      pfOffsetOutput: byId('pf-offset-output'),
      waveformCanvas: byId('waveform-canvas'),
      auditionAudio: byId('audition-audio'),
      transportPlayBtn: byId('transport-play-btn'),
      transportPlayIcon: byId('transport-play-icon'),
      transportPlayLabel: byId('transport-play-label'),
      transportTimecode: byId('transport-timecode'),
      mixKeysoundBtn: byId('mix-keysound-btn'),
      mixStereoBtn: byId('mix-stereo-btn'),
      volumeSlider: byId('volume-slider'),
      kpiSunnySr: byId('kpi-sunny-sr'),
      kpiOsuSr: byId('kpi-osu-sr'),
      kpiNoteCount: byId('kpi-note-count'),
      kpiLnSummary: byId('kpi-ln-summary'),
      calibrationModeNote: byId('calibration-mode-note'),
      radarPolyA: byId('radar-poly-a'),
      radarPolyB: byId('radar-poly-b'),
      radarDotsA: byId('radar-dots-a'),
      radarDotsB: byId('radar-dots-b'),
      historyDrawer: byId('history-drawer'),
      drawerScrollTrack: byId('drawer-scroll-track'),
      drawerDismissSpacer: byId('drawer-dismiss-spacer'),
      drawerSheet: byId('drawer-sheet'),
      historyDrawerTitle: byId('history-drawer-title'),
      historyCloseBtn: byId('history-close-btn'),
      historyList: byId('history-list'),
      historyPrevBtn: byId('history-prev-btn'),
      historyPageInfo: byId('history-page-info'),
      historyNextBtn: byId('history-next-btn'),
    };
  }

  /**
   * Boots the studio engines, binds DOM events, and fetches runtime info.
   * @return {!Promise<void>}
   */
  async init() {
    this.initBackdropEngine();
    this.initPlayfieldEngine();
    this.initPopovers();
    this.initRangeSliders();
    this.initDrawer();
    this.bindEvents();
    this.initWaveformCanvas();
    this.renderStylePresets();
    this.syncCfgControl();

    await Promise.all([
      this.fetchSystemInfo(),
      this.loadHistoryPage(1, true),
    ]);
  }

  /**
   * Creates an offline SVG icon referencing the inline symbol sprite without
   * writing raw markup strings or hardcoding namespace URLs.
   * @param {string} symbolId
   * @param {string=} sizeClass
   * @return {!SVGSVGElement}
   */
  createSvgIcon(symbolId, sizeClass = 'icon-xs') {
    const ns = this.dom.sprite.namespaceURI;
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('class', `icon ${sizeClass}`);
    svg.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS(ns, 'use');
    use.setAttribute('href', `#${symbolId}`);
    svg.appendChild(use);
    return svg;
  }

  /**
   * Wraps state/DOM updates in progressive-enhanced startViewTransition with
   * mandatory post-transition focus routing.
   * @param {function(): void} updateFn
   * @param {?Element=} focusTarget
   */
  withViewTransition(updateFn, focusTarget = null) {
    const routeFocus = () => {
      if (focusTarget && typeof focusTarget.focus === 'function') {
        focusTarget.focus({preventScroll: true});
      }
    };
    const canTransition =
        typeof document.startViewTransition === 'function' &&
        !REDUCED_MOTION_QUERY.matches;
    if (!canTransition) {
      updateFn();
      routeFocus();
      return;
    }
    try {
      const transition = document.startViewTransition(() => {
        updateFn();
      });
      transition.finished.then(routeFocus, routeFocus);
    } catch (err) {
      updateFn();
      routeFocus();
    }
  }

  /**
   * Displays an accessible status toast rendered strictly via textContent.
   * @param {string} message
   * @param {'info'|'ok'|'warn'|'error'=} tone
   * @param {number=} durationMs
   */
  showToast(message, tone = 'info', durationMs = 4400) {
    const iconMap = {
      info: 'icon-info',
      ok: 'icon-check',
      warn: 'icon-warn',
      error: 'icon-error',
    };
    const item = document.createElement('div');
    item.className = 'toast-item';
    item.dataset.tone = tone;
    item.appendChild(this.createSvgIcon(iconMap[tone] || 'icon-info', 'icon-sm'));
    const textSpan = document.createElement('span');
    textSpan.textContent = message;
    item.appendChild(textSpan);

    this.dom.toastRegion.appendChild(item);
    if (tone === 'error' && this.dom.errorLiveRegion) {
      this.dom.errorLiveRegion.textContent = message;
    }
    window.setTimeout(() => {
      item.remove();
    }, durationMs);
  }

  /** Initializes the WebGL2 / Canvas2D liquid plasma backdrop engine. */
  initBackdropEngine() {
    try {
      this.backdrop = new LiquidBackdropEngine(this.dom.backdropCanvas);
      this.backdrop.start();
    } catch (err) {
      this.backdrop = null;
    }
  }

  /** Initializes the 60fps 4K falling-note canvas engine. */
  initPlayfieldEngine() {
    try {
      this.playfield = new ManiaPlayfieldEngine(
          this.dom.playfieldCanvas,
          {...this.state.playfieldOptions},
      );
      this.playfield.bindAudio(this.dom.auditionAudio, null);
      this.playfield.renderAtTimeMs(0);
    } catch (err) {
      this.playfield = null;
    }
  }

  /**
   * Configures native popover="hint" toggletips with Safari popover="auto"
   * fallback and capturing toggle listener syncing aria-expanded.
   */
  initPopovers() {
    const popovers = document.querySelectorAll('.studio-popover');
    for (const pop of popovers) {
      if (pop.popover !== 'hint') {
        pop.setAttribute('popover', 'auto');
      }
      pop.addEventListener('beforetoggle', (event) => {
        if (event.newState === 'open') {
          if (this.openFallbackPopover && this.openFallbackPopover !== pop) {
            try {
              this.openFallbackPopover.hidePopover();
            } catch (err) {
              // Ignore if already dismissed.
            }
          }
          this.openFallbackPopover = pop;
        } else if (this.openFallbackPopover === pop) {
          this.openFallbackPopover = null;
        }
      });
    }

    document.addEventListener('toggle', (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement) || !target.id) {
        return;
      }
      const triggers = document.querySelectorAll(
          `[popovertarget='${target.id}']`,
      );
      const isOpen = event.newState === 'open';
      for (const btn of triggers) {
        btn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      }
    }, true);

    const tipButtons = document.querySelectorAll('.tip-trigger');
    for (const btn of tipButtons) {
      btn.addEventListener('click', (event) => {
        const tipId = btn.getAttribute('popovertarget');
        const tipEl = tipId ? document.getElementById(tipId) : null;
        if (!tipEl || typeof tipEl.matches !== 'function') {
          return;
        }
        if (tipEl.matches(':popover-open')) {
          event.preventDefault();
          try {
            tipEl.hidePopover();
          } catch (err) {
            // Native fallback.
          }
        }
      });
    }
  }

  /**
   * Synchronizes CSS custom properties and aria-valuetext for a native range
   * slider so progress() and calc() fallbacks track accurately.
   * @param {!HTMLInputElement} input
   * @param {string} valueText
   */
  syncRangeInput(input, valueText) {
    input.style.setProperty('--attr-min', input.min || '0');
    input.style.setProperty('--attr-max', input.max || '100');
    input.style.setProperty('--control-value', input.value);
    input.setAttribute('aria-valuetext', valueText);
  }

  /** Initializes all native range slider custom properties. */
  initRangeSliders() {
    this.syncSunnySlider();
    this.syncCfgSliderVisual();
    this.syncTemperatureSlider();
    this.syncPlayfieldSpeedSlider();
    this.syncPlayfieldOffsetSlider();
    this.syncVolumeSlider();
  }

  /** Syncs Sunny SR range slider output and CSS fill variables. */
  syncSunnySlider() {
    const val = Number.parseFloat(this.dom.sunnySrSlider.value);
    const label = `${val.toFixed(2)} SR`;
    this.dom.sunnySrOutput.textContent = label;
    this.syncRangeInput(this.dom.sunnySrSlider, `${val.toFixed(2)} Sunny SR`);
  }

  /** Syncs CFG Scale range slider CSS fill and readout. */
  syncCfgSliderVisual() {
    const val = Number.parseFloat(this.dom.cfgSlider.value);
    const disabled = this.dom.cfgSlider.disabled;
    const text = disabled ?
        'Disabled: select a positive or negative style tag to activate CFG' :
        `${val.toFixed(1)} CFG scale`;
    this.syncRangeInput(this.dom.cfgSlider, text);
    if (!disabled) {
      this.dom.cfgOutput.textContent = `${val.toFixed(1)}x`;
    }
  }

  /** Syncs Temperature range slider output and CSS fill variables. */
  syncTemperatureSlider() {
    const val = Number.parseFloat(this.dom.temperatureSlider.value);
    this.dom.temperatureOutput.textContent = val.toFixed(2);
    this.syncRangeInput(
        this.dom.temperatureSlider,
        `${val.toFixed(2)} sampling temperature`,
    );
  }

  /** Syncs 4K playfield scroll window slider. */
  syncPlayfieldSpeedSlider() {
    const ms = Number.parseInt(this.dom.pfSpeedSlider.value, 10);
    this.dom.pfSpeedOutput.textContent = `${ms} ms`;
    this.syncRangeInput(
        this.dom.pfSpeedSlider,
        `${ms} milliseconds approach window`,
    );
  }

  /** Syncs 4K playfield visual offset slider. */
  syncPlayfieldOffsetSlider() {
    const ms = Number.parseInt(this.dom.pfOffsetSlider.value, 10);
    const prefix = ms > 0 ? '+' : '';
    this.dom.pfOffsetOutput.textContent = `${prefix}${ms} ms`;
    this.syncRangeInput(
        this.dom.pfOffsetSlider,
        `${prefix}${ms} milliseconds visual offset`,
    );
  }

  /** Syncs audio volume slider. */
  syncVolumeSlider() {
    const vol = Number.parseFloat(this.dom.volumeSlider.value);
    this.dom.auditionAudio.volume = clamp01(vol);
    this.syncRangeInput(
        this.dom.volumeSlider,
        `${Math.round(vol * 100)} percent volume`,
    );
  }

  /**
   * Configures the top-layer <dialog> Session History Drawer with scroll-snap
   * IntersectionObserver swipe dismissal and scroll-timeline JS fallback.
   */
  initDrawer() {
    const dialog = this.dom.historyDrawer;
    const track = this.dom.drawerScrollTrack;
    const spacer = this.dom.drawerDismissSpacer;
    const supportsTimeline = CSS.supports('animation-timeline: scroll()');

    if (typeof IntersectionObserver === 'function') {
      this.drawerObserver = new IntersectionObserver((entries) => {
        for (const entry of entries) {
          if (!this.state.drawerOpening && dialog.open &&
              entry.isIntersecting && entry.intersectionRatio >= 0.95) {
            dialog.close();
          }
        }
      }, {root: track, threshold: [0.95]});
      this.drawerObserver.observe(spacer);
    }

    if (!supportsTimeline) {
      track.addEventListener('scroll', () => {
        const maxScroll = Math.max(1, track.scrollWidth - track.clientWidth);
        const ratio = clamp01(track.scrollLeft / maxScroll);
        dialog.style.setProperty('--drawer-backdrop', ratio.toFixed(3));
      }, {passive: true});
    }

    spacer.addEventListener('click', () => {
      this.closeHistoryDrawer();
    });

    dialog.addEventListener('close', () => {
      dialog.style.setProperty('--drawer-backdrop', '0');
      this.dom.historyOpenBtn.focus();
    });
  }

  /** Opens the modal Session History Drawer and initializes scroll position. */
  openHistoryDrawer() {
    const dialog = this.dom.historyDrawer;
    const track = this.dom.drawerScrollTrack;
    if (dialog.open) {
      return;
    }
    this.state.drawerOpening = true;
    this.loadHistoryPage(this.state.historyPage, false);
    dialog.showModal();

    const maxScroll = Math.max(0, track.scrollWidth - track.clientWidth);
    track.scrollTo({left: maxScroll, behavior: 'instant'});
    if (!CSS.supports('animation-timeline: scroll()')) {
      dialog.style.setProperty('--drawer-backdrop', '1');
    }

    window.requestAnimationFrame(() => {
      this.dom.historyDrawerTitle.focus({preventScroll: true});
      window.requestAnimationFrame(() => {
        this.state.drawerOpening = false;
      });
    });
  }

  /** Closes the modal Session History Drawer cleanly. */
  closeHistoryDrawer() {
    const dialog = this.dom.historyDrawer;
    if (dialog.open) {
      dialog.close();
    }
  }

  /** Binds all studio interactive UI listeners. */
  bindEvents() {
    // Top Header Controls
    this.dom.historyOpenBtn.addEventListener('click', () => {
      this.openHistoryDrawer();
    });
    this.dom.historyCloseBtn.addEventListener('click', () => {
      this.closeHistoryDrawer();
    });
    this.dom.historyPrevBtn.addEventListener('click', () => {
      if (this.state.historyPage > 1) {
        this.loadHistoryPage(this.state.historyPage - 1, false);
      }
    });
    this.dom.historyNextBtn.addEventListener('click', () => {
      if (this.state.historyPage < this.state.historyTotalPages) {
        this.loadHistoryPage(this.state.historyPage + 1, false);
      }
    });

    this.dom.checkpointSelect.addEventListener('change', () => {
      const nextName = this.dom.checkpointSelect.value;
      if (nextName) {
        this.switchCheckpoint(nextName);
      }
    });

    this.dom.headerSlotA.addEventListener('click', () => {
      this.activateCompareSlot('A');
    });
    this.dom.headerSlotB.addEventListener('click', () => {
      this.activateCompareSlot('B');
    });

    // Step Ribbon Navigation
    this.dom.navStep1.addEventListener('click', () => {
      this.navigateToStep(1, this.dom.step1Panel, this.dom.step1Heading);
    });
    this.dom.navStep2.addEventListener('click', () => {
      this.navigateToStep(2, this.dom.step2Panel, this.dom.step2Heading);
    });
    this.dom.navStep3.addEventListener('click', () => {
      this.navigateToStep(3, this.dom.step3Panel, this.dom.step3Heading);
    });

    // Step 1: Audio Upload & Drag-and-Drop
    this.dom.audioBrowseBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      this.dom.audioFileInput.click();
    });
    this.dom.audioDropzone.addEventListener('click', () => {
      this.dom.audioFileInput.click();
    });
    this.dom.audioFileInput.addEventListener('change', () => {
      const files = this.dom.audioFileInput.files;
      if (files && files.length > 0) {
        this.analyzeAudioFile(files[0]);
      }
    });

    for (const dragEvt of ['dragenter', 'dragover']) {
      this.dom.audioDropzone.addEventListener(dragEvt, (event) => {
        event.preventDefault();
        this.dom.audioDropzone.dataset.dragActive = 'true';
      });
    }
    for (const leaveEvt of ['dragleave', 'drop']) {
      this.dom.audioDropzone.addEventListener(leaveEvt, (event) => {
        event.preventDefault();
        this.dom.audioDropzone.dataset.dragActive = 'false';
      });
    }
    this.dom.audioDropzone.addEventListener('drop', (event) => {
      const files = event.dataTransfer ? event.dataTransfer.files : null;
      if (files && files.length > 0) {
        this.analyzeAudioFile(files[0]);
      }
    });

    // Manual timing overrides
    const onOverrideChange = () => {
      const hasOverride =
          this.dom.bpmOverrideInput.value.trim() !== '' ||
          this.dom.offsetOverrideInput.value.trim() !== '';
      this.dom.clearTimingOverrideBtn.hidden = !hasOverride;
      this.syncCandidateSelection();
    };
    this.dom.bpmOverrideInput.addEventListener('input', onOverrideChange);
    this.dom.offsetOverrideInput.addEventListener('input', onOverrideChange);
    this.dom.clearTimingOverrideBtn.addEventListener('click', () => {
      this.dom.bpmOverrideInput.value = '';
      this.dom.offsetOverrideInput.value = '';
      this.dom.clearTimingOverrideBtn.hidden = true;
      this.syncCandidateSelection();
    });

    // .osu Redline Helper
    this.dom.osuImportBtn.addEventListener('click', () => {
      this.dom.osuFileInput.click();
    });
    this.dom.osuFileInput.addEventListener('change', () => {
      const files = this.dom.osuFileInput.files;
      if (files && files.length > 0) {
        this.importOsuRedline(files[0]);
        this.dom.osuFileInput.value = '';
      }
    });
    this.dom.applyAlignedOffsetBtn.addEventListener('click', () => {
      const imp = this.state.osuImport;
      if (imp && typeof imp.suggested_aligned_offset_ms === 'number') {
        this.dom.offsetOverrideInput.value =
            imp.suggested_aligned_offset_ms.toFixed(1);
        this.dom.clearTimingOverrideBtn.hidden = false;
        this.showToast(
            `Applied aligned offset (${imp.suggested_aligned_offset_ms.toFixed(1)} ms).`,
            'ok',
        );
      }
    });

    // Step 2: Difficulty Mode & Sliders
    this.dom.diffModeDan.addEventListener('change', () => {
      this.syncDifficultyMode();
    });
    this.dom.diffModeSunny.addEventListener('change', () => {
      this.syncDifficultyMode();
    });
    this.dom.sunnySrSlider.addEventListener('input', () => {
      this.syncSunnySlider();
    });
    this.dom.cfgSlider.addEventListener('input', () => {
      this.syncCfgSliderVisual();
    });
    this.dom.temperatureSlider.addEventListener('input', () => {
      this.syncTemperatureSlider();
    });
    this.dom.generationForm.addEventListener('submit', (event) => {
      event.preventDefault();
      this.submitGenerationJob();
    });

    // Step 3: Stage Actions & Slot Compare
    this.dom.pinSlotABtn.addEventListener('click', () => {
      this.pinCurrentJobToSlot('A');
    });
    this.dom.pinSlotBBtn.addEventListener('click', () => {
      this.pinCurrentJobToSlot('B');
    });
    this.dom.toggleCompareBtn.addEventListener('click', () => {
      this.toggleCompareMode();
    });
    this.dom.regenSameSongBtn.addEventListener('click', () => {
      if (!this.state.timing && this.state.currentJob &&
          this.state.currentJob.audio_token) {
        const cur = this.state.currentJob;
        const m = cur.measured_metrics;
        this.state.timing = {
          audio_token: cur.audio_token,
          filename: cur.filename || 'Session audio',
          duration_sec: this.getActiveDurationSec(),
          primary_bpm: m ? m.primary_bpm : 120,
          primary_offset_ms: m ? m.primary_offset_ms : 0,
          confidence: 1,
          is_variable_bpm: false,
          backend: 'arrowvortex',
          candidates: [],
        };
        this.syncSynthesizeGuard();
      }
      this.navigateToStep(2, this.dom.step2Panel, this.dom.step2Heading);
      this.showToast(
          'Audio & timing preserved. Adjust intent or style and synthesize again.',
          'info',
      );
    });

    // Playfield Hardware Controls
    for (const btn of [this.dom.pfDirDown, this.dom.pfDirUp]) {
      btn.addEventListener('click', () => {
        const dir = btn.dataset.direction;
        this.updatePlayfieldOptions({direction: dir});
        this.dom.pfDirDown.setAttribute(
            'aria-pressed', dir === 'downscroll' ? 'true' : 'false');
        this.dom.pfDirUp.setAttribute(
            'aria-pressed', dir === 'upscroll' ? 'true' : 'false');
      });
    }

    for (const btn of [
      this.dom.pfSkinBar,
      this.dom.pfSkinCircle,
      this.dom.pfSkinArrow,
    ]) {
      btn.addEventListener('click', () => {
        const skin = btn.dataset.skin;
        this.updatePlayfieldOptions({skin});
        this.dom.pfSkinBar.setAttribute(
            'aria-pressed', skin === 'bar' ? 'true' : 'false');
        this.dom.pfSkinCircle.setAttribute(
            'aria-pressed', skin === 'circle' ? 'true' : 'false');
        this.dom.pfSkinArrow.setAttribute(
            'aria-pressed', skin === 'arrow' ? 'true' : 'false');
      });
    }

    this.dom.pfMetronomeBtn.addEventListener('click', () => {
      const next = !this.state.playfieldOptions.metronomeEnabled;
      if (next) {
        this.ensureAudioGraph();
      }
      this.updatePlayfieldOptions({metronomeEnabled: next});
      this.dom.pfMetronomeBtn.setAttribute(
          'aria-pressed', next ? 'true' : 'false');
    });

    this.dom.pfSpeedSlider.addEventListener('input', () => {
      this.syncPlayfieldSpeedSlider();
      const approachMs = Number.parseInt(this.dom.pfSpeedSlider.value, 10);
      this.updatePlayfieldOptions({approachMs});
    });

    this.dom.pfOffsetSlider.addEventListener('input', () => {
      this.syncPlayfieldOffsetSlider();
      const visualOffsetMs = Number.parseInt(this.dom.pfOffsetSlider.value, 10);
      this.updatePlayfieldOptions({visualOffsetMs});
    });

    // Audio Transport & Mix Controls
    this.dom.transportPlayBtn.addEventListener('click', () => {
      this.togglePlayPause();
    });
    this.dom.mixKeysoundBtn.addEventListener('click', () => {
      this.switchAudioMix('keysound_only');
    });
    this.dom.mixStereoBtn.addEventListener('click', () => {
      this.switchAudioMix('stereo_ab');
    });
    this.dom.volumeSlider.addEventListener('input', () => {
      this.syncVolumeSlider();
    });

    // Audio element lifecycle
    const audio = this.dom.auditionAudio;
    audio.addEventListener('play', () => {
      this.onAudioPlayState(true);
    });
    audio.addEventListener('pause', () => {
      this.onAudioPlayState(false);
    });
    audio.addEventListener('ended', () => {
      this.onAudioPlayState(false);
      this.drawWaveform();
    });
    audio.addEventListener('timeupdate', () => {
      this.updateTransportTimecode();
      if (audio.paused) {
        this.drawWaveform();
      }
    });
    audio.addEventListener('loadedmetadata', () => {
      this.updateTransportTimecode();
      this.drawWaveform();
    });

    // Global playback shortcuts (Space play/pause, Left/Right +/-5s)
    document.addEventListener('keydown', (event) => {
      if (event.defaultPrevented || !this.state.currentJob ||
          this.dom.historyDrawer.open) {
        return;
      }
      const tag = event.target instanceof HTMLElement ?
          event.target.tagName : '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
        return;
      }
      if (event.code === 'Space' && tag !== 'BUTTON' && tag !== 'A') {
        event.preventDefault();
        this.togglePlayPause();
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        this.seekRelativeSeconds(-5);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        this.seekRelativeSeconds(5);
      }
    });
  }

  /**
   * Navigates visually to a step section with progressive View Transition and
   * focus routing.
   * @param {number} stepNum
   * @param {!Element} panelEl
   * @param {!Element} headingEl
   */
  navigateToStep(stepNum, panelEl, headingEl) {
    this.withViewTransition(() => {
      this.setActiveStepTab(stepNum);
    }, headingEl);
    panelEl.scrollIntoView({
      behavior: REDUCED_MOTION_QUERY.matches ? 'auto' : 'smooth',
      block: 'nearest',
    });
  }

  /**
   * Highlights the active step in the workflow ribbon.
   * @param {number} stepNum
   */
  setActiveStepTab(stepNum) {
    const tabs = [
      {num: 1, el: this.dom.navStep1},
      {num: 2, el: this.dom.navStep2},
      {num: 3, el: this.dom.navStep3},
    ];
    for (const tab of tabs) {
      if (tab.num === stepNum) {
        tab.el.setAttribute('aria-current', 'step');
      } else {
        tab.el.removeAttribute('aria-current');
      }
    }
  }

  /**
   * Fetches GET /api/v4/info and hydrates telemetry pills, vocabularies, and
   * checkpoint selector.
   * @return {!Promise<void>}
   */
  async fetchSystemInfo() {
    try {
      const info = await apiFetchJson('/api/v4/info');
      this.applySystemInfo(info);
    } catch (err) {
      this.dom.badgeModel.dataset.tone = 'error';
      this.dom.infoModelText.textContent = 'Offline';
      this.showToast(
          `Unable to reach Studio API: ${err.message}`,
          'error',
      );
    }
  }

  /**
   * Applies SystemInfoResponse data across top telemetry header and controls.
   * @param {!Object} info
   */
  applySystemInfo(info) {
    this.state.info = info;

    // Model status pill
    if (info.model_loaded) {
      this.dom.badgeModel.dataset.tone = 'ok';
      const label = info.checkpoint_name ?
          `${info.model_variant || 'v4-RC'} · ${info.checkpoint_name}` :
          (info.model_variant || 'v4-RC Loaded');
      this.dom.infoModelText.textContent = label;
    } else {
      this.dom.badgeModel.dataset.tone = 'warn';
      this.dom.infoModelText.textContent = 'Unloaded';
    }

    // Device pill
    const devText = String(info.device || 'cpu').toUpperCase();
    this.dom.badgeDevice.dataset.tone =
        devText.includes('CUDA') ? 'cyan' : 'neutral';
    this.dom.infoDeviceText.textContent = devText;

    // Demucs D0/D1 pill
    if (info.demucs_variant === 'D1') {
      this.dom.badgeDemucs.dataset.tone = 'violet';
      this.dom.infoDemucsText.textContent = 'D1 4-Stem';
    } else if (info.demucs_variant === 'D0') {
      this.dom.badgeDemucs.dataset.tone = 'cyan';
      this.dom.infoDemucsText.textContent = 'D0 Mono';
    } else {
      this.dom.badgeDemucs.dataset.tone = 'neutral';
      this.dom.infoDemucsText.textContent = '--';
    }

    // Calibration pill
    this.dom.badgeCalibration.dataset.tone =
        info.calibration_loaded ? 'ok' : 'warn';
    this.dom.infoCalibrationText.textContent =
        info.calibration_loaded ? 'Calibrated' : 'Raw Only';

    // rosu-pp pill
    this.dom.badgeRosu.dataset.tone =
        info.rosu_pp_available ? 'ok' : 'neutral';
    this.dom.infoRosuText.textContent =
        info.rosu_pp_available ? 'Active' : 'N/A';

    // Upload limits copy
    this.dom.uploadLimitsHint.textContent =
        `.mp3, .ogg, .wav, .flac · max ${info.max_upload_mb || 50} MB · ` +
        `10–${info.max_duration_sec || 360} s`;

    // Checkpoint Hot-Switch selector
    const checkpoints = Array.isArray(info.available_checkpoints) ?
        info.available_checkpoints : [];
    const canSwitch = Boolean(
        info.checkpoint_switching_enabled && checkpoints.length > 0);
    this.dom.checkpointWrap.hidden = !canSwitch;
    if (canSwitch) {
      this.dom.checkpointSelect.replaceChildren();
      for (const name of checkpoints) {
        const opt = document.createElement('option');
        opt.value = name;
        opt.textContent = name;
        if (name === info.checkpoint_name) {
          opt.selected = true;
        }
        this.dom.checkpointSelect.appendChild(opt);
      }
      this.dom.checkpointSelect.disabled =
          this.state.isGenerating || this.state.isSwitchingModel;
    }

    // Populate Dan Tiers dynamically (zero hardcoded UI drift)
    this.populateDanTiers(Array.isArray(info.dan_tiers) ? info.dan_tiers : []);

    // Populate Style Matrix dynamically
    this.renderStyleChips(
        Array.isArray(info.style_tags) ? info.style_tags : []);
    this.renderStylePresets();
    this.syncSynthesizeGuard();
  }

  /**
   * Populates the Dan Tier dropdown from GET /api/v4/info.
   * @param {!Array<string>} tiers
   */
  populateDanTiers(tiers) {
    const prevValue = this.dom.danTierSelect.value;
    this.dom.danTierSelect.replaceChildren();
    for (const tier of tiers) {
      const opt = document.createElement('option');
      opt.value = tier;
      opt.textContent = tier;
      this.dom.danTierSelect.appendChild(opt);
    }
    if (prevValue && tiers.includes(prevValue)) {
      this.dom.danTierSelect.value = prevValue;
    } else if (tiers.includes('8th')) {
      this.dom.danTierSelect.value = '8th';
    } else if (tiers.length > 0) {
      this.dom.danTierSelect.value = tiers[Math.floor(tiers.length / 2)];
    }
  }

  /**
   * Hot-switches the active local checkpoint via POST /api/v4/model/switch.
   * @param {string} checkpointName
   * @return {!Promise<void>}
   */
  async switchCheckpoint(checkpointName) {
    const previous = this.state.info ? this.state.info.checkpoint_name : '';
    if (checkpointName === previous) {
      return;
    }
    this.state.isSwitchingModel = true;
    this.dom.checkpointSelect.disabled = true;
    this.syncSynthesizeGuard();
    this.showToast(`Switching checkpoint to ${checkpointName}...`, 'info', 3000);

    try {
      const updated = await apiFetchJson('/api/v4/model/switch', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({checkpoint_name: checkpointName}),
      });
      this.applySystemInfo(updated);
      this.showToast(`Loaded checkpoint ${checkpointName}.`, 'ok');
    } catch (err) {
      if (previous) {
        this.dom.checkpointSelect.value = previous;
      }
      this.showToast(`Checkpoint switch failed: ${err.message}`, 'error');
    } finally {
      this.state.isSwitchingModel = false;
      this.dom.checkpointSelect.disabled = this.state.isGenerating;
      this.syncSynthesizeGuard();
    }
  }

  /**
   * Uploads audio and invokes POST /api/v4/timing/analyze.
   * @param {!File} file
   * @return {!Promise<void>}
   */
  async analyzeAudioFile(file) {
    const maxMb = this.state.info ? this.state.info.max_upload_mb : 50;
    if (file.size > maxMb * 1024 * 1024) {
      this.showToast(
          `File exceeds ${maxMb} MB limit (${(file.size / 1048576).toFixed(1)} MB).`,
          'error',
      );
      return;
    }

    const bpmMin = Number.parseFloat(this.dom.bpmMinInput.value) || 70;
    const bpmMax = Number.parseFloat(this.dom.bpmMaxInput.value) || 320;
    if (!(bpmMin >= 40 && bpmMax <= 400 && bpmMin < bpmMax)) {
      this.showToast('BPM bounds must satisfy 40 <= min < max <= 400.', 'error');
      return;
    }

    this.state.isAnalyzing = true;
    this.dom.timingLoading.hidden = false;
    this.syncSynthesizeGuard();
    this.setBackdropStage('analyzing');

    const formData = new FormData();
    formData.append('file', file);
    formData.append('bpm_min', String(bpmMin));
    formData.append('bpm_max', String(bpmMax));

    try {
      const timing = await apiFetchJson('/api/v4/timing/analyze', {
        method: 'POST',
        body: formData,
      });
      this.state.timing = timing;
      this.state.osuImport = null;
      this.dom.osuImportSummary.hidden = true;
      this.dom.mp3DelayBanner.hidden = true;
      this.dom.bpmOverrideInput.value = '';
      this.dom.offsetOverrideInput.value = '';
      this.dom.clearTimingOverrideBtn.hidden = true;

      this.renderTimingResult(timing);
      this.dom.navStep1.dataset.done = 'true';
      this.dom.step1State.textContent = `${timing.primary_bpm.toFixed(1)} BPM`;
      this.dom.step2State.textContent = 'Ready';
      this.setActiveStepTab(2);
      this.showToast(
          `ArrowVortex locked ${timing.primary_bpm.toFixed(2)} BPM ` +
          `(${timing.primary_offset_ms.toFixed(1)} ms).`,
          'ok',
      );
    } catch (err) {
      this.showToast(`Timing analysis failed: ${err.message}`, 'error');
    } finally {
      this.state.isAnalyzing = false;
      this.dom.timingLoading.hidden = true;
      this.syncSynthesizeGuard();
      if (!this.state.isGenerating) {
        this.setBackdropStage('idle');
      }
    }
  }

  /**
   * Renders ArrowVortex TimingResponse readouts, confidence badge, and Top-5
   * candidates strictly via textContent.
   * @param {!Object} timing
   */
  renderTimingResult(timing) {
    this.dom.timingResult.hidden = false;
    this.dom.timingFilename.textContent = timing.filename || 'Uploaded audio';
    this.dom.timingDuration.textContent =
        `(${formatTimecode(timing.duration_sec)})`;
    this.dom.timingBpmValue.textContent = timing.primary_bpm.toFixed(2);
    this.dom.timingOffsetValue.textContent =
        `${timing.primary_offset_ms.toFixed(1)} ms`;
    this.dom.timingBackendValue.textContent = timing.backend || 'arrowvortex';

    // Audio format & MP3 priming note
    if (timing.audio_format) {
      const fmtUpper = String(timing.audio_format).toUpperCase();
      const priming = typeof timing.mp3_priming_ms === 'number' ?
          ` · priming ${timing.mp3_priming_ms.toFixed(1)} ms` : '';
      this.dom.audioFormatPill.textContent = `${fmtUpper}${priming}`;
      this.dom.audioFormatPill.hidden = false;
    } else {
      this.dom.audioFormatPill.hidden = true;
    }

    // Confidence badge: icon + text + color (never color alone)
    const conf = Number(timing.confidence) || 0;
    const pct = Math.round(conf * 100);
    let level = 'low';
    let label = `Low (${pct}%)`;
    let iconId = 'icon-error';
    if (conf >= 0.8) {
      level = 'high';
      label = `High (${pct}%)`;
      iconId = 'icon-check';
    } else if (conf >= 0.55) {
      level = 'medium';
      label = `Medium (${pct}%)`;
      iconId = 'icon-warn';
    }
    this.dom.timingConfidenceBadge.dataset.level = level;
    this.dom.timingConfidenceBadge.replaceChildren(
        this.createSvgIcon(iconId, 'icon-xs'),
    );
    const confSpan = document.createElement('span');
    confSpan.textContent = label;
    this.dom.timingConfidenceBadge.appendChild(confSpan);

    // Variable-BPM warning
    this.dom.variableBpmBanner.hidden = !timing.is_variable_bpm;

    // Top-5 Candidates
    this.dom.timingCandidatesList.replaceChildren();
    const candidates = Array.isArray(timing.candidates) ?
        timing.candidates.slice(0, 5) : [];
    for (const cand of candidates) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'candidate-btn';
      btn.setAttribute('aria-pressed', 'false');
      btn.dataset.bpm = cand.bpm.toFixed(2);
      btn.dataset.offset = cand.offset_ms.toFixed(1);
      btn.textContent =
          `${cand.bpm.toFixed(2)} BPM · ${cand.offset_ms.toFixed(1)} ms`;
      btn.addEventListener('click', () => {
        this.dom.bpmOverrideInput.value = cand.bpm.toFixed(2);
        this.dom.offsetOverrideInput.value = cand.offset_ms.toFixed(1);
        this.dom.clearTimingOverrideBtn.hidden = false;
        this.syncCandidateSelection();
      });
      this.dom.timingCandidatesList.appendChild(btn);
    }
  }

  /** Syncs aria-pressed visual state across candidate quick-fill buttons. */
  syncCandidateSelection() {
    const curBpm = this.dom.bpmOverrideInput.value.trim();
    const curOff = this.dom.offsetOverrideInput.value.trim();
    const buttons = this.dom.timingCandidatesList.querySelectorAll(
        '.candidate-btn');
    for (const btn of buttons) {
      const match = btn.dataset.bpm === curBpm && btn.dataset.offset === curOff;
      btn.setAttribute('aria-pressed', match ? 'true' : 'false');
    }
  }

  /**
   * Imports an existing .osu file via POST /api/v4/timing/import-osu to fill
   * BPM/Offset and check MP3 encoder delay alignment.
   * @param {!File} file
   * @return {!Promise<void>}
   */
  async importOsuRedline(file) {
    if (file.size > 2 * 1024 * 1024) {
      this.showToast('.osu file exceeds 2 MB limit.', 'error');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);
    if (this.state.timing && this.state.timing.audio_token) {
      formData.append('audio_token', this.state.timing.audio_token);
    }

    try {
      const result = await apiFetchJson('/api/v4/timing/import-osu', {
        method: 'POST',
        body: formData,
      });
      this.state.osuImport = result;

      // Auto-fill manual override inputs (transparent, never hidden mutation)
      this.dom.bpmOverrideInput.value = result.primary_bpm.toFixed(2);
      this.dom.offsetOverrideInput.value = result.primary_offset_ms.toFixed(1);
      this.dom.clearTimingOverrideBtn.hidden = false;
      this.syncCandidateSelection();

      // Pre-fill empty custom metadata if present
      if (result.title && !this.dom.titleInput.value.trim()) {
        this.dom.titleInput.value = result.title;
      }
      if (result.artist && !this.dom.artistInput.value.trim()) {
        this.dom.artistInput.value = result.artist;
      }

      this.dom.osuImportMeta.textContent =
          `${result.filename} · ${result.primary_bpm.toFixed(2)} BPM @ ` +
          `${result.primary_offset_ms.toFixed(1)} ms ` +
          `(${result.red_line_count} redline${result.red_line_count === 1 ? '' : 's'})`;
      this.dom.osuImportSummary.hidden = false;

      if (result.mp3_delay_warning) {
        const delta = typeof result.phase_delta_ms === 'number' ?
            `${result.phase_delta_ms >= 0 ? '+' : ''}${result.phase_delta_ms.toFixed(2)} ms` :
            'drift';
        this.dom.mp3PhaseDelta.textContent = delta;
        this.dom.mp3DelayMessage.textContent = result.mp3_delay_warning;
        const hasSuggested =
            typeof result.suggested_aligned_offset_ms === 'number';
        this.dom.applyAlignedOffsetBtn.hidden = !hasSuggested;
        this.dom.mp3SuggestedValue.textContent = hasSuggested ?
            `Suggested: ${result.suggested_aligned_offset_ms.toFixed(1)} ms` :
            '';
        this.dom.mp3DelayBanner.hidden = false;
        this.showToast(
            'Imported .osu redline with MP3 encoder delay advisory.',
            'warn',
        );
      } else {
        this.dom.mp3DelayBanner.hidden = true;
        this.showToast('Imported .osu redline cleanly.', 'ok');
      }
    } catch (err) {
      this.showToast(`.osu import failed: ${err.message}`, 'error');
    }
  }

  /** Toggles between mutually exclusive Dan Tier and Sunny SR panes. */
  syncDifficultyMode() {
    const isSunny = this.dom.diffModeSunny.checked;
    this.dom.danTargetPane.hidden = isSunny;
    this.dom.sunnyTargetPane.hidden = !isSunny;
  }

  /** Renders the one-click v4.1 style steering preset chips. */
  renderStylePresets() {
    const validTags = new Set(
        this.state.info && Array.isArray(this.state.info.style_tags) ?
            this.state.info.style_tags : [],
    );
    this.dom.stylePresetsStrip.replaceChildren();

    for (const preset of STYLE_PRESETS) {
      const pos = validTags.size > 0 ?
          preset.pos.filter((t) => validTags.has(t)) : preset.pos;
      const neg = validTags.size > 0 ?
          preset.neg.filter((t) => validTags.has(t)) : preset.neg;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'preset-chip';
      btn.dataset.presetId = preset.id;
      btn.textContent = preset.label;
      btn.setAttribute('aria-pressed', 'false');
      btn.addEventListener('click', () => {
        this.state.styleTags = [...pos];
        this.state.negativeStyleTags = [...neg];
        if (typeof preset.cfg === 'number') {
          this.dom.cfgSlider.value = preset.cfg.toFixed(1);
        }
        this.syncStyleMatrixUi();
      });
      this.dom.stylePresetsStrip.appendChild(btn);
    }
    this.syncStyleMatrixUi();
  }

  /**
   * Renders interactive Positive and Negative style tag chip grids from
   * GET /api/v4/info.
   * @param {!Array<string>} tags
   */
  renderStyleChips(tags) {
    this.dom.positiveStyleChips.replaceChildren();
    this.dom.negativeStyleChips.replaceChildren();

    for (const tag of tags) {
      const posBtn = document.createElement('button');
      posBtn.type = 'button';
      posBtn.className = 'tag-chip';
      posBtn.dataset.tag = tag;
      posBtn.dataset.polarity = 'positive';
      posBtn.textContent = formatTagLabel(tag);
      posBtn.setAttribute('aria-pressed', 'false');
      posBtn.addEventListener('click', () => {
        this.toggleStyleTag(tag, 'positive');
      });
      this.dom.positiveStyleChips.appendChild(posBtn);

      const negBtn = document.createElement('button');
      negBtn.type = 'button';
      negBtn.className = 'tag-chip';
      negBtn.dataset.tag = tag;
      negBtn.dataset.polarity = 'negative';
      negBtn.textContent = formatTagLabel(tag);
      negBtn.setAttribute('aria-pressed', 'false');
      negBtn.addEventListener('click', () => {
        this.toggleStyleTag(tag, 'negative');
      });
      this.dom.negativeStyleChips.appendChild(negBtn);
    }
    this.syncStyleMatrixUi();
  }

  /**
   * Toggles a positive or negative style tag enforcing max 4 and strict mutual
   * exclusion between positive and negative lists.
   * @param {string} tag
   * @param {'positive'|'negative'} polarity
   */
  toggleStyleTag(tag, polarity) {
    const list = polarity === 'positive' ?
        this.state.styleTags : this.state.negativeStyleTags;
    const other = polarity === 'positive' ?
        this.state.negativeStyleTags : this.state.styleTags;

    if (other.includes(tag)) {
      return;
    }
    const idx = list.indexOf(tag);
    if (idx >= 0) {
      list.splice(idx, 1);
    } else {
      if (list.length >= MAX_STYLE_TAGS) {
        this.showToast(
            `Maximum ${MAX_STYLE_TAGS} ${polarity} style tags allowed.`,
            'warn',
        );
        return;
      }
      list.push(tag);
    }
    this.syncStyleMatrixUi();
  }

  /** Synchronizes chip pressed/disabled states, preset highlights, and CFG. */
  syncStyleMatrixUi() {
    const posSet = new Set(this.state.styleTags);
    const negSet = new Set(this.state.negativeStyleTags);

    const posChips = this.dom.positiveStyleChips.querySelectorAll('.tag-chip');
    for (const chip of posChips) {
      const tag = chip.dataset.tag;
      const active = posSet.has(tag);
      chip.setAttribute('aria-pressed', active ? 'true' : 'false');
      chip.disabled = negSet.has(tag) ||
          (!active && posSet.size >= MAX_STYLE_TAGS);
    }

    const negChips = this.dom.negativeStyleChips.querySelectorAll('.tag-chip');
    for (const chip of negChips) {
      const tag = chip.dataset.tag;
      const active = negSet.has(tag);
      chip.setAttribute('aria-pressed', active ? 'true' : 'false');
      chip.disabled = posSet.has(tag) ||
          (!active && negSet.size >= MAX_STYLE_TAGS);
    }

    // Highlight matching preset chip
    const presetBtns = this.dom.stylePresetsStrip.querySelectorAll(
        '.preset-chip');
    for (const btn of presetBtns) {
      const preset = STYLE_PRESETS.find((p) => p.id === btn.dataset.presetId);
      const match = Boolean(
          preset &&
          preset.pos.length === this.state.styleTags.length &&
          preset.neg.length === this.state.negativeStyleTags.length &&
          preset.pos.every((t) => posSet.has(t)) &&
          preset.neg.every((t) => negSet.has(t)),
      );
      btn.setAttribute('aria-pressed', match ? 'true' : 'false');
    }

    // Update counter copy
    if (posSet.size === 0 && negSet.size === 0) {
      this.dom.styleSelectionCount.textContent = '0 / 4 positive · UNK mode';
    } else {
      const rec = posSet.size >= 1 && posSet.size <= 2 ? ' (sweet spot)' : '';
      this.dom.styleSelectionCount.textContent =
          `${posSet.size} / 4 pos${rec} · ${negSet.size} / 4 neg`;
    }

    this.syncCfgControl();
  }

  /**
   * Enforces zero placebo CFG: disables CFG Scale whenever both style lists are
   * empty and updates badge & helper note.
   */
  syncCfgControl() {
    const hasTags = this.state.styleTags.length > 0 ||
        this.state.negativeStyleTags.length > 0;
    this.dom.cfgSlider.disabled = !hasTags;
    this.dom.cfgStatusBadge.dataset.locked = hasTags ? 'false' : 'true';
    if (!hasTags) {
      this.dom.cfgOutput.textContent = 'Locked (UNK)';
      this.dom.cfgDisabledNote.textContent =
          'Select a positive or negative style tag to activate CFG ' +
          '(recommended 1.6).';
    } else {
      const val = Number.parseFloat(this.dom.cfgSlider.value).toFixed(1);
      this.dom.cfgOutput.textContent = `${val}x`;
      this.dom.cfgDisabledNote.textContent =
          'CFG steering active on selected v4.1 style tokens.';
    }
    this.syncCfgSliderVisual();
  }

  /** Updates Synthesize CTA disabled guard and explanatory helper text. */
  syncSynthesizeGuard() {
    const info = this.state.info;
    const modelLoaded = Boolean(info && info.model_loaded);
    const hasAudio = Boolean(this.state.timing && this.state.timing.audio_token);
    const busy = this.state.isAnalyzing ||
        this.state.isSwitchingModel ||
        this.state.isGenerating;

    this.dom.synthesizeBtn.disabled = !modelLoaded || !hasAudio || busy;
    if (!info) {
      this.dom.synthesizeGuardHint.textContent =
          'Connecting to local Liquid-Mania v4 Studio server...';
    } else if (!modelLoaded) {
      this.dom.synthesizeGuardHint.textContent =
          'No checkpoint loaded. Start server with --checkpoint or select ' +
          'a model above to enable generation.';
    } else if (this.state.isSwitchingModel) {
      this.dom.synthesizeGuardHint.textContent =
          'Hot-switching checkpoint weights on device...';
    } else if (this.state.isGenerating) {
      this.dom.synthesizeGuardHint.textContent =
          'GPU pipeline running. Controls unlock automatically when done.';
    } else if (!hasAudio) {
      this.dom.synthesizeGuardHint.textContent =
          'Upload and analyze an audio track in Step 01 to unlock synthesis.';
    } else {
      this.dom.synthesizeGuardHint.textContent =
          `Ready to synthesize 4K chart for ${this.state.timing.filename}.`;
    }
  }

  /**
   * Builds and submits POST /api/v4/jobs with UUID4 Idempotency-Key.
   * @return {!Promise<void>}
   */
  async submitGenerationJob() {
    if (!this.state.timing || !this.state.timing.audio_token) {
      this.showToast('Please upload and analyze audio first.', 'warn');
      return;
    }
    if (!this.state.info || !this.state.info.model_loaded) {
      this.showToast('Model checkpoint is not loaded.', 'error');
      return;
    }

    const difficulty = this.dom.diffModeSunny.checked ?
        {type: 'sunny', value: Number.parseFloat(this.dom.sunnySrSlider.value)} :
        {type: 'dan', tier: this.dom.danTierSelect.value};

    const rcLnMode = this.dom.rcModeRice.checked ?
        'pure_rice' : 'deco_ln_only';

    const bpmRaw = this.dom.bpmOverrideInput.value.trim();
    const offsetRaw = this.dom.offsetOverrideInput.value.trim();
    const seedRaw = this.dom.seedInput.value.trim();
    const titleRaw = this.dom.titleInput.value.trim();
    const artistRaw = this.dom.artistInput.value.trim();

    const payload = {
      audio_token: this.state.timing.audio_token,
      rc_ln_mode: rcLnMode,
      difficulty,
      style_tags: [...this.state.styleTags],
      negative_style_tags: [...this.state.negativeStyleTags],
      cfg_scale: Number.parseFloat(this.dom.cfgSlider.value),
      temperature: Number.parseFloat(this.dom.temperatureSlider.value),
      bpm_override: bpmRaw === '' ? null : Number.parseFloat(bpmRaw),
      offset_ms_override: offsetRaw === '' ? null : Number.parseFloat(offsetRaw),
      title: titleRaw === '' ? null : titleRaw,
      artist: artistRaw === '' ? null : artistRaw,
      seed: seedRaw === '' ? null : Number.parseInt(seedRaw, 10),
    };

    const idempotencyKey = generateUuid4();
    this.state.isGenerating = true;
    this.state.jobStartTimeMs = performance.now();
    this.dom.checkpointSelect.disabled = true;
    this.dom.synthesizeBtnLabel.textContent = 'Synthesizing on GPU...';
    this.syncSynthesizeGuard();
    this.renderPipelineRail('queued', 0);
    this.setBackdropStage('queued');

    try {
      const job = await apiFetchJson('/api/v4/jobs', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Idempotency-Key': idempotencyKey,
        },
        body: JSON.stringify(payload),
      });
      this.state.jobCache.set(job.job_id, job);
      this.startJobPolling(job.job_id);
    } catch (err) {
      this.finishGeneratingUi('failed');
      this.showToast(`Synthesis failed to enqueue: ${err.message}`, 'error');
    }
  }

  /**
   * Starts polling GET /api/v4/jobs/{job_id} every 800 ms.
   * @param {string} jobId
   */
  startJobPolling(jobId) {
    this.stopJobPolling();
    this.state.activePollJobId = jobId;

    const pollOnce = async () => {
      if (this.state.activePollJobId !== jobId) {
        return;
      }
      try {
        const job = await apiFetchJson(`/api/v4/jobs/${jobId}`);
        this.state.jobCache.set(job.job_id, job);
        const elapsedSec = typeof job.elapsed_sec === 'number' ?
            job.elapsed_sec :
            (performance.now() - this.state.jobStartTimeMs) / 1000;

        this.renderPipelineRail(job.stage, elapsedSec);
        this.setBackdropStage(job.stage);

        if (job.status === 'COMPLETED') {
          this.stopJobPolling();
          this.finishGeneratingUi('done');
          this.dom.navStep2.dataset.done = 'true';
          this.dom.step2State.textContent = 'Synthesized';
          this.showToast('4K chart synthesis completed!', 'ok');
          await Promise.all([
            this.loadCompletedJobIntoStage(job, true),
            this.loadHistoryPage(1, true),
          ]);
          return;
        }
        if (job.status === 'FAILED') {
          this.stopJobPolling();
          this.finishGeneratingUi('failed');
          const msg = job.error ? job.error.message : 'Inference worker failed.';
          this.showToast(`Generation failed: ${msg}`, 'error');
          this.loadHistoryPage(1, true);
          return;
        }
      } catch (err) {
        this.stopJobPolling();
        this.finishGeneratingUi('failed');
        this.showToast(`Job status polling error: ${err.message}`, 'error');
        return;
      }
      this.state.pollTimerId = window.setTimeout(pollOnce, POLL_INTERVAL_MS);
    };

    pollOnce();
  }

  /** Clears any active job poll timer. */
  stopJobPolling() {
    if (this.state.pollTimerId !== null) {
      window.clearTimeout(this.state.pollTimerId);
      this.state.pollTimerId = null;
    }
    this.state.activePollJobId = null;
  }

  /**
   * Restores Step 2 interactive controls after a job completes or fails.
   * @param {'done'|'failed'} terminalStage
   */
  finishGeneratingUi(terminalStage) {
    this.state.isGenerating = false;
    this.dom.synthesizeBtnLabel.textContent = 'Synthesize 4K Chart';
    this.dom.pipelineRail.dataset.active = 'false';
    if (this.state.info && this.state.info.checkpoint_switching_enabled) {
      this.dom.checkpointSelect.disabled = this.state.isSwitchingModel;
    }
    this.setBackdropStage(terminalStage);
    this.syncSynthesizeGuard();
  }

  /**
   * Updates the animated 6-stage GPU pipeline rail.
   * @param {string} stage
   * @param {number} elapsedSec
   */
  renderPipelineRail(stage, elapsedSec) {
    this.dom.pipelineRail.hidden = false;
    const isActive = stage !== 'done' && stage !== 'failed';
    this.dom.pipelineRail.dataset.active = isActive ? 'true' : 'false';
    this.dom.pipelineStatusLabel.textContent =
        STAGE_LABELS[stage] || `Stage: ${stage}`;
    this.dom.pipelineElapsed.textContent = `${elapsedSec.toFixed(1)} s`;

    const activeIdx = PIPELINE_STAGES.indexOf(stage);
    const nodes = this.dom.pipelineRail.querySelectorAll('[data-stage-node]');
    for (const node of nodes) {
      const nodeStage = node.dataset.stageNode;
      const idx = PIPELINE_STAGES.indexOf(nodeStage);
      if (stage === 'done') {
        node.dataset.state = 'done';
      } else if (stage === 'failed') {
        node.dataset.state = idx <= Math.max(0, activeIdx) ? 'failed' : 'pending';
      } else if (idx < activeIdx) {
        node.dataset.state = 'done';
      } else if (idx === activeIdx) {
        node.dataset.state = 'active';
      } else {
        node.dataset.state = 'pending';
      }
    }
  }

  /**
   * Updates body dataset and reactive backdrop shader stage.
   * @param {string} stageName
   */
  setBackdropStage(stageName) {
    document.body.dataset.pipelineStage = stageName;
    if (this.backdrop) {
      this.backdrop.setStage(stageName);
    }
  }

  /**
   * Fetches preview JSON for a completed job (with in-memory cache).
   * @param {!Object} job
   * @return {!Promise<?Object>}
   */
  async fetchPreviewData(job) {
    if (this.state.previewCache.has(job.job_id)) {
      return this.state.previewCache.get(job.job_id);
    }
    const url = job.preview_data_url ||
        `/api/v4/jobs/${job.job_id}/preview-data`;
    const preview = await apiFetchJson(url);
    this.state.previewCache.set(job.job_id, preview);
    return preview;
  }

  /**
   * Loads a completed job into Step 3 (4K Playfield, Waveform/Heatmap, Audio,
   * Measured KPIs, and 8-Dim Radar HUD).
   * @param {!Object} job
   * @param {boolean} scrollToStage
   * @param {number=} preserveTimeSec
   * @param {boolean=} resumePlay
   * @return {!Promise<void>}
   */
  async loadCompletedJobIntoStage(
      job,
      scrollToStage,
      preserveTimeSec = 0,
      resumePlay = false,
  ) {
    let preview = null;
    try {
      preview = await this.fetchPreviewData(job);
    } catch (err) {
      this.showToast(`Failed to load 4K preview data: ${err.message}`, 'error');
    }

    const slotAccent = this.resolveAccentForJob(job.job_id);
    const updateDom = () => {
      this.state.currentJob = job;
      this.state.currentPreview = preview;
      this.state.activeSlot = slotAccent;
      this.applySlotTheme(slotAccent);

      this.dom.playfieldStandby.hidden = true;
      this.dom.activeChartStrip.hidden = false;
      this.dom.stageChartTitle.textContent = job.filename || 'Generated Chart';
      const bpmTxt = job.measured_metrics ?
          `${job.measured_metrics.primary_bpm.toFixed(1)} BPM` : '--';
      this.dom.stageChartMeta.textContent =
          `${formatDifficulty(job.difficulty)} · ${job.rc_ln_mode} · ${bpmTxt}`;

      this.dom.pinSlotABtn.disabled = false;
      this.dom.pinSlotBBtn.disabled = false;
      this.dom.regenSameSongBtn.disabled =
          !this.state.timing && !job.audio_token;
      this.dom.transportPlayBtn.disabled = false;
      this.dom.mixKeysoundBtn.disabled = false;
      this.dom.mixStereoBtn.disabled = false;

      if (job.osz_url) {
        this.dom.downloadOszLink.href = job.osz_url;
        this.dom.downloadOszLink.setAttribute('aria-disabled', 'false');
        this.dom.downloadOszLink.removeAttribute('tabindex');
      }

      this.renderMeasuredTelemetry(job);
      this.renderRadarHud();
      this.syncSlotControlsUi();
      this.dom.navStep3.dataset.done = 'true';
      this.dom.step3State.textContent = job.measured_metrics ?
          `${job.measured_metrics.measured_sunny_sr.toFixed(2)} SR` : 'Loaded';
      this.setActiveStepTab(3);
    };

    this.withViewTransition(
        updateDom,
        scrollToStage ? this.dom.step3Heading : null,
    );

    if (scrollToStage) {
      this.dom.step3Panel.scrollIntoView({
        behavior: REDUCED_MOTION_QUERY.matches ? 'auto' : 'smooth',
        block: 'start',
      });
    }

    if (this.playfield) {
      this.playfield.setOptions({slotAccent});
      this.playfield.setChartData(preview);
      this.playfield.renderAtTimeMs(preserveTimeSec * 1000);
    }

    this.loadAudioStream(job, this.state.audioMix, preserveTimeSec, resumePlay);
    this.drawWaveform();
  }

  /**
   * Resolves Slot A or Slot B visual accent for a given job_id.
   * @param {string} jobId
   * @return {'A'|'B'}
   */
  resolveAccentForJob(jobId) {
    if (this.state.slotBJobId === jobId && this.state.slotAJobId !== jobId) {
      return 'B';
    }
    return 'A';
  }

  /**
   * Applies Slot A (Cyan) or Slot B (Magenta) theme to document, backdrop, and
   * playfield.
   * @param {'A'|'B'} slot
   */
  applySlotTheme(slot) {
    document.body.dataset.slotAccent = slot;
    this.dom.activeSlotTag.dataset.slot = slot;
    this.state.playfieldOptions.slotAccent = slot;
    if (this.backdrop) {
      this.backdrop.setSlotAccent(slot);
    }
    if (this.playfield) {
      this.playfield.setOptions({slotAccent: slot});
    }
  }

  /**
   * Loads the requested WAV mix into <audio>, preserving currentTime cleanly in
   * a {once: true} loadedmetadata handler.
   * @param {!Object} job
   * @param {'keysound_only'|'stereo_ab'} mix
   * @param {number} targetTimeSec
   * @param {boolean} shouldPlay
   */
  loadAudioStream(job, mix, targetTimeSec, shouldPlay) {
    const audio = this.dom.auditionAudio;
    const baseUrl = `/api/v4/jobs/${job.job_id}/keysound-preview`;
    const nextUrl = `${baseUrl}?mix=${encodeURIComponent(mix)}`;

    if (this.pendingAudioMetaHandler) {
      audio.removeEventListener('loadedmetadata', this.pendingAudioMetaHandler);
      this.pendingAudioMetaHandler = null;
    }

    const onLoadedMeta = () => {
      this.pendingAudioMetaHandler = null;
      const dur = Number.isFinite(audio.duration) ? audio.duration : 0;
      const clamped = dur > 0 ? Math.min(Math.max(0, targetTimeSec), dur) : 0;
      audio.currentTime = clamped;
      this.updateTransportTimecode();
      if (this.playfield) {
        this.playfield.renderAtTimeMs(clamped * 1000);
      }
      this.drawWaveform();
      if (shouldPlay) {
        audio.play().catch(() => {
          this.onAudioPlayState(false);
        });
      }
    };
    this.pendingAudioMetaHandler = onLoadedMeta;
    audio.addEventListener('loadedmetadata', onLoadedMeta, {once: true});

    audio.src = nextUrl;
    audio.load();
  }

  /**
   * Switches between Keysound Only and Stereo A/B preserving currentTime.
   * @param {'keysound_only'|'stereo_ab'} nextMix
   */
  switchAudioMix(nextMix) {
    if (!this.state.currentJob || this.state.audioMix === nextMix) {
      return;
    }
    this.state.audioMix = nextMix;
    this.dom.mixKeysoundBtn.setAttribute(
        'aria-pressed', nextMix === 'keysound_only' ? 'true' : 'false');
    this.dom.mixStereoBtn.setAttribute(
        'aria-pressed', nextMix === 'stereo_ab' ? 'true' : 'false');

    const audio = this.dom.auditionAudio;
    const savedTime = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
    const wasPlaying = !audio.paused;
    this.loadAudioStream(this.state.currentJob, nextMix, savedTime, wasPlaying);
  }

  /** Lazily initializes Web Audio API AnalyserNode on first user gesture. */
  ensureAudioGraph() {
    if (this.audioCtx) {
      if (this.audioCtx.state === 'suspended') {
        this.audioCtx.resume().catch(() => {});
      }
      return;
    }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) {
      return;
    }
    try {
      this.audioCtx = new Ctx();
      this.mediaSource = this.audioCtx.createMediaElementSource(
          this.dom.auditionAudio);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.78;
      this.fftBins = new Uint8Array(this.analyser.frequencyBinCount);

      this.mediaSource.connect(this.analyser);
      this.analyser.connect(this.audioCtx.destination);
      if (this.playfield) {
        this.playfield.bindAudio(this.dom.auditionAudio, this.audioCtx);
      }
    } catch (err) {
      this.audioCtx = null;
      this.analyser = null;
    }
  }

  /** Toggles audition audio play/pause state. */
  togglePlayPause() {
    if (!this.state.currentJob) {
      return;
    }
    const audio = this.dom.auditionAudio;
    this.ensureAudioGraph();
    if (audio.paused) {
      audio.play().catch((err) => {
        this.showToast(`Playback blocked: ${err.message}`, 'warn');
      });
    } else {
      audio.pause();
    }
  }

  /**
   * Handles audio play/pause UI updates, playfield loop, and FFT loop.
   * @param {boolean} isPlaying
   */
  onAudioPlayState(isPlaying) {
    this.dom.transportPlayLabel.textContent = isPlaying ? 'Pause' : 'Play';
    const useEl = this.dom.transportPlayIcon.querySelector('use');
    if (useEl) {
      useEl.setAttribute('href', isPlaying ? '#icon-pause' : '#icon-play');
    }

    if (this.playfield) {
      if (isPlaying) {
        this.playfield.start();
      } else {
        this.playfield.stop();
        this.playfield.renderAtTimeMs((this.dom.auditionAudio.currentTime || 0) * 1000);
      }
    }

    if (isPlaying) {
      this.startWaveformRaf();
    } else {
      this.stopWaveformRaf();
      if (this.backdrop) {
        this.backdrop.setAudioEnergy(0, 0, 0);
      }
      this.drawWaveform();
    }
  }

  /**
   * Updates playfield engine options and redraws immediately when paused.
   * @param {!Object} partial
   */
  updatePlayfieldOptions(partial) {
    Object.assign(this.state.playfieldOptions, partial);
    if (this.playfield) {
      this.playfield.setOptions(partial);
      if (this.dom.auditionAudio.paused) {
        this.playfield.renderAtTimeMs(
            (this.dom.auditionAudio.currentTime || 0) * 1000);
      }
    }
  }

  /**
   * Seeks audio relative to currentTime by deltaSec seconds.
   * @param {number} deltaSec
   */
  seekRelativeSeconds(deltaSec) {
    const audio = this.dom.auditionAudio;
    const dur = this.getActiveDurationSec();
    if (dur <= 0) {
      return;
    }
    const next = Math.max(0, Math.min(dur, (audio.currentTime || 0) + deltaSec));
    audio.currentTime = next;
    this.updateTransportTimecode();
    if (this.playfield) {
      this.playfield.renderAtTimeMs(next * 1000);
    }
    this.drawWaveform();
  }

  /**
   * Returns current track duration in seconds from audio or preview data.
   * @return {number}
   */
  getActiveDurationSec() {
    const audioDur = this.dom.auditionAudio.duration;
    if (Number.isFinite(audioDur) && audioDur > 0) {
      return audioDur;
    }
    if (this.state.currentPreview &&
        typeof this.state.currentPreview.duration_sec === 'number') {
      return this.state.currentPreview.duration_sec;
    }
    return 0;
  }

  /** Updates timecode readout and waveform slider ARIA attributes. */
  updateTransportTimecode() {
    const cur = this.dom.auditionAudio.currentTime || 0;
    const dur = this.getActiveDurationSec();
    this.dom.transportTimecode.textContent =
        `${formatTimecode(cur)} / ${formatTimecode(dur)}`;
    const pct = dur > 0 ? Math.round((cur / dur) * 100) : 0;
    this.dom.waveformCanvas.setAttribute('aria-valuenow', String(pct));
    this.dom.waveformCanvas.setAttribute(
        'aria-valuetext',
        `${formatTimecode(cur)} of ${formatTimecode(dur)}`,
    );
  }

  /**
   * Renders post-generation truthful KPIs and 8 calibrated/raw Layer-A cards.
   * @param {!Object} job
   */
  renderMeasuredTelemetry(job) {
    const metrics = job.measured_metrics;
    if (!metrics) {
      return;
    }

    this.dom.kpiSunnySr.textContent = metrics.measured_sunny_sr.toFixed(2);
    this.dom.kpiOsuSr.textContent = metrics.measured_osu_mania_sr === null ?
        'N/A (rosu-pp-py not installed)' :
        metrics.measured_osu_mania_sr.toFixed(2);
    this.dom.kpiNoteCount.textContent =
        Number(metrics.note_count).toLocaleString();
    this.dom.kpiLnSummary.textContent = job.rc_ln_mode === 'pure_rice' ?
        '0 LN (Pure Rice)' :
        `${metrics.ln_count} clean sustains (${metrics.stub_ln_count} stubs)`;

    const summary = metrics.eval_summary || {};
    const badges = metrics.eval_badges;
    const isCalibrated = Boolean(badges && typeof badges === 'object');
    this.dom.calibrationModeNote.textContent = isCalibrated ?
        'Calibrated Layer-A badges active' :
        'Uncalibrated (raw values only)';

    for (const dim of RADAR_DIMS) {
      const card = document.querySelector(`[data-metric-key='${dim.key}']`);
      const valEl = document.querySelector(`[data-metric-val='${dim.key}']`);
      const badgeEl = document.querySelector(`[data-metric-badge='${dim.key}']`);
      const raw = summary[dim.key];

      if (valEl) {
        valEl.textContent = typeof raw === 'number' ? dim.format(raw) : '--';
      }
      if (!badgeEl || !card) {
        continue;
      }

      if (isCalibrated && (badges[dim.key] === 'ok' || badges[dim.key] === 'warn')) {
        const status = badges[dim.key];
        card.dataset.badge = status;
        badgeEl.hidden = false;
        badgeEl.dataset.state = status;
        badgeEl.replaceChildren(
            this.createSvgIcon(
                status === 'ok' ? 'icon-check' : 'icon-warn',
                'icon-xs',
            ),
        );
        const textNode = document.createElement('span');
        textNode.textContent = status === 'ok' ? 'OK' : 'Warn';
        badgeEl.appendChild(textNode);
      } else {
        delete card.dataset.badge;
        badgeEl.hidden = true;
        badgeEl.replaceChildren();
      }
    }
  }

  /**
   * Computes polygon coordinates and updates the 8-dim Layer-A SVG Radar HUD
   * (single Cyan polygon normally, or Cyan Slot A vs Magenta Slot B dual
   * overlay in Compare mode).
   */
  renderRadarHud() {
    const jobA = this.state.compareMode && this.state.slotAJobId ?
        this.state.jobCache.get(this.state.slotAJobId) :
        this.state.currentJob;
    const jobB = this.state.compareMode && this.state.slotBJobId ?
        this.state.jobCache.get(this.state.slotBJobId) :
        null;

    this.applyRadarPolygon(
        jobA ? jobA.measured_metrics : null,
        this.dom.radarPolyA,
        this.dom.radarDotsA,
    );

    const showB = Boolean(this.state.compareMode && jobB && jobB.measured_metrics);
    this.dom.radarPolyB.toggleAttribute('hidden', !showB);
    this.dom.radarDotsB.toggleAttribute('hidden', !showB);
    if (showB) {
      this.applyRadarPolygon(
          jobB.measured_metrics,
          this.dom.radarPolyB,
          this.dom.radarDotsB,
      );
    }
  }

  /**
   * Updates SVG polygon vertices and vertex dots for a single EvalSummary.
   * @param {?Object} metrics
   * @param {!Element} polyEl
   * @param {!Element} dotsGroup
   */
  applyRadarPolygon(metrics, polyEl, dotsGroup) {
    const summary = metrics && metrics.eval_summary ? metrics.eval_summary : null;
    const points = [];
    const circles = dotsGroup.querySelectorAll('circle');

    for (let i = 0; i < RADAR_DIMS.length; i += 1) {
      const dim = RADAR_DIMS[i];
      const raw = summary && typeof summary[dim.key] === 'number' ?
          summary[dim.key] : 0;
      const rNorm = summary ? Math.max(0.08, dim.norm(raw)) : 0;
      const angle = -Math.PI / 2 + i * (Math.PI / 4);
      const x = RADAR_CX + Math.cos(angle) * RADAR_RADIUS * rNorm;
      const y = RADAR_CY + Math.sin(angle) * RADAR_RADIUS * rNorm;
      points.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      if (circles[i]) {
        circles[i].setAttribute('cx', x.toFixed(1));
        circles[i].setAttribute('cy', y.toFixed(1));
      }
    }
    polyEl.setAttribute('points', points.join(' '));
  }

  /**
   * Pins a job to Slot A or Slot B for synchronized dual comparison.
   * @param {'A'|'B'} slot
   * @param {!Object=} explicitJob
   */
  pinCurrentJobToSlot(slot, explicitJob = null) {
    const targetJob = explicitJob || this.state.currentJob;
    if (!targetJob || targetJob.status !== 'COMPLETED') {
      return;
    }
    this.state.jobCache.set(targetJob.job_id, targetJob);
    if (slot === 'A') {
      this.state.slotAJobId = targetJob.job_id;
    } else {
      this.state.slotBJobId = targetJob.job_id;
    }

    if (this.state.slotAJobId && this.state.slotBJobId) {
      this.state.compareMode = true;
    }
    this.syncSlotControlsUi();
    this.renderRadarHud();
    this.renderHistoryList();
    this.showToast(
        `Pinned "${targetJob.filename}" (${formatDifficulty(targetJob.difficulty)}) ` +
        `to Slot ${slot}.`,
        'ok',
    );
  }

  /** Toggles dual Slot A/B Compare mode and switches active slot if needed. */
  toggleCompareMode() {
    if (!this.state.slotAJobId || !this.state.slotBJobId) {
      this.showToast('Pin two completed charts to Slot A and Slot B first.', 'info');
      return;
    }
    const nextSlot = this.state.activeSlot === 'A' ? 'B' : 'A';
    this.state.compareMode = true;
    this.activateCompareSlot(nextSlot);
  }

  /**
   * Switches Step 3 stage between pinned Slot A and Slot B preserving audio
   * playback time and rendering dual Radar overlay via View Transition.
   * @param {'A'|'B'} slot
   * @return {!Promise<void>}
   */
  async activateCompareSlot(slot) {
    const jobId = slot === 'A' ? this.state.slotAJobId : this.state.slotBJobId;
    if (!jobId) {
      this.showToast(`Slot ${slot} is empty. Pin a completed chart first.`, 'info');
      return;
    }
    let job = this.state.jobCache.get(jobId);
    if (!job) {
      try {
        job = await apiFetchJson(`/api/v4/jobs/${jobId}`);
        this.state.jobCache.set(jobId, job);
      } catch (err) {
        this.showToast(`Unable to load Slot ${slot}: ${err.message}`, 'error');
        return;
      }
    }

    const audio = this.dom.auditionAudio;
    const savedTime = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
    const wasPlaying = !audio.paused;
    this.state.activeSlot = slot;
    await this.loadCompletedJobIntoStage(job, false, savedTime, wasPlaying);
  }

  /** Synchronizes Slot A/B pills, compare banner, and header quick switch. */
  syncSlotControlsUi() {
    const hasA = Boolean(this.state.slotAJobId);
    const hasB = Boolean(this.state.slotBJobId);
    const hasBoth = hasA && hasB;

    this.dom.headerAbSwitch.hidden = !(hasA || hasB);
    this.dom.headerSlotA.disabled = !hasA;
    this.dom.headerSlotB.disabled = !hasB;
    this.dom.headerSlotA.setAttribute(
        'aria-pressed', this.state.activeSlot === 'A' ? 'true' : 'false');
    this.dom.headerSlotB.setAttribute(
        'aria-pressed', this.state.activeSlot === 'B' ? 'true' : 'false');

    const curId = this.state.currentJob ? this.state.currentJob.job_id : null;
    this.dom.pinSlotABtn.setAttribute(
        'aria-pressed', curId && curId === this.state.slotAJobId ? 'true' : 'false');
    this.dom.pinSlotBBtn.setAttribute(
        'aria-pressed', curId && curId === this.state.slotBJobId ? 'true' : 'false');

    this.dom.toggleCompareBtn.disabled = !hasBoth;
    this.dom.toggleCompareBtn.setAttribute(
        'aria-pressed', this.state.compareMode && hasBoth ? 'true' : 'false');
    this.dom.toggleCompareLabel.textContent = hasBoth ?
        `Switch to ${this.state.activeSlot === 'A' ? 'Slot B' : 'Slot A'}` :
        'Compare A/B';

    const jobA = this.state.slotAJobId ?
        this.state.jobCache.get(this.state.slotAJobId) : null;
    const jobB = this.state.slotBJobId ?
        this.state.jobCache.get(this.state.slotBJobId) : null;

    this.dom.compareSummaryStrip.hidden = !hasBoth;
    if (hasBoth) {
      this.dom.compareSlotALabel.textContent = jobA ?
          `A: ${formatDifficulty(jobA.difficulty)} (${jobA.measured_metrics ? jobA.measured_metrics.measured_sunny_sr.toFixed(2) : '--'} SR)` :
          'Slot A';
      this.dom.compareSlotBLabel.textContent = jobB ?
          `B: ${formatDifficulty(jobB.difficulty)} (${jobB.measured_metrics ? jobB.measured_metrics.measured_sunny_sr.toFixed(2) : '--'} SR)` :
          'Slot B';
    }

    if (curId && curId === this.state.slotBJobId && curId !== this.state.slotAJobId) {
      this.dom.activeSlotTag.textContent = 'Slot B';
      this.dom.activeSlotTag.dataset.slot = 'B';
    } else if (curId && curId === this.state.slotAJobId) {
      this.dom.activeSlotTag.textContent = 'Slot A';
      this.dom.activeSlotTag.dataset.slot = 'A';
    } else {
      this.dom.activeSlotTag.textContent = 'Active';
      this.dom.activeSlotTag.dataset.slot = this.state.activeSlot;
    }
  }

  /**
   * Fetches paginated session history via GET /api/v4/jobs.
   * @param {number} page
   * @param {boolean} silent
   * @return {!Promise<void>}
   */
  async loadHistoryPage(page, silent) {
    try {
      const data = await apiFetchJson(
          `/api/v4/jobs?page=${page}&page_size=${HISTORY_PAGE_SIZE}`);
      const items = Array.isArray(data.items) ? data.items : [];
      const meta = data.pagination || {
        page: 1,
        total_items: 0,
        total_pages: 0,
      };

      for (const job of items) {
        this.state.jobCache.set(job.job_id, job);
      }
      this.state.historyItems = items;
      this.state.historyPage = meta.page || 1;
      this.state.historyTotalPages = Math.max(1, meta.total_pages || 1);
      this.dom.historyCountBadge.textContent = String(meta.total_items || 0);
      this.dom.historyPageInfo.textContent =
          `Page ${this.state.historyPage} / ${this.state.historyTotalPages}`;
      this.dom.historyPrevBtn.disabled = this.state.historyPage <= 1;
      this.dom.historyNextBtn.disabled =
          this.state.historyPage >= this.state.historyTotalPages;

      this.renderHistoryList();
    } catch (err) {
      if (!silent) {
        this.showToast(`Could not load session history: ${err.message}`, 'error');
      }
    }
  }

  /** Renders Session History rows strictly via DOM APIs and textContent. */
  renderHistoryList() {
    const container = this.dom.historyList;
    container.replaceChildren();

    if (this.state.historyItems.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'history-empty';
      empty.textContent =
          'No generated charts in this session yet. Upload an audio track ' +
          'and click Synthesize 4K Chart.';
      container.appendChild(empty);
      return;
    }

    const curId = this.state.currentJob ? this.state.currentJob.job_id : null;
    for (const job of this.state.historyItems) {
      const row = document.createElement('article');
      row.className = 'history-row';
      row.setAttribute('role', 'listitem');
      row.dataset.selected = job.job_id === curId ? 'true' : 'false';

      const mainBtn = document.createElement('button');
      mainBtn.type = 'button';
      mainBtn.className = 'history-row-main';
      mainBtn.disabled = job.status !== 'COMPLETED';
      mainBtn.addEventListener('click', () => {
        this.closeHistoryDrawer();
        this.loadCompletedJobIntoStage(job, true);
      });

      const topLine = document.createElement('div');
      topLine.className = 'history-row-top';
      const title = document.createElement('span');
      title.className = 'history-filename';
      title.textContent = job.filename || 'Untitled audio';
      const statusPill = document.createElement('span');
      statusPill.className = 'meta-chip';
      statusPill.textContent = job.status;
      topLine.append(title, statusPill);

      const metaLine = document.createElement('span');
      metaLine.className = 'history-meta';
      const srText = job.measured_metrics ?
          ` · ${job.measured_metrics.measured_sunny_sr.toFixed(2)} SR` : '';
      metaLine.textContent =
          `${formatDifficulty(job.difficulty)} · ${job.rc_ln_mode}${srText}`;

      mainBtn.append(topLine, metaLine);
      row.appendChild(mainBtn);

      if (job.status === 'COMPLETED') {
        const actions = document.createElement('div');
        actions.className = 'history-row-actions';

        const loadBtn = document.createElement('button');
        loadBtn.type = 'button';
        loadBtn.className = 'chip-btn';
        loadBtn.textContent = 'Audition';
        loadBtn.addEventListener('click', () => {
          this.closeHistoryDrawer();
          this.loadCompletedJobIntoStage(job, true);
        });

        const slotGroup = document.createElement('div');
        slotGroup.className = 'pf-toggle-group';

        const pinA = document.createElement('button');
        pinA.type = 'button';
        pinA.className = 'chip-btn';
        pinA.textContent = 'Pin A';
        pinA.setAttribute(
            'aria-pressed', this.state.slotAJobId === job.job_id ? 'true' : 'false');
        pinA.addEventListener('click', () => {
          this.pinCurrentJobToSlot('A', job);
        });

        const pinB = document.createElement('button');
        pinB.type = 'button';
        pinB.className = 'chip-btn';
        pinB.textContent = 'Pin B';
        pinB.setAttribute(
            'aria-pressed', this.state.slotBJobId === job.job_id ? 'true' : 'false');
        pinB.addEventListener('click', () => {
          this.pinCurrentJobToSlot('B', job);
        });

        slotGroup.append(pinA, pinB);
        actions.append(loadBtn, slotGroup);
        row.appendChild(actions);
      }

      container.appendChild(row);
    }
  }

  /** Initializes interactive Waveform + Live FFT + Density Heatmap canvas. */
  initWaveformCanvas() {
    const canvas = this.dom.waveformCanvas;
    const resizeCanvas = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(240, Math.round(rect.width * dpr));
      const h = Math.max(120, Math.round(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      this.drawWaveform();
    };

    if (typeof ResizeObserver === 'function') {
      this.waveformResizeObserver = new ResizeObserver(resizeCanvas);
      this.waveformResizeObserver.observe(canvas);
    }
    resizeCanvas();

    const seekFromPointer = (clientX) => {
      const rect = canvas.getBoundingClientRect();
      const frac = clamp01((clientX - rect.left) / Math.max(1, rect.width));
      const dur = this.getActiveDurationSec();
      if (dur <= 0) {
        return;
      }
      const nextTime = frac * dur;
      this.dom.auditionAudio.currentTime = nextTime;
      this.updateTransportTimecode();
      if (this.playfield) {
        this.playfield.renderAtTimeMs(nextTime * 1000);
      }
      this.drawWaveform();
    };

    canvas.addEventListener('pointerdown', (event) => {
      if (!this.state.currentJob) {
        return;
      }
      this.ensureAudioGraph();
      this.state.isScrubbing = true;
      canvas.setPointerCapture(event.pointerId);
      seekFromPointer(event.clientX);
    });

    canvas.addEventListener('pointermove', (event) => {
      const rect = canvas.getBoundingClientRect();
      this.state.waveformHoverFrac =
          clamp01((event.clientX - rect.left) / Math.max(1, rect.width));
      if (this.state.isScrubbing) {
        seekFromPointer(event.clientX);
      } else {
        this.drawWaveform();
      }
    });

    const endScrub = () => {
      this.state.isScrubbing = false;
    };
    canvas.addEventListener('pointerup', endScrub);
    canvas.addEventListener('pointercancel', endScrub);
    canvas.addEventListener('pointerleave', () => {
      this.state.waveformHoverFrac = null;
      this.state.isScrubbing = false;
      this.drawWaveform();
    });

    canvas.addEventListener('keydown', (event) => {
      if (!this.state.currentJob) {
        return;
      }
      if (event.key === 'ArrowLeft') {
        event.preventDefault();
        event.stopPropagation();
        this.seekRelativeSeconds(-5);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        event.stopPropagation();
        this.seekRelativeSeconds(5);
      } else if (event.code === 'Space') {
        event.preventDefault();
        event.stopPropagation();
        this.togglePlayPause();
      }
    });
  }

  /** Starts RAF loop for live FFT spectrum and reactive shader energy. */
  startWaveformRaf() {
    if (this.waveformRafId) {
      return;
    }
    const tick = () => {
      if (this.dom.auditionAudio.paused) {
        this.waveformRafId = 0;
        return;
      }
      this.sampleAudioEnergy();
      this.drawWaveform();
      this.waveformRafId = window.requestAnimationFrame(tick);
    };
    this.waveformRafId = window.requestAnimationFrame(tick);
  }

  /** Stops the waveform & FFT animation loop. */
  stopWaveformRaf() {
    if (this.waveformRafId) {
      window.cancelAnimationFrame(this.waveformRafId);
      this.waveformRafId = 0;
    }
  }

  /** Reads AnalyserNode bins and feeds bass/mid/high energy to LiquidBackdrop. */
  sampleAudioEnergy() {
    if (!this.analyser || !this.fftBins) {
      return;
    }
    this.analyser.getByteFrequencyData(this.fftBins);
    const n = this.fftBins.length;
    const bassEnd = Math.max(1, Math.floor(n * 0.12));
    const midEnd = Math.max(bassEnd + 1, Math.floor(n * 0.45));

    let bassSum = 0;
    for (let i = 0; i < bassEnd; i += 1) {
      bassSum += this.fftBins[i];
    }
    let midSum = 0;
    for (let i = bassEnd; i < midEnd; i += 1) {
      midSum += this.fftBins[i];
    }
    let highSum = 0;
    for (let i = midEnd; i < n; i += 1) {
      highSum += this.fftBins[i];
    }

    const bass = clamp01(bassSum / (bassEnd * 255));
    const mid = clamp01(midSum / ((midEnd - bassEnd) * 255));
    const high = clamp01(highSum / (Math.max(1, n - midEnd) * 255));
    if (this.backdrop) {
      this.backdrop.setAudioEnergy(bass, mid, high);
    }
  }

  /**
   * Maps normalized density [0..1] to an OLED heatmap color string.
   * @param {number} norm
   * @return {string}
   */
  heatmapColor(norm) {
    const t = clamp01(norm);
    if (t < 0.25) {
      const k = t / 0.25;
      return `rgb(${Math.round(14 + k * 20)}, ${Math.round(24 + k * 66)}, ${Math.round(52 + k * 120)})`;
    }
    if (t < 0.55) {
      const k = (t - 0.25) / 0.3;
      return `rgb(${Math.round(34 + k * 105)}, ${Math.round(90 + k * 121)}, ${Math.round(172 + k * 66)})`;
    }
    if (t < 0.82) {
      const k = (t - 0.55) / 0.27;
      return `rgb(${Math.round(139 + k * 105)}, ${Math.round(211 - k * 148)}, ${Math.round(238 - k * 144)})`;
    }
    const k = (t - 0.82) / 0.18;
    return `rgb(${Math.round(244 + k * 11)}, ${Math.round(63 + k * 115)}, ${Math.round(94 - k * 60)})`;
  }

  /** Draws waveform peaks, redlines, live FFT overlay, and density heatmap. */
  drawWaveform() {
    const canvas = this.dom.waveformCanvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return;
    }

    const w = canvas.width;
    const h = canvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const heatmapH = Math.round(h * 0.22);
    const waveH = h - heatmapH - Math.round(2 * dpr);
    const waveMidY = waveH * 0.5;

    ctx.clearRect(0, 0, w, h);

    // Deep obsidian oscilloscope backdrop
    const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
    bgGrad.addColorStop(0, '#070a16');
    bgGrad.addColorStop(1, '#04050b');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Center axis hairline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = Math.max(1, dpr * 0.8);
    ctx.beginPath();
    ctx.moveTo(0, waveMidY);
    ctx.lineTo(w, waveMidY);
    ctx.moveTo(0, waveH);
    ctx.lineTo(w, waveH);
    ctx.stroke();

    const preview = this.state.currentPreview;
    const durSec = this.getActiveDurationSec();
    const curSec = this.dom.auditionAudio.currentTime || 0;
    const progress = durSec > 0 ? clamp01(curSec / durSec) : 0;
    const isSlotB = this.state.activeSlot === 'B';
    const accentPrimary = isSlotB ? '#f43f5e' : '#22d3ee';
    const accentGlow = isSlotB ? 'rgba(244, 63, 94, 0.32)' : 'rgba(34, 211, 238, 0.28)';

    // ArrowVortex redlines (measure markers)
    if (preview && Array.isArray(preview.red_lines) && durSec > 0) {
      ctx.strokeStyle = 'rgba(139, 92, 246, 0.26)';
      ctx.lineWidth = Math.max(1, dpr * 0.75);
      for (const rl of preview.red_lines) {
        const beatMs = Number(rl.beat_length_ms) || 500;
        const meter = Math.max(1, Number(rl.meter) || 4);
        const barMs = beatMs * meter;
        if (barMs < 120) {
          continue;
        }
        const totalMs = durSec * 1000;
        for (let t = Number(rl.time_ms) || 0; t < totalMs; t += barMs * 4) {
          if (t < 0) {
            continue;
          }
          const x = (t / totalMs) * w;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, waveH);
          ctx.stroke();
        }
      }
    }

    // Live Web Audio FFT spectrum overlay (when playing & motion allowed)
    if (this.analyser && this.fftBins && !this.dom.auditionAudio.paused &&
        !REDUCED_MOTION_QUERY.matches) {
      const bins = Math.min(64, this.fftBins.length);
      const barW = w / bins;
      ctx.fillStyle = accentGlow;
      for (let i = 0; i < bins; i += 1) {
        const mag = this.fftBins[i] / 255;
        const barH = mag * waveH * 0.82;
        ctx.fillRect(
            i * barW + 1,
            waveH - barH,
            Math.max(1, barW - 2),
            barH,
        );
      }
    }

    // 640-bin mirrored waveform peaks
    if (preview && Array.isArray(preview.waveform_peaks) &&
        preview.waveform_peaks.length > 0) {
      const peaks = preview.waveform_peaks;
      const stepX = w / peaks.length;
      const maxAmp = waveH * 0.44;
      for (let i = 0; i < peaks.length; i += 1) {
        const frac = i / peaks.length;
        const amp = Math.max(dpr, clamp01(peaks[i]) * maxAmp);
        ctx.fillStyle = frac <= progress ?
            accentPrimary : 'rgba(148, 163, 184, 0.34)';
        ctx.fillRect(
            i * stepX,
            waveMidY - amp,
            Math.max(1, stepX - 0.6),
            amp * 2,
        );
      }
    } else {
      ctx.fillStyle = 'rgba(154, 167, 191, 0.72)';
      ctx.font =
          `${Math.round(11.5 * dpr)}px 'Cascadia Mono', 'JetBrains Mono', monospace`;
      ctx.textAlign = 'center';
      ctx.fillText(
          'Waveform, FFT Spectrum & Density Heatmap ready after synthesis',
          w * 0.5,
          waveMidY + 4 * dpr,
      );
    }

    // 160-bin Density Heatmap Climax Bar (bottom strip)
    const heatY = waveH + Math.round(2 * dpr);
    if (preview && Array.isArray(preview.density_heatmap) &&
        preview.density_heatmap.length > 0) {
      const bins = preview.density_heatmap;
      let maxNps = 1;
      for (const nps of bins) {
        if (nps > maxNps) {
          maxNps = nps;
        }
      }
      const binW = w / bins.length;
      for (let i = 0; i < bins.length; i += 1) {
        const norm = bins[i] / maxNps;
        ctx.fillStyle = this.heatmapColor(norm);
        const barH = Math.max(heatmapH * 0.25, heatmapH * (0.3 + norm * 0.7));
        ctx.fillRect(
            i * binW,
            heatY + (heatmapH - barH),
            Math.ceil(binW),
            barH,
        );
      }

      // Micro legend tag inside heatmap bar
      ctx.fillStyle = 'rgba(4, 6, 13, 0.72)';
      ctx.fillRect(6 * dpr, heatY + 3 * dpr, 84 * dpr, 15 * dpr);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = `600 ${Math.round(9.5 * dpr)}px monospace`;
      ctx.textAlign = 'left';
      ctx.fillText(`DENSITY ${maxNps.toFixed(1)}`, 10 * dpr, heatY + 13.5 * dpr);
    }

    // Playhead cursor
    if (durSec > 0) {
      const px = progress * w;
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = Math.max(1.5, 1.8 * dpr);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();

      ctx.fillStyle = accentPrimary;
      ctx.beginPath();
      ctx.moveTo(px - 5 * dpr, 0);
      ctx.lineTo(px + 5 * dpr, 0);
      ctx.lineTo(px, 7 * dpr);
      ctx.closePath();
      ctx.fill();
    }

    // Hover hairline & timecode tooltip
    if (this.state.waveformHoverFrac !== null && durSec > 0) {
      const hx = this.state.waveformHoverFrac * w;
      const hoverSec = this.state.waveformHoverFrac * durSec;
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.45)';
      ctx.lineWidth = Math.max(1, dpr);
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, h);
      ctx.stroke();

      const label = formatTimecode(hoverSec);
      const pillW = 58 * dpr;
      const pillH = 18 * dpr;
      const pillX = Math.max(4 * dpr, Math.min(w - pillW - 4 * dpr, hx - pillW / 2));
      ctx.fillStyle = 'rgba(14, 17, 32, 0.92)';
      ctx.fillRect(pillX, 6 * dpr, pillW, pillH);
      ctx.strokeStyle = accentPrimary;
      ctx.strokeRect(pillX, 6 * dpr, pillW, pillH);
      ctx.fillStyle = '#f8fafc';
      ctx.font = `600 ${Math.round(10 * dpr)}px monospace`;
      ctx.textAlign = 'center';
      ctx.fillText(label, pillX + pillW / 2, 18.5 * dpr);
    }
  }

  /** Releases timers, observers, and canvas engines cleanly on page unload. */
  destroy() {
    this.stopJobPolling();
    this.stopWaveformRaf();
    if (this.waveformResizeObserver) {
      this.waveformResizeObserver.disconnect();
      this.waveformResizeObserver = null;
    }
    if (this.drawerObserver) {
      this.drawerObserver.disconnect();
      this.drawerObserver = null;
    }
    if (this.backdrop) {
      this.backdrop.destroy();
      this.backdrop = null;
    }
    if (this.playfield) {
      this.playfield.destroy();
      this.playfield = null;
    }
  }
}

/** Boots the Studio controller once the DOM is ready. */
function bootstrapStudio() {
  const studio = new LiquidStudioApp();
  studio.init();
  window.addEventListener('pagehide', () => {
    studio.destroy();
  }, {once: true});
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrapStudio, {once: true});
} else {
  bootstrapStudio();
}

export {LiquidStudioApp};
