/**
 * @fileoverview 60fps 4K osu!mania real-time falling-note preview engine
 * synchronized to HTMLAudioElement playback with binary-search culling,
 * 3 classic skins (bar/circle/arrow), LN sustain beams, hitsound accents,
 * hit-burst particle pool, and Web Audio lookahead metronome synthesizer.
 */

/** @const {number} */
const LANE_COUNT = 4;

/** @const {number} */
const MAX_DPR = 2.0;

/** @const {number} */
const MIN_APPROACH_MS = 200;

/** @const {number} */
const MAX_APPROACH_MS = 1000;

/** @const {number} */
const MIN_OFFSET_MS = -100;

/** @const {number} */
const MAX_OFFSET_MS = 100;

/** @const {number} */
const PAST_GRACE_MS = 34;

/** @const {number} */
const SPAWN_MARGIN_MS = 70;

/** @const {number} */
const MAX_PARTICLES = 96;

/** @const {number} */
const METRONOME_LOOKAHEAD_MS = 85;

/** @const {!Array<string>} */
const KEY_LABELS = ['D', 'F', 'J', 'K'];

/**
 * Arrow rotation angles (radians) per 4K lane: Left, Down, Up, Right.
 * @const {!Array<number>}
 */
const ARROW_ANGLES = [
  Math.PI,
  Math.PI * 0.5,
  -Math.PI * 0.5,
  0,
];

/**
 * Slot A & Slot B lane color palettes (outer lanes 0/3 vs inner lanes 1/2).
 * @const {!Object<string, !Object>}
 */
const SLOT_PALETTES = {
  'A': {
    outer: {
      hex: '#22d3ee',
      bright: '#ecfeff',
      rim: '#06b6d4',
      rgb: [34, 211, 238],
    },
    inner: {
      hex: '#a78bfa',
      bright: '#f5f3ff',
      rim: '#8b5cf6',
      rgb: [167, 139, 250],
    },
    receptorRgb: [34, 211, 238],
    railRgb: [34, 211, 238],
    hudAccent: '#22d3ee',
  },
  'B': {
    outer: {
      hex: '#f43f5e',
      bright: '#fff1f2',
      rim: '#e11d48',
      rgb: [244, 63, 94],
    },
    inner: {
      hex: '#fbbf24',
      bright: '#fffbeb',
      rim: '#f59e0b',
      rgb: [251, 191, 36],
    },
    receptorRgb: [244, 63, 94],
    railRgb: [244, 63, 94],
    hudAccent: '#f43f5e',
  },
};

/**
 * Formats an RGB triplet and alpha into a CSS rgba() string.
 * @param {!Array<number>} rgb
 * @param {number} alpha
 * @return {string}
 */
function rgbaStr(rgb, alpha) {
  const a = clamp(alpha, 0, 1).toFixed(3);
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a})`;
}

/**
 * Clamps a numeric value to [min, max].
 * @param {number} value
 * @param {number} min
 * @param {number} max
 * @return {number}
 */
function clamp(value, min, max) {
  if (!Number.isFinite(value)) {
    return min;
  }
  if (value < min) {
    return min;
  }
  if (value > max) {
    return max;
  }
  return value;
}

/**
 * Formats milliseconds as MM:SS.d (or MM:SS when includeTenths is false).
 * @param {number} ms
 * @param {boolean} includeTenths
 * @return {string}
 */
function formatTimeMs(ms, includeTenths) {
  const safeMs = Math.max(0, Number.isFinite(ms) ? ms : 0);
  const totalSec = safeMs / 1000;
  const mins = Math.floor(totalSec / 60);
  const secs = Math.floor(totalSec % 60);
  const minStr = mins < 10 ? `0${mins}` : String(mins);
  const secStr = secs < 10 ? `0${secs}` : String(secs);
  if (!includeTenths) {
    return `${minStr}:${secStr}`;
  }
  const tenths = Math.floor((safeMs % 1000) / 100);
  return `${minStr}:${secStr}.${tenths}`;
}

/**
 * Returns first index in sorted typed array where arr[i] >= target.
 * @param {!Float64Array} arr
 * @param {number} target
 * @return {number}
 */
function lowerBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/**
 * Returns first index in sorted typed array where arr[i] > target.
 * @param {!Float64Array} arr
 * @param {number} target
 * @return {number}
 */
function upperBound(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] <= target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/**
 * Traces a rounded rectangle path cleanly without relying on ctx.roundRect.
 * @param {!CanvasRenderingContext2D} ctx
 * @param {number} x
 * @param {number} y
 * @param {number} w
 * @param {number} h
 * @param {number} r
 */
function traceRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

/**
 * Traces a directional DDR/StepMania arrow chevron centered at (0, 0)
 * pointing right (+X) inside a half-extent radius.
 * @param {!CanvasRenderingContext2D} ctx
 * @param {number} radius
 */
function traceArrowPath(ctx, radius) {
  const tipX = radius * 0.98;
  const wingX = -radius * 0.08;
  const wingY = radius * 0.88;
  const notchX = radius * 0.08;
  const shaftY = radius * 0.34;
  const tailX = -radius * 0.92;

  ctx.beginPath();
  ctx.moveTo(tipX, 0);
  ctx.lineTo(wingX, -wingY);
  ctx.lineTo(wingX - radius * 0.24, -wingY + radius * 0.24);
  ctx.lineTo(notchX, -shaftY);
  ctx.lineTo(tailX, -shaftY);
  ctx.lineTo(tailX, shaftY);
  ctx.lineTo(notchX, shaftY);
  ctx.lineTo(wingX - radius * 0.24, wingY - radius * 0.24);
  ctx.lineTo(wingX, wingY);
  ctx.closePath();
}

/**
 * 60fps 4K osu!mania real-time falling-note preview stage engine.
 */
class ManiaPlayfieldEngine {
  /**
   * @param {?HTMLCanvasElement} canvasEl Target 4K playfield canvas.
   * @param {!Object=} initialOptions Optional initial stage configuration.
   */
  constructor(canvasEl, initialOptions) {
    /** @private {?HTMLCanvasElement} */
    this.canvas_ = canvasEl || null;

    /** @private {?CanvasRenderingContext2D} */
    this.ctx_ = null;

    /** @private {number} */
    this.cssWidth_ = 0;

    /** @private {number} */
    this.cssHeight_ = 0;

    /** @private {number} */
    this.dpr_ = 1;

    /** @private {!Object} */
    this.options_ = {
      direction: 'downscroll',
      approachMs: 500,
      skin: 'bar',
      visualOffsetMs: 0,
      metronomeEnabled: false,
      slotAccent: 'A',
    };

    /** @private {boolean} */
    this.hasChart_ = false;

    /** @private {number} */
    this.durationMs_ = 0;

    /** @private {number} */
    this.primaryBpm_ = 0;

    /** @private {number} */
    this.primaryOffsetMs_ = 0;

    /**
     * Normalized timing segments sorted by timeMs ascending.
     * @private {!Array<!Object<string, number>>}
     */
    this.redLines_ = [];

    /** @private {!Float64Array} */
    this.noteStarts_ = new Float64Array(0);
    /** @private {!Float64Array} */
    this.noteEnds_ = new Float64Array(0);
    /** @private {!Uint8Array} */
    this.noteLanes_ = new Uint8Array(0);
    /** @private {!Uint8Array} */
    this.noteHitsounds_ = new Uint8Array(0);

    /** @private {!Int32Array} */
    this.lnNoteIdx_ = new Int32Array(0);
    /** @private {!Float64Array} */
    this.lnStarts_ = new Float64Array(0);
    /** @private {!Float64Array} */
    this.lnEnds_ = new Float64Array(0);
    /** @private {!Float64Array} */
    this.lnMaxEndPrefix_ = new Float64Array(0);

    /** @private {?HTMLAudioElement} */
    this.audioEl_ = null;

    /** @private {?AudioContext} */
    this.audioCtx_ = null;

    /** @private {boolean} */
    this.ownsAudioCtx_ = false;

    /** @private {boolean} */
    this.running_ = false;

    /** @private {boolean} */
    this.destroyed_ = false;

    /** @private {number} */
    this.rafId_ = 0;

    /** @private {number} */
    this.lastFramePerfMs_ = 0;

    /** @private {number} */
    this.idlePhaseSec_ = 0;

    /** @private {number} */
    this.lastSongTimeMs_ = 0;

    /** @private {number} */
    this.clockRawAudioMs_ = 0;

    /** @private {number} */
    this.clockPerfAnchorMs_ = 0;

    /** @private {number} */
    this.clockSmoothMs_ = 0;

    /** @private {boolean} */
    this.clockPrimed_ = false;

    /** @private {number} */
    this.lastTriggerDisplayMs_ = -1;

    /** @private {number} */
    this.nextTriggerIdx_ = 0;

    /** @private {number} */
    this.scheduledMetronomeMs_ = -1;

    /** @private {number} */
    this.lastMetronomeAudioMs_ = -1;

    /** @private {!Float32Array} */
    this.laneGlow_ = new Float32Array(LANE_COUNT);

    /** @private {!Float32Array} */
    this.receptorPulse_ = new Float32Array(LANE_COUNT);

    /** @private {!Uint8Array} */
    this.laneHeld_ = new Uint8Array(LANE_COUNT);

    /** @private {number} */
    this.holdSparkTimer_ = 0;

    // Pre-allocated particle pool (zero GC churn per frame)
    /** @private {!Uint8Array} */
    this.pActive_ = new Uint8Array(MAX_PARTICLES);
    /** @private {!Float32Array} */
    this.pX_ = new Float32Array(MAX_PARTICLES);
    /** @private {!Float32Array} */
    this.pY_ = new Float32Array(MAX_PARTICLES);
    /** @private {!Float32Array} */
    this.pVx_ = new Float32Array(MAX_PARTICLES);
    /** @private {!Float32Array} */
    this.pVy_ = new Float32Array(MAX_PARTICLES);
    /** @private {!Float32Array} */
    this.pLife_ = new Float32Array(MAX_PARTICLES);
    /** @private {!Float32Array} */
    this.pMaxLife_ = new Float32Array(MAX_PARTICLES);
    /** @private {!Float32Array} */
    this.pSize_ = new Float32Array(MAX_PARTICLES);
    /** @private {!Uint8Array} */
    this.pR_ = new Uint8Array(MAX_PARTICLES);
    /** @private {!Uint8Array} */
    this.pG_ = new Uint8Array(MAX_PARTICLES);
    /** @private {!Uint8Array} */
    this.pB_ = new Uint8Array(MAX_PARTICLES);
    /** @private {number} */
    this.pCursor_ = 0;

    /** @private {boolean} */
    this.reducedMotion_ = false;

    /** @private {?MediaQueryList} */
    this.motionQuery_ = null;

    /** @private {?ResizeObserver} */
    this.resizeObserver_ = null;

    /** @private {function(number): void} */
    this.boundFrame_ = (nowMs) => {
      this.onFrame_(nowMs);
    };

    /** @private {function(): void} */
    this.boundVisibility_ = () => {
      this.onVisibilityChange_();
    };

    /** @private {function(): void} */
    this.boundMotionChange_ = () => {
      this.onMotionPreferenceChange_();
    };

    /** @private {function(): void} */
    this.boundWindowResize_ = () => {
      this.resize_();
    };

    /** @private {function(): void} */
    this.boundAudioPlay_ = () => {
      this.onAudioPlay_();
    };

    /** @private {function(): void} */
    this.boundAudioPause_ = () => {
      this.onAudioDiscontinuity_();
    };

    /** @private {function(): void} */
    this.boundAudioSeek_ = () => {
      this.onAudioSeek_();
    };

    /** @private {function(): void} */
    this.boundAudioTimeUpdate_ = () => {
      this.onAudioTimeUpdate_();
    };

    if (this.canvas_) {
      this.ctx_ = /** @type {?CanvasRenderingContext2D} */ (
          this.canvas_.getContext('2d'));
    }

    this.initEnvironment_();
    if (initialOptions) {
      this.applyOptions_(initialOptions);
    }
    this.bindObservers_();
    this.resize_();
    this.renderAtTimeMs(0);
  }

  /**
   * Loads compact chart preview payload (or null to enter standby state).
   * @param {?Object} previewData Preview JSON from job preview-data endpoint.
   */
  setChartData(previewData) {
    this.resetDynamicEffects_();
    this.resetPlaybackCursors_();

    if (!previewData || typeof previewData !== 'object') {
      this.hasChart_ = false;
      this.durationMs_ = 0;
      this.primaryBpm_ = 0;
      this.primaryOffsetMs_ = 0;
      this.redLines_ = [];
      this.noteStarts_ = new Float64Array(0);
      this.noteEnds_ = new Float64Array(0);
      this.noteLanes_ = new Uint8Array(0);
      this.noteHitsounds_ = new Uint8Array(0);
      this.lnNoteIdx_ = new Int32Array(0);
      this.lnStarts_ = new Float64Array(0);
      this.lnEnds_ = new Float64Array(0);
      this.lnMaxEndPrefix_ = new Float64Array(0);
      this.renderAtTimeMs(0);
      return;
    }

    this.hasChart_ = true;
    const durSec = Number(previewData['duration_sec']);
    this.durationMs_ = Number.isFinite(durSec) && durSec > 0 ?
        durSec * 1000 : 0;

    const pBpm = Number(previewData['primary_bpm']);
    this.primaryBpm_ = Number.isFinite(pBpm) && pBpm > 0 ? pBpm : 0;

    const pOff = Number(previewData['primary_offset_ms']);
    this.primaryOffsetMs_ = Number.isFinite(pOff) ? pOff : 0;

    this.parseRedLines_(previewData['red_lines']);
    this.parseNotes_(previewData['notes']);

    const currentMs = this.audioEl_ && Number.isFinite(
        this.audioEl_.currentTime) ?
        this.audioEl_.currentTime * 1000 : this.lastSongTimeMs_;
    this.renderAtTimeMs(currentMs);
  }

  /**
   * Binds an HTMLAudioElement and optional Web Audio AudioContext.
   * @param {?HTMLAudioElement} audioEl Source audio element.
   * @param {?AudioContext=} audioCtx Optional AudioContext for metronome.
   */
  bindAudio(audioEl, audioCtx) {
    this.unbindAudioListeners_();
    if (this.ownsAudioCtx_ && this.audioCtx_) {
      this.audioCtx_.close().catch(() => {});
      this.ownsAudioCtx_ = false;
    }

    this.audioEl_ = audioEl || null;
    this.audioCtx_ = audioCtx || null;
    this.clockPrimed_ = false;
    this.resetPlaybackCursors_();

    if (this.audioEl_) {
      this.audioEl_.addEventListener('play', this.boundAudioPlay_);
      this.audioEl_.addEventListener('pause', this.boundAudioPause_);
      this.audioEl_.addEventListener('ended', this.boundAudioPause_);
      this.audioEl_.addEventListener('seeking', this.boundAudioSeek_);
      this.audioEl_.addEventListener('seeked', this.boundAudioSeek_);
      this.audioEl_.addEventListener('timeupdate', this.boundAudioTimeUpdate_);
      const ms = Number.isFinite(this.audioEl_.currentTime) ?
          this.audioEl_.currentTime * 1000 : 0;
      this.renderAtTimeMs(ms);
    }
  }

  /**
   * Updates playfield options and immediately redraws when paused.
   * @param {!Object} partialOptions Partial option overrides.
   */
  setOptions(partialOptions) {
    if (!partialOptions || typeof partialOptions !== 'object') {
      return;
    }
    const prevMetronome = this.options_.metronomeEnabled;
    this.applyOptions_(partialOptions);

    if (this.options_.metronomeEnabled && !prevMetronome) {
      this.resetMetronomeCursor_();
    }

    if (!this.running_ || !this.isAudioPlaying_()) {
      this.renderFrame_(this.lastSongTimeMs_, false, 0);
    }
  }

  /**
   * Deterministically renders a single frame at the specified song time.
   * @param {number} timeMs Song playback position in milliseconds.
   */
  renderAtTimeMs(timeMs) {
    if (this.destroyed_) {
      return;
    }
    const safeMs = Math.max(0, Number.isFinite(timeMs) ? timeMs : 0);
    this.lastSongTimeMs_ = safeMs;
    this.clockSmoothMs_ = safeMs;
    this.clockPrimed_ = false;
    this.resetPlaybackCursors_();
    this.renderFrame_(safeMs, false, 0);
  }

  /**
   * Starts the 60fps requestAnimationFrame loop.
   */
  start() {
    if (this.destroyed_ || !this.ctx_) {
      return;
    }
    this.running_ = true;
    this.scheduleRaf_();
  }

  /**
   * Stops the animation loop cleanly.
   */
  stop() {
    this.running_ = false;
    this.cancelRaf_();
  }

  /**
   * Stops the loop and releases all listeners, observers, and resources.
   */
  destroy() {
    if (this.destroyed_) {
      return;
    }
    this.destroyed_ = true;
    this.running_ = false;
    this.cancelRaf_();
    this.unbindAudioListeners_();

    if (this.ownsAudioCtx_ && this.audioCtx_) {
      this.audioCtx_.close().catch(() => {});
      this.ownsAudioCtx_ = false;
    }
    this.audioCtx_ = null;
    this.audioEl_ = null;

    if (this.resizeObserver_) {
      this.resizeObserver_.disconnect();
      this.resizeObserver_ = null;
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('resize', this.boundWindowResize_);
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.boundVisibility_);
    }
    if (this.motionQuery_) {
      if (typeof this.motionQuery_.removeEventListener === 'function') {
        this.motionQuery_.removeEventListener(
            'change', this.boundMotionChange_);
      } else if (typeof this.motionQuery_.removeListener === 'function') {
        this.motionQuery_.removeListener(this.boundMotionChange_);
      }
      this.motionQuery_ = null;
    }

    this.ctx_ = null;
    this.canvas_ = null;
  }

  /**
   * Detects prefers-reduced-motion media query state.
   * @private
   */
  initEnvironment_() {
    if (typeof window !== 'undefined' &&
        typeof window.matchMedia === 'function') {
      this.motionQuery_ = window.matchMedia(
          '(prefers-reduced-motion: reduce)');
      this.reducedMotion_ = Boolean(this.motionQuery_.matches);
    }
  }

  /**
   * Attaches ResizeObserver, visibilitychange, and reduced-motion listeners.
   * @private
   */
  bindObservers_() {
    if (typeof ResizeObserver !== 'undefined' && this.canvas_) {
      this.resizeObserver_ = new ResizeObserver(() => {
        this.resize_();
      });
      this.resizeObserver_.observe(this.canvas_);
    } else if (typeof window !== 'undefined') {
      window.addEventListener('resize', this.boundWindowResize_);
    }

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.boundVisibility_);
    }

    if (this.motionQuery_) {
      if (typeof this.motionQuery_.addEventListener === 'function') {
        this.motionQuery_.addEventListener('change', this.boundMotionChange_);
      } else if (typeof this.motionQuery_.addListener === 'function') {
        this.motionQuery_.addListener(this.boundMotionChange_);
      }
    }
  }

  /**
   * Removes listeners from the currently bound audio element.
   * @private
   */
  unbindAudioListeners_() {
    if (!this.audioEl_) {
      return;
    }
    this.audioEl_.removeEventListener('play', this.boundAudioPlay_);
    this.audioEl_.removeEventListener('pause', this.boundAudioPause_);
    this.audioEl_.removeEventListener('ended', this.boundAudioPause_);
    this.audioEl_.removeEventListener('seeking', this.boundAudioSeek_);
    this.audioEl_.removeEventListener('seeked', this.boundAudioSeek_);
    this.audioEl_.removeEventListener('timeupdate', this.boundAudioTimeUpdate_);
  }

  /**
   * Applies validated partial options to internal state.
   * @param {!Object} partial
   * @private
   */
  applyOptions_(partial) {
    if (partial.direction === 'downscroll' ||
        partial.direction === 'upscroll') {
      this.options_.direction = partial.direction;
    }
    if (partial.approachMs !== undefined) {
      this.options_.approachMs = clamp(
          Number(partial.approachMs), MIN_APPROACH_MS, MAX_APPROACH_MS);
    }
    if (partial.skin === 'bar' ||
        partial.skin === 'circle' ||
        partial.skin === 'arrow') {
      this.options_.skin = partial.skin;
    }
    if (partial.visualOffsetMs !== undefined) {
      this.options_.visualOffsetMs = clamp(
          Number(partial.visualOffsetMs), MIN_OFFSET_MS, MAX_OFFSET_MS);
    }
    if (partial.metronomeEnabled !== undefined) {
      this.options_.metronomeEnabled = Boolean(partial.metronomeEnabled);
    }
    if (partial.slotAccent !== undefined) {
      this.options_.slotAccent =
          String(partial.slotAccent).toUpperCase() === 'B' ? 'B' : 'A';
    }
  }

  /**
   * Normalizes and sorts red_lines timing points.
   * @param {*} rawRedLines
   * @private
   */
  parseRedLines_(rawRedLines) {
    const parsed = [];
    if (Array.isArray(rawRedLines)) {
      for (const item of rawRedLines) {
        if (!item || typeof item !== 'object') {
          continue;
        }
        const timeMs = Number(item['time_ms']);
        const beatLen = Number(item['beat_length_ms']);
        const rawMeter = Number(item['meter']);
        const meter = Number.isFinite(rawMeter) && rawMeter >= 1 ?
            Math.round(rawMeter) : 4;
        if (Number.isFinite(timeMs) &&
            Number.isFinite(beatLen) &&
            beatLen > 5) {
          parsed.push({
            timeMs,
            beatLengthMs: beatLen,
            meter,
          });
        }
      }
    }

    if (parsed.length === 0 && this.primaryBpm_ > 0) {
      parsed.push({
        timeMs: this.primaryOffsetMs_,
        beatLengthMs: 60000 / this.primaryBpm_,
        meter: 4,
      });
    }

    parsed.sort((a, b) => a.timeMs - b.timeMs);
    this.redLines_ = parsed;
    if (this.primaryBpm_ <= 0 && parsed.length > 0) {
      this.primaryBpm_ = 60000 / parsed[0].beatLengthMs;
    }
  }

  /**
   * Packs notes into flat sorted typed arrays and builds LN index structures.
   * @param {*} rawNotes
   * @private
   */
  parseNotes_(rawNotes) {
    const list = [];
    if (Array.isArray(rawNotes)) {
      for (const entry of rawNotes) {
        if (!Array.isArray(entry) || entry.length < 3) {
          continue;
        }
        const startMs = Number(entry[0]);
        const rawEndMs = Number(entry[1]);
        const lane = Math.floor(Number(entry[2]));
        const hs = entry.length >= 4 ? (Math.floor(Number(entry[3])) & 255) : 0;
        if (!Number.isFinite(startMs) || lane < 0 || lane >= LANE_COUNT) {
          continue;
        }
        const endMs = Number.isFinite(rawEndMs) && rawEndMs > startMs ?
            rawEndMs : startMs;
        list.push([startMs, endMs, lane, hs]);
      }
    }

    list.sort((a, b) => (a[0] - b[0]) || (a[2] - b[2]));

    const count = list.length;
    const starts = new Float64Array(count);
    const ends = new Float64Array(count);
    const lanes = new Uint8Array(count);
    const hitsounds = new Uint8Array(count);

    let lnCount = 0;
    let maxEndMs = this.durationMs_;
    for (let i = 0; i < count; i++) {
      const n = list[i];
      starts[i] = n[0];
      ends[i] = n[1];
      lanes[i] = n[2];
      hitsounds[i] = n[3];
      if (n[1] > n[0]) {
        lnCount++;
      }
      if (n[1] > maxEndMs) {
        maxEndMs = n[1];
      }
    }

    this.noteStarts_ = starts;
    this.noteEnds_ = ends;
    this.noteLanes_ = lanes;
    this.noteHitsounds_ = hitsounds;
    if (this.durationMs_ <= 0 && maxEndMs > 0) {
      this.durationMs_ = maxEndMs;
    }

    // Build compact LN index + monotonic max-end prefix for O(log N_ln) lookup
    const lnIdx = new Int32Array(lnCount);
    const lnStarts = new Float64Array(lnCount);
    const lnEnds = new Float64Array(lnCount);
    const lnMaxPrefix = new Float64Array(lnCount);
    let cursor = 0;
    let runningMax = -Infinity;
    for (let i = 0; i < count; i++) {
      if (ends[i] > starts[i]) {
        lnIdx[cursor] = i;
        lnStarts[cursor] = starts[i];
        lnEnds[cursor] = ends[i];
        if (ends[i] > runningMax) {
          runningMax = ends[i];
        }
        lnMaxPrefix[cursor] = runningMax;
        cursor++;
      }
    }

    this.lnNoteIdx_ = lnIdx;
    this.lnStarts_ = lnStarts;
    this.lnEnds_ = lnEnds;
    this.lnMaxEndPrefix_ = lnMaxPrefix;
  }

  /**
   * Resizes backing buffer with DPR capped at MAX_DPR and redraws cleanly.
   * @private
   */
  resize_() {
    if (!this.canvas_ || !this.ctx_ || this.destroyed_) {
      return;
    }
    const rawDpr = (typeof window !== 'undefined' && window.devicePixelRatio) ?
        window.devicePixelRatio : 1;
    const dpr = clamp(rawDpr, 1.0, MAX_DPR);
    const rect = this.canvas_.getBoundingClientRect ?
        this.canvas_.getBoundingClientRect() :
        {width: this.canvas_.clientWidth, height: this.canvas_.clientHeight};
    const cssW = Math.round(rect.width || this.canvas_.clientWidth || 0);
    const cssH = Math.round(rect.height || this.canvas_.clientHeight || 0);

    if (cssW <= 0 || cssH <= 0) {
      return;
    }

    const pixelW = Math.max(1, Math.round(cssW * dpr));
    const pixelH = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas_.width !== pixelW || this.canvas_.height !== pixelH) {
      this.canvas_.width = pixelW;
      this.canvas_.height = pixelH;
    }
    this.cssWidth_ = cssW;
    this.cssHeight_ = cssH;
    this.dpr_ = dpr;

    this.renderFrame_(this.lastSongTimeMs_, false, 0);
  }

  /**
   * Handles document visibility changes cleanly.
   * @private
   */
  onVisibilityChange_() {
    if (this.destroyed_ || !this.running_) {
      return;
    }
    if (typeof document !== 'undefined' && document.hidden) {
      this.cancelRaf_();
      this.lastFramePerfMs_ = 0;
      this.clockPrimed_ = false;
    } else {
      this.scheduleRaf_();
    }
  }

  /**
   * Handles dynamic prefers-reduced-motion changes.
   * @private
   */
  onMotionPreferenceChange_() {
    if (this.destroyed_ || !this.motionQuery_) {
      return;
    }
    this.reducedMotion_ = Boolean(this.motionQuery_.matches);
    if (this.reducedMotion_) {
      this.pActive_.fill(0);
    }
    this.renderFrame_(this.lastSongTimeMs_, false, 0);
  }

  /**
   * Handles audio play event cleanly.
   * @private
   */
  onAudioPlay_() {
    if (!this.audioEl_) {
      return;
    }
    const audioMs = (Number.isFinite(this.audioEl_.currentTime) ?
        this.audioEl_.currentTime : 0) * 1000;
    this.lastSongTimeMs_ = audioMs;
    this.clockRawAudioMs_ = audioMs;
    this.clockSmoothMs_ = audioMs;
    this.clockPerfAnchorMs_ = performance.now();
    this.clockPrimed_ = true;

    const displayMs = audioMs + this.options_.visualOffsetMs;
    this.lastTriggerDisplayMs_ = displayMs;
    this.nextTriggerIdx_ = upperBound(this.noteStarts_, displayMs);
    this.scheduledMetronomeMs_ = audioMs;
    this.lastMetronomeAudioMs_ = audioMs;
  }

  /**
   * Resets playback cursors on pause/ended to avoid stale triggers.
   * @private
   */
  onAudioDiscontinuity_() {
    this.clockPrimed_ = false;
    this.resetPlaybackCursors_();
    if (this.audioEl_ && Number.isFinite(this.audioEl_.currentTime)) {
      this.lastSongTimeMs_ = this.audioEl_.currentTime * 1000;
      this.renderFrame_(this.lastSongTimeMs_, false, 0);
    }
  }

  /**
   * Handles audio seeking/seeked so particles and metronome never double-fire.
   * @private
   */
  onAudioSeek_() {
    this.clockPrimed_ = false;
    this.resetDynamicEffects_();
    this.resetPlaybackCursors_();
    if (this.audioEl_ && Number.isFinite(this.audioEl_.currentTime)) {
      const ms = this.audioEl_.currentTime * 1000;
      this.lastSongTimeMs_ = ms;
      this.clockSmoothMs_ = ms;
      this.scheduledMetronomeMs_ = ms;
      this.lastMetronomeAudioMs_ = ms;
      const displayMs = ms + this.options_.visualOffsetMs;
      this.lastTriggerDisplayMs_ = displayMs;
      this.nextTriggerIdx_ = upperBound(this.noteStarts_, displayMs);
      this.renderFrame_(ms, false, 0);
    }
  }

  /**
   * Syncs paused scrub frames whenever audio timeupdate fires.
   * @private
   */
  onAudioTimeUpdate_() {
    if (!this.audioEl_ || this.isAudioPlaying_()) {
      return;
    }
    if (Number.isFinite(this.audioEl_.currentTime)) {
      const ms = this.audioEl_.currentTime * 1000;
      if (Math.abs(ms - this.lastSongTimeMs_) > 0.5) {
        this.lastSongTimeMs_ = ms;
        this.renderFrame_(ms, false, 0);
      }
    }
  }

  /**
   * Clears particles and active lane flashes.
   * @private
   */
  resetDynamicEffects_() {
    this.laneGlow_.fill(0);
    this.receptorPulse_.fill(0);
    this.laneHeld_.fill(0);
    this.pActive_.fill(0);
  }

  /**
   * Resets hit trigger and metronome scheduling cursors.
   * @private
   */
  resetPlaybackCursors_() {
    this.lastTriggerDisplayMs_ = -1;
    this.nextTriggerIdx_ = 0;
    this.resetMetronomeCursor_();
  }

  /**
   * Resets metronome lookahead cursor to current audio time.
   * @private
   */
  resetMetronomeCursor_() {
    if (this.audioEl_ && Number.isFinite(this.audioEl_.currentTime)) {
      const ms = this.audioEl_.currentTime * 1000;
      this.scheduledMetronomeMs_ = ms;
      this.lastMetronomeAudioMs_ = ms;
    } else {
      this.scheduledMetronomeMs_ = -1;
      this.lastMetronomeAudioMs_ = -1;
    }
  }

  /**
   * Returns true if the bound audio element is actively playing.
   * @return {boolean}
   * @private
   */
  isAudioPlaying_() {
    return Boolean(
        this.audioEl_ &&
        !this.audioEl_.paused &&
        !this.audioEl_.ended &&
        this.audioEl_.readyState >= 2);
  }

  /**
   * Queues next animation frame when running and document is visible.
   * @private
   */
  scheduleRaf_() {
    this.cancelRaf_();
    if (this.destroyed_ || !this.running_) {
      return;
    }
    if (typeof document !== 'undefined' && document.hidden) {
      return;
    }
    this.lastFramePerfMs_ = 0;
    this.rafId_ = requestAnimationFrame(this.boundFrame_);
  }

  /**
   * Cancels any scheduled animation frame.
   * @private
   */
  cancelRaf_() {
    if (this.rafId_ !== 0) {
      cancelAnimationFrame(this.rafId_);
      this.rafId_ = 0;
    }
  }

  /**
   * Advances smooth playback clock and renders one 60fps frame.
   * @param {number} nowPerfMs High-resolution RAF timestamp.
   * @private
   */
  onFrame_(nowPerfMs) {
    this.rafId_ = 0;
    if (this.destroyed_ || !this.running_) {
      return;
    }
    if (typeof document !== 'undefined' && document.hidden) {
      return;
    }

    const dtSec = this.lastFramePerfMs_ > 0 ?
        clamp((nowPerfMs - this.lastFramePerfMs_) * 0.001, 0.001, 0.05) :
        0.016;
    this.lastFramePerfMs_ = nowPerfMs;
    this.idlePhaseSec_ += dtSec;

    const playing = this.isAudioPlaying_();
    let songMs = this.lastSongTimeMs_;
    if (playing && this.audioEl_) {
      songMs = this.sampleSmoothAudioClockMs_(nowPerfMs);
      this.lastSongTimeMs_ = songMs;
      if (this.options_.metronomeEnabled && this.redLines_.length > 0) {
        this.scheduleMetronomeTicks_();
      }
    } else if (this.audioEl_ && Number.isFinite(this.audioEl_.currentTime)) {
      songMs = this.audioEl_.currentTime * 1000;
      this.lastSongTimeMs_ = songMs;
      this.clockPrimed_ = false;
    }

    this.stepEffects_(dtSec);
    this.renderFrame_(songMs, playing, dtSec);

    this.rafId_ = requestAnimationFrame(this.boundFrame_);
  }

  /**
   * Smoothly interpolates HTMLAudioElement.currentTime between audio buffer
   * quanta while preventing drift when buffering.
   * @param {number} nowPerfMs
   * @return {number}
   * @private
   */
  sampleSmoothAudioClockMs_(nowPerfMs) {
    const el = this.audioEl_;
    if (!el) {
      return this.lastSongTimeMs_;
    }
    const rawMs = (Number.isFinite(el.currentTime) ? el.currentTime : 0) * 1000;
    const rate = Number.isFinite(el.playbackRate) && el.playbackRate > 0 ?
        el.playbackRate : 1.0;

    if (!this.clockPrimed_) {
      this.clockRawAudioMs_ = rawMs;
      this.clockPerfAnchorMs_ = nowPerfMs;
      this.clockSmoothMs_ = rawMs;
      this.clockPrimed_ = true;
      return rawMs;
    }

    if (Math.abs(rawMs - this.clockRawAudioMs_) > 0.01) {
      const jump = rawMs - this.clockSmoothMs_;
      this.clockRawAudioMs_ = rawMs;
      this.clockPerfAnchorMs_ = nowPerfMs;
      if (Math.abs(jump) > 40) {
        this.clockSmoothMs_ = rawMs;
      } else {
        this.clockSmoothMs_ += jump * 0.35;
      }
      return this.clockSmoothMs_;
    }

    const elapsedMs = Math.min(34, (nowPerfMs - this.clockPerfAnchorMs_) *
        rate);
    const estMs = this.clockRawAudioMs_ + Math.max(0, elapsedMs);
    if (estMs > this.clockSmoothMs_) {
      this.clockSmoothMs_ = estMs;
    }
    return this.clockSmoothMs_;
  }

  /**
   * Advances lane glow decay and active particle pool physics.
   * @param {number} dtSec
   * @private
   */
  stepEffects_(dtSec) {
    const glowDecay = Math.exp(-10.5 * dtSec);
    const pulseDecay = Math.exp(-14.0 * dtSec);
    for (let lane = 0; lane < LANE_COUNT; lane++) {
      this.laneGlow_[lane] *= glowDecay;
      this.receptorPulse_[lane] *= pulseDecay;
      if (this.laneGlow_[lane] < 0.005) {
        this.laneGlow_[lane] = 0;
      }
      if (this.receptorPulse_[lane] < 0.005) {
        this.receptorPulse_[lane] = 0;
      }
    }

    if (this.reducedMotion_) {
      return;
    }

    for (let i = 0; i < MAX_PARTICLES; i++) {
      if (this.pActive_[i] === 0) {
        continue;
      }
      this.pLife_[i] -= dtSec;
      if (this.pLife_[i] <= 0) {
        this.pActive_[i] = 0;
        continue;
      }
      this.pX_[i] += this.pVx_[i] * dtSec;
      this.pY_[i] += this.pVy_[i] * dtSec;
      this.pVx_[i] *= Math.exp(-4.5 * dtSec);
      this.pVy_[i] *= Math.exp(-3.2 * dtSec);
    }
  }

  /**
   * Computes playfield stage layout geometry for the current canvas dimensions.
   * @return {!Object<string, number>}
   * @private
   */
  computeLayout_() {
    const w = this.cssWidth_;
    const h = this.cssHeight_;
    const downscroll = this.options_.direction === 'downscroll';

    const maxRailW = Math.min(w - 28, Math.max(196, Math.min(340, h * 0.56)));
    const highwayWidth = Math.max(160, Math.round(maxRailW));
    const laneWidth = highwayWidth / LANE_COUNT;
    const highwayLeft = Math.round((w - highwayWidth) * 0.5);
    const highwayRight = highwayLeft + highwayWidth;

    const deckHeight = clamp(Math.round(h * 0.145), 50, 78);
    const receptorY = downscroll ? (h - deckHeight) : deckHeight;
    const travelPx = downscroll ? receptorY : (h - receptorY);
    const pxPerMs = travelPx / this.options_.approachMs;

    return {
      w,
      h,
      highwayWidth,
      laneWidth,
      highwayLeft,
      highwayRight,
      deckHeight,
      receptorY,
      travelPx,
      pxPerMs,
    };
  }

  /**
   * Triggers lane flashes and burst particles for notes crossing displayMs.
   * @param {number} displayMs
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @param {number} dtSec
   * @private
   */
  triggerHits_(displayMs, layout, palette, dtSec) {
    const total = this.noteStarts_.length;
    if (total === 0) {
      return;
    }

    if (this.lastTriggerDisplayMs_ < 0 ||
        displayMs < this.lastTriggerDisplayMs_ - 5 ||
        displayMs - this.lastTriggerDisplayMs_ > 150) {
      this.lastTriggerDisplayMs_ = displayMs;
      this.nextTriggerIdx_ = upperBound(this.noteStarts_, displayMs);
      return;
    }

    while (this.nextTriggerIdx_ < total &&
        this.noteStarts_[this.nextTriggerIdx_] <= displayMs) {
      const idx = this.nextTriggerIdx_;
      const lane = this.noteLanes_[idx];
      const hs = this.noteHitsounds_[idx];
      this.laneGlow_[lane] = 1.0;
      this.receptorPulse_[lane] = 1.0;

      if (!this.reducedMotion_) {
        const laneStyle = (lane === 0 || lane === 3) ?
            palette.outer : palette.inner;
        const cx = layout.highwayLeft + (lane + 0.5) * layout.laneWidth;
        const burstCount = hs !== 0 ? 9 : 6;
        this.spawnBurst_(cx, layout.receptorY, laneStyle.rgb, burstCount,
            hs !== 0);
      }
      this.nextTriggerIdx_++;
    }
    this.lastTriggerDisplayMs_ = displayMs;

    // Gentle receptor hold-sparks while LNs are actively held
    if (!this.reducedMotion_ && dtSec > 0) {
      this.holdSparkTimer_ += dtSec;
      if (this.holdSparkTimer_ >= 0.045) {
        this.holdSparkTimer_ = 0;
        for (let lane = 0; lane < LANE_COUNT; lane++) {
          if (this.laneHeld_[lane] !== 0) {
            const laneStyle = (lane === 0 || lane === 3) ?
                palette.outer : palette.inner;
            const cx = layout.highwayLeft + (lane + 0.5) * layout.laneWidth;
            this.spawnBurst_(cx, layout.receptorY, laneStyle.rgb, 2, false);
          }
        }
      }
    }
  }

  /**
   * Emits crisp hit-burst particles into the pre-allocated ring pool.
   * @param {number} cx
   * @param {number} cy
   * @param {!Array<number>} rgb
   * @param {number} count
   * @param {boolean} isAccent
   * @private
   */
  spawnBurst_(cx, cy, rgb, count, isAccent) {
    const downscroll = this.options_.direction === 'downscroll';
    const dirY = downscroll ? -1 : 1;
    for (let i = 0; i < count; i++) {
      const slot = this.pCursor_;
      this.pCursor_ = (this.pCursor_ + 1) % MAX_PARTICLES;

      const spread = ((i + 0.5) / count - 0.5) * 2.1 +
          (Math.random() - 0.5) * 0.4;
      const speed = 75 + Math.random() * 145;
      this.pActive_[slot] = 1;
      this.pX_[slot] = cx + (Math.random() - 0.5) * 14;
      this.pY_[slot] = cy;
      this.pVx_[slot] = Math.sin(spread) * speed * 1.15;
      this.pVy_[slot] = Math.cos(spread) * speed * dirY * 0.95;
      const life = 0.22 + Math.random() * 0.18;
      this.pLife_[slot] = life;
      this.pMaxLife_[slot] = life;
      this.pSize_[slot] = (isAccent ? 2.8 : 2.1) + Math.random() * 1.8;

      if (isAccent && (i % 2 === 0)) {
        this.pR_[slot] = 253;
        this.pG_[slot] = 224;
        this.pB_[slot] = 71;
      } else {
        this.pR_[slot] = rgb[0];
        this.pG_[slot] = rgb[1];
        this.pB_[slot] = rgb[2];
      }
    }
  }

  /**
   * Renders the full 4K playfield canvas for a given song timestamp.
   * @param {number} songTimeMs Song clock in milliseconds.
   * @param {boolean} isPlaying True during active forward playback.
   * @param {number} dtSec Elapsed frame delta in seconds.
   * @private
   */
  renderFrame_(songTimeMs, isPlaying, dtSec) {
    const ctx = this.ctx_;
    if (!ctx || this.cssWidth_ <= 0 || this.cssHeight_ <= 0) {
      return;
    }

    const layout = this.computeLayout_();
    const palette = SLOT_PALETTES[this.options_.slotAccent] ||
        SLOT_PALETTES['A'];
    const displayMs = songTimeMs + this.options_.visualOffsetMs;

    ctx.save();
    ctx.setTransform(this.dpr_, 0, 0, this.dpr_, 0, 0);

    // Clear stage with deep OLED obsidian surface
    this.drawBackdrop_(ctx, layout, palette);

    // Update active LN hold indicators BEFORE drawing lane columns
    this.laneHeld_.fill(0);
    if (this.hasChart_) {
      this.markActiveHolds_(displayMs);
      if (isPlaying) {
        this.triggerHits_(displayMs, layout, palette, dtSec);
      }
    }

    // Highway container, dividers, lane press glow beams, and beatlines
    this.drawHighwayBase_(ctx, layout, palette);
    if (this.hasChart_) {
      this.drawBeatlines_(ctx, layout, displayMs);
    }

    // Judgement receptors and arcade key-cap deck
    this.drawReceptors_(ctx, layout, palette);

    // Pass 1: LN sustain ribbons & hold flares; Pass 2: Crisp note heads
    if (this.hasChart_) {
      this.drawNotesAndLns_(ctx, layout, palette, displayMs);
    } else {
      this.drawStandbyPrompt_(ctx, layout, palette);
    }

    // Additive burst particles
    if (!this.reducedMotion_) {
      this.drawParticles_(ctx);
    }

    // Live Studio HUD strip (opposite edge from receptor)
    this.drawHud_(ctx, layout, palette, songTimeMs, displayMs);

    ctx.restore();
  }

  /**
   * Draws deep OLED obsidian canvas background with subtle side ambient glow.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @private
   */
  drawBackdrop_(ctx, layout, palette) {
    const {w, h, receptorY} = layout;
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0.0, '#05060c');
    bg.addColorStop(0.5, '#090c18');
    bg.addColorStop(1.0, '#05060c');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Ambient peripheral glow driven by aggregate lane activity
    let energy = 0;
    for (let i = 0; i < LANE_COUNT; i++) {
      const v = Math.max(this.laneGlow_[i], this.laneHeld_[i] ? 0.85 : 0);
      if (v > energy) {
        energy = v;
      }
    }
    const rail = palette.railRgb;
    const glowAlpha = 0.06 + energy * 0.10;
    const rad = ctx.createRadialGradient(
        w * 0.5, receptorY, 10,
        w * 0.5, receptorY, Math.max(w, h) * 0.62);
    rad.addColorStop(0.0, rgbaStr(rail, glowAlpha));
    rad.addColorStop(1.0, 'rgba(6, 7, 13, 0)');
    ctx.fillStyle = rad;
    ctx.fillRect(0, 0, w, h);
  }

  /**
   * Draws the translucent 4-lane highway, dividers, rails, and key glow beams.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @private
   */
  drawHighwayBase_(ctx, layout, palette) {
    const {h, highwayLeft, highwayRight, highwayWidth, laneWidth, receptorY} =
        layout;
    const downscroll = this.options_.direction === 'downscroll';

    // Highway fill
    ctx.fillStyle = 'rgba(6, 7, 13, 0.86)';
    ctx.fillRect(highwayLeft, 0, highwayWidth, h);

    // Subtle alternating lane tint for instant 4K visual grouping
    ctx.fillStyle = 'rgba(255, 255, 255, 0.018)';
    ctx.fillRect(highwayLeft + laneWidth, 0, laneWidth * 2, h);

    // Active lane key-press glow columns
    for (let lane = 0; lane < LANE_COUNT; lane++) {
      const intensity = Math.max(
          this.laneGlow_[lane],
          this.laneHeld_[lane] !== 0 ? 0.92 : 0);
      if (intensity <= 0.01) {
        continue;
      }
      const laneStyle = (lane === 0 || lane === 3) ?
          palette.outer : palette.inner;
      const rgb = laneStyle.rgb;
      const x = highwayLeft + lane * laneWidth;
      const beamLen = Math.min(layout.travelPx * 0.65, 220);
      const yEnd = downscroll ? Math.max(0, receptorY - beamLen) :
          Math.min(h, receptorY + beamLen);

      const grad = ctx.createLinearGradient(0, receptorY, 0, yEnd);
      const a0 = (0.30 * intensity).toFixed(3);
      const a1 = (0.08 * intensity).toFixed(3);
      grad.addColorStop(0.0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a0})`);
      grad.addColorStop(0.45, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${a1})`);
      grad.addColorStop(1.0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0)`);
      ctx.fillStyle = grad;
      ctx.fillRect(x + 1, Math.min(receptorY, yEnd), laneWidth - 2,
          Math.abs(receptorY - yEnd));
    }

    // Inner lane divider hairlines
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.075)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 1; i < LANE_COUNT; i++) {
      const x = Math.round(highwayLeft + i * laneWidth) + 0.5;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    ctx.stroke();

    // Outer neon-tinted metallic rails
    const rail = palette.railRgb;
    const railGrad = ctx.createLinearGradient(0, 0, 0, h);
    railGrad.addColorStop(0.0, rgbaStr(rail, 0.16));
    railGrad.addColorStop(0.5, rgbaStr(rail, 0.44));
    railGrad.addColorStop(1.0, rgbaStr(rail, 0.24));
    ctx.strokeStyle = railGrad;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(highwayLeft + 0.5, 0);
    ctx.lineTo(highwayLeft + 0.5, h);
    ctx.moveTo(highwayRight - 0.5, 0);
    ctx.lineTo(highwayRight - 0.5, h);
    ctx.stroke();
  }

  /**
   * Draws measure and quarter-beat lines from red_lines in O(log R + beats).
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {number} displayMs
   * @private
   */
  drawBeatlines_(ctx, layout, displayMs) {
    const redLines = this.redLines_;
    const numSegs = redLines.length;
    if (numSegs === 0) {
      return;
    }

    const downscroll = this.options_.direction === 'downscroll';
    const windowMinMs = displayMs - PAST_GRACE_MS;
    const windowMaxMs = displayMs + this.options_.approachMs + SPAWN_MARGIN_MS;

    // Find first timing segment overlapping windowMinMs
    let segStart = 0;
    for (let i = 1; i < numSegs; i++) {
      if (redLines[i].timeMs <= windowMinMs) {
        segStart = i;
      } else {
        break;
      }
    }

    const {highwayLeft, highwayRight, receptorY, pxPerMs} = layout;

    for (let s = segStart; s < numSegs; s++) {
      const seg = redLines[s];
      const segMinMs = s === 0 ? windowMinMs : Math.max(windowMinMs,
          seg.timeMs);
      const segMaxMs = s + 1 < numSegs ?
          Math.min(windowMaxMs, redLines[s + 1].timeMs - 0.01) :
          windowMaxMs;
      if (segMinMs > segMaxMs) {
        if (seg.timeMs > windowMaxMs) {
          break;
        }
        continue;
      }

      const beatLen = seg.beatLengthMs;
      const meter = seg.meter;
      const kMin = Math.ceil((segMinMs - seg.timeMs) / beatLen);
      const kMax = Math.floor((segMaxMs - seg.timeMs) / beatLen);

      for (let k = kMin; k <= kMax; k++) {
        const beatMs = seg.timeMs + k * beatLen;
        if (beatMs < 0 && s === 0 && beatMs < seg.timeMs - beatLen * 4) {
          continue;
        }
        const deltaMs = beatMs - displayMs;
        const y = downscroll ?
            receptorY - deltaMs * pxPerMs :
            receptorY + deltaMs * pxPerMs;
        const snappedY = Math.round(y) + 0.5;
        const isMeasure = ((k % meter) + meter) % meter === 0;

        ctx.beginPath();
        ctx.moveTo(highwayLeft + 1, snappedY);
        ctx.lineTo(highwayRight - 1, snappedY);
        if (isMeasure) {
          ctx.strokeStyle = 'rgba(226, 232, 240, 0.34)';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          // Crisp neon measure notches on outer highway rails
          ctx.fillStyle = 'rgba(226, 232, 240, 0.58)';
          ctx.fillRect(highwayLeft - 4, snappedY - 1, 4, 2);
          ctx.fillRect(highwayRight, snappedY - 1, 4, 2);
        } else {
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.13)';
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }
  }

  /**
   * Draws glowing judgement receptor laser, skin-matched lane targets, and
   * key-cap feedback deck.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @private
   */
  drawReceptors_(ctx, layout, palette) {
    const {
      h,
      highwayLeft,
      highwayRight,
      highwayWidth,
      laneWidth,
      receptorY,
      deckHeight,
    } = layout;
    const downscroll = this.options_.direction === 'downscroll';
    const recRgb = palette.receptorRgb;
    const skin = this.options_.skin;

    // Dark translucent key-cap deck behind receptor
    const deckY = downscroll ? receptorY : 0;
    ctx.fillStyle = 'rgba(8, 10, 20, 0.90)';
    ctx.fillRect(highwayLeft + 1, deckY, highwayWidth - 2, deckHeight);

    // Subtle vertical bloom around the judgement laser line
    const bloom = ctx.createLinearGradient(0, receptorY - 14, 0,
        receptorY + 14);
    bloom.addColorStop(0.0, rgbaStr(recRgb, 0));
    bloom.addColorStop(0.5, rgbaStr(recRgb, 0.36));
    bloom.addColorStop(1.0, rgbaStr(recRgb, 0));
    ctx.fillStyle = bloom;
    ctx.fillRect(highwayLeft, receptorY - 14, highwayWidth, 28);

    // Razor-crisp judgement laser hairline
    ctx.fillStyle = 'rgba(248, 250, 252, 0.88)';
    ctx.fillRect(highwayLeft, receptorY - 1, highwayWidth, 2);

    // Per-lane skin-matched receptor target + arcade key-cap indicator
    for (let lane = 0; lane < LANE_COUNT; lane++) {
      const cx = highwayLeft + (lane + 0.5) * laneWidth;
      const laneStyle = (lane === 0 || lane === 3) ?
          palette.outer : palette.inner;
      const rgb = laneStyle.rgb;
      const held = this.laneHeld_[lane] !== 0;
      const pulse = Math.max(this.receptorPulse_[lane], held ? 0.85 : 0);
      const idleBreath = (!this.hasChart_ && !this.reducedMotion_) ?
          (0.18 + 0.10 * Math.sin(this.idlePhaseSec_ * 2.4 + lane * 0.7)) :
          0.16;

      if (skin === 'bar') {
        const bw = laneWidth - 10;
        const bh = clamp(Math.round(laneWidth * 0.25), 11, 18);
        traceRoundedRect(ctx, cx - bw * 0.5, receptorY - bh * 0.5, bw, bh, 4);
        ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
            `${(idleBreath + pulse * 0.52).toFixed(3)})`;
        ctx.fill();
        ctx.strokeStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
            `${(0.45 + pulse * 0.55).toFixed(3)})`;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      } else if (skin === 'circle') {
        const r = clamp(laneWidth * 0.34, 13, 24) + pulse * 2.0;
        ctx.beginPath();
        ctx.arc(cx, receptorY, r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
            `${(idleBreath * 0.8 + pulse * 0.38).toFixed(3)})`;
        ctx.fill();
        ctx.strokeStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
            `${(0.48 + pulse * 0.52).toFixed(3)})`;
        ctx.lineWidth = 2.2;
        ctx.stroke();
      } else {
        const r = clamp(laneWidth * 0.33, 13, 23) + pulse * 1.8;
        ctx.save();
        ctx.translate(cx, receptorY);
        ctx.rotate(ARROW_ANGLES[lane]);
        traceArrowPath(ctx, r);
        ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
            `${(idleBreath * 0.85 + pulse * 0.45).toFixed(3)})`;
        ctx.fill();
        ctx.strokeStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
            `${(0.46 + pulse * 0.54).toFixed(3)})`;
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }

      // Key-cap badge beyond receptor (D F J K)
      const capW = Math.min(laneWidth - 14, 38);
      const capH = 22;
      const capY = downscroll ?
          Math.min(h - capH - 6, receptorY + Math.max(14,
              (deckHeight - capH) * 0.45)) :
          Math.max(6, receptorY - capH - Math.max(14,
              (deckHeight - capH) * 0.45));
      traceRoundedRect(ctx, cx - capW * 0.5, capY, capW, capH, 5);
      ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
          `${(0.08 + pulse * 0.36).toFixed(3)})`;
      ctx.fill();
      ctx.strokeStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
          `${(0.24 + pulse * 0.66).toFixed(3)})`;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = pulse > 0.25 ? '#ffffff' : 'rgba(203, 213, 225, 0.72)';
      ctx.font = '600 11px ui-monospace, Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(KEY_LABELS[lane], cx, capY + capH * 0.5 + 0.5);
    }

    // Receptor side anchors on rails
    ctx.fillStyle = palette.hudAccent;
    ctx.fillRect(highwayLeft - 3, receptorY - 4, 4, 8);
    ctx.fillRect(highwayRight - 1, receptorY - 4, 4, 8);
  }

  /**
   * Marks lanes with an actively held LN at displayMs in O(log N_ln).
   * @param {number} displayMs
   * @private
   */
  markActiveHolds_(displayMs) {
    const lnCount = this.lnNoteIdx_.length;
    if (lnCount === 0) {
      return;
    }
    const lo = lowerBound(this.lnMaxEndPrefix_, displayMs);
    const hi = upperBound(this.lnStarts_, displayMs);
    for (let i = lo; i < hi; i++) {
      if (this.lnEnds_[i] >= displayMs) {
        const noteIdx = this.lnNoteIdx_[i];
        const lane = this.noteLanes_[noteIdx];
        this.laneHeld_[lane] = 1;
      }
    }
  }

  /**
   * Renders all visible LN sustain bodies and note heads via O(log N + visible)
   * binary-search window culling.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @param {number} displayMs
   * @private
   */
  drawNotesAndLns_(ctx, layout, palette, displayMs) {
    const windowMinMs = displayMs - PAST_GRACE_MS;
    const windowMaxMs = displayMs + this.options_.approachMs + SPAWN_MARGIN_MS;

    // Binary search visible notes starting inside [windowMinMs, windowMaxMs]
    const visLo = lowerBound(this.noteStarts_, windowMinMs);
    const visHi = upperBound(this.noteStarts_, windowMaxMs);

    // Binary search LNs starting BEFORE windowMinMs whose tail is still visible
    const lnLo = lowerBound(this.lnMaxEndPrefix_, windowMinMs);
    const lnHi = lowerBound(this.lnStarts_, windowMinMs);

    // Pass 1: Draw all LN sustain bodies (underneath note heads)
    for (let i = lnLo; i < lnHi; i++) {
      if (this.lnEnds_[i] >= windowMinMs) {
        const noteIdx = this.lnNoteIdx_[i];
        this.drawLnBody_(ctx, layout, palette, noteIdx, displayMs);
      }
    }
    for (let i = visLo; i < visHi; i++) {
      if (this.noteEnds_[i] > this.noteStarts_[i]) {
        this.drawLnBody_(ctx, layout, palette, i, displayMs);
      }
    }

    // Pass 2: Draw note heads (and active LN receptor plasma flares)
    for (let i = lnLo; i < lnHi; i++) {
      if (this.lnEnds_[i] >= displayMs) {
        const noteIdx = this.lnNoteIdx_[i];
        this.drawHoldFlare_(ctx, layout, palette, this.noteLanes_[noteIdx]);
      }
    }
    for (let i = visLo; i < visHi; i++) {
      const startMs = this.noteStarts_[i];
      const endMs = this.noteEnds_[i];
      const lane = this.noteLanes_[i];
      const hs = this.noteHitsounds_[i];

      const isLn = endMs > startMs;
      if (isLn && startMs <= displayMs && endMs >= displayMs) {
        this.drawHoldFlare_(ctx, layout, palette, lane);
      }
      if (startMs >= windowMinMs && (!isLn || startMs >= displayMs)) {
        this.drawNoteHead_(ctx, layout, palette, startMs, lane, hs, displayMs);
      }
    }
  }

  /**
   * Draws a single luminous LN sustain ribbon with rounded tail cap.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @param {number} noteIdx
   * @param {number} displayMs
   * @private
   */
  drawLnBody_(ctx, layout, palette, noteIdx, displayMs) {
    const startMs = this.noteStarts_[noteIdx];
    const endMs = this.noteEnds_[noteIdx];
    if (endMs <= displayMs) {
      return;
    }

    const downscroll = this.options_.direction === 'downscroll';
    const lane = this.noteLanes_[noteIdx];
    const laneStyle = (lane === 0 || lane === 3) ?
        palette.outer : palette.inner;
    const rgb = laneStyle.rgb;
    const isActiveHold = startMs <= displayMs && endMs >= displayMs;

    const headMs = Math.max(startMs, displayMs);
    const yHead = downscroll ?
        layout.receptorY - (headMs - displayMs) * layout.pxPerMs :
        layout.receptorY + (headMs - displayMs) * layout.pxPerMs;
    const yTail = downscroll ?
        layout.receptorY - (endMs - displayMs) * layout.pxPerMs :
        layout.receptorY + (endMs - displayMs) * layout.pxPerMs;

    const topY = clamp(Math.min(yHead, yTail), -24, layout.h + 24);
    const botY = clamp(Math.max(yHead, yTail), -24, layout.h + 24);
    const bodyH = botY - topY;
    if (bodyH < 1) {
      return;
    }

    const cx = layout.highwayLeft + (lane + 0.5) * layout.laneWidth;
    const widthFactor = this.options_.skin === 'bar' ? 0.56 : 0.44;
    const bodyW = Math.max(12, layout.laneWidth * widthFactor);
    const x = cx - bodyW * 0.5;

    // Translucent neon ribbon body
    const bodyAlpha = isActiveHold ? 0.44 : 0.30;
    const grad = ctx.createLinearGradient(x, 0, x + bodyW, 0);
    grad.addColorStop(0.0, rgbaStr(rgb, bodyAlpha * 0.65));
    grad.addColorStop(0.5, rgbaStr(rgb, bodyAlpha * 1.15));
    grad.addColorStop(1.0, rgbaStr(rgb, bodyAlpha * 0.65));

    traceRoundedRect(ctx, x, topY, bodyW, bodyH, bodyW * 0.32);
    ctx.fillStyle = grad;
    ctx.fill();

    // Glowing side rails + inner core spine
    ctx.strokeStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ` +
        `${isActiveHold ? '0.92' : '0.68'})`;
    ctx.lineWidth = isActiveHold ? 1.8 : 1.3;
    ctx.stroke();

    ctx.fillStyle = isActiveHold ?
        'rgba(255, 255, 255, 0.55)' : 'rgba(255, 255, 255, 0.24)';
    ctx.fillRect(cx - 1.5, topY + 4, 3, Math.max(0, bodyH - 8));

    // Rounded luminous tail cap when end_ms is inside viewport
    if (yTail >= -16 && yTail <= layout.h + 16) {
      const capH = 7;
      traceRoundedRect(
          ctx, x - 1, yTail - capH * 0.5, bodyW + 2, capH, capH * 0.5);
      ctx.fillStyle = laneStyle.bright;
      ctx.fill();
    }
  }

  /**
   * Draws an active hold-beam plasma flare at the receptor while an LN is held.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @param {number} lane
   * @private
   */
  drawHoldFlare_(ctx, layout, palette, lane) {
    const laneStyle = (lane === 0 || lane === 3) ?
        palette.outer : palette.inner;
    const rgb = laneStyle.rgb;
    const cx = layout.highwayLeft + (lane + 0.5) * layout.laneWidth;
    const cy = layout.receptorY;
    const pulse = this.reducedMotion_ ?
        1.0 : (0.90 + 0.14 * Math.sin(this.idlePhaseSec_ * 26 + lane));
    const r = layout.laneWidth * 0.44 * pulse;

    const grad = ctx.createRadialGradient(cx, cy, 2, cx, cy, r);
    grad.addColorStop(0.0, 'rgba(255, 255, 255, 0.92)');
    grad.addColorStop(0.38, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.72)`);
    grad.addColorStop(1.0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0)`);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  /**
   * Draws a single 4K note head in the selected skin ('bar'|'circle'|'arrow')
   * with hitsound-accented golden/white halo when hitsound !== 0.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @param {number} startMs
   * @param {number} lane
   * @param {number} hitsound
   * @param {number} displayMs
   * @private
   */
  drawNoteHead_(ctx, layout, palette, startMs, lane, hitsound, displayMs) {
    const downscroll = this.options_.direction === 'downscroll';
    const deltaMs = startMs - displayMs;
    const y = downscroll ?
        layout.receptorY - deltaMs * layout.pxPerMs :
        layout.receptorY + deltaMs * layout.pxPerMs;

    if (y < -40 || y > layout.h + 40) {
      return;
    }

    // Smooth fade-out after crossing receptor
    let alpha = 1.0;
    if (deltaMs < 0) {
      alpha = clamp(1.0 + deltaMs / PAST_GRACE_MS, 0.0, 1.0);
      if (alpha <= 0.02) {
        return;
      }
    }

    const laneStyle = (lane === 0 || lane === 3) ?
        palette.outer : palette.inner;
    const rgb = laneStyle.rgb;
    const cx = layout.highwayLeft + (lane + 0.5) * layout.laneWidth;
    const skin = this.options_.skin;
    const hasAccent = hitsound !== 0;
    const strongAccent = (hitsound & 12) !== 0; // Finish (4) or Clap (8)

    ctx.save();
    ctx.globalAlpha = alpha;

    // Hitsound-accented luminous golden/white shimmer halo
    if (hasAccent) {
      const haloR = layout.laneWidth * (strongAccent ? 0.54 : 0.44);
      const halo = ctx.createRadialGradient(cx, y, 2, cx, y, haloR);
      halo.addColorStop(
          0.0, strongAccent ? 'rgba(255, 251, 214, 0.85)' :
              'rgba(255, 255, 255, 0.65)');
      halo.addColorStop(
          0.45, strongAccent ? 'rgba(253, 224, 71, 0.46)' :
              'rgba(253, 224, 71, 0.28)');
      halo.addColorStop(1.0, 'rgba(253, 224, 71, 0)');
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(cx, y, haloR, 0, Math.PI * 2);
      ctx.fill();
    }

    if (skin === 'bar') {
      const nw = layout.laneWidth - 8;
      const nh = clamp(Math.round(layout.laneWidth * 0.26), 12, 19);
      const x = cx - nw * 0.5;
      const top = y - nh * 0.5;

      // Subtle colored ambient aura
      ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.22)`;
      traceRoundedRect(ctx, x - 2, top - 2, nw + 4, nh + 4, 6);
      ctx.fill();

      // Main luminous bar gradient
      const barGrad = ctx.createLinearGradient(0, top, 0, top + nh);
      barGrad.addColorStop(0.0, laneStyle.bright);
      barGrad.addColorStop(0.28, laneStyle.hex);
      barGrad.addColorStop(1.0, laneStyle.rim);
      traceRoundedRect(ctx, x, top, nw, nh, 4.5);
      ctx.fillStyle = barGrad;
      ctx.fill();

      // Crisp specular top highlight edge
      ctx.fillStyle = 'rgba(255, 255, 255, 0.78)';
      ctx.fillRect(x + 4, top + 1.5, nw - 8, 2);

      // Hitsound golden-white rim accent
      if (hasAccent) {
        ctx.strokeStyle = strongAccent ? '#fef08a' : 'rgba(255, 255, 255, 0.9)';
        ctx.lineWidth = strongAccent ? 2.0 : 1.3;
        traceRoundedRect(ctx, x, top, nw, nh, 4.5);
        ctx.stroke();
      }
    } else if (skin === 'circle') {
      const r = clamp(layout.laneWidth * 0.35, 13, 24);

      // Outer glow
      ctx.beginPath();
      ctx.arc(cx, y, r + 3, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.22)`;
      ctx.fill();

      // Translucent tinted glass body
      const orbGrad = ctx.createRadialGradient(
          cx - r * 0.22, y - r * 0.24, r * 0.1,
          cx, y, r);
      orbGrad.addColorStop(0.0, '#ffffff');
      orbGrad.addColorStop(0.35, laneStyle.bright);
      orbGrad.addColorStop(0.72, laneStyle.hex);
      orbGrad.addColorStop(1.0, laneStyle.rim);
      ctx.beginPath();
      ctx.arc(cx, y, r, 0, Math.PI * 2);
      ctx.fillStyle = orbGrad;
      ctx.fill();

      // Luminous ring outline
      ctx.strokeStyle = hasAccent ? '#fef08a' : '#ffffff';
      ctx.lineWidth = hasAccent ? 2.6 : 1.8;
      ctx.stroke();

      // Inner white-hot core
      ctx.beginPath();
      ctx.arc(cx, y, r * 0.36, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.fill();
    } else {
      const r = clamp(layout.laneWidth * 0.35, 13, 24);
      ctx.translate(cx, y);
      ctx.rotate(ARROW_ANGLES[lane]);

      // Outer neon glow silhouette
      traceArrowPath(ctx, r + 2.5);
      ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.28)`;
      ctx.fill();

      // Directional gradient fill
      const arrGrad = ctx.createLinearGradient(-r, 0, r, 0);
      arrGrad.addColorStop(0.0, laneStyle.rim);
      arrGrad.addColorStop(0.55, laneStyle.hex);
      arrGrad.addColorStop(1.0, laneStyle.bright);
      traceArrowPath(ctx, r);
      ctx.fillStyle = arrGrad;
      ctx.fill();

      // Neon rim glow stroke
      ctx.strokeStyle = hasAccent ? '#fef08a' : '#ffffff';
      ctx.lineWidth = hasAccent ? 2.3 : 1.6;
      ctx.stroke();

      // Inner white directional spine highlight
      traceArrowPath(ctx, r * 0.45);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.82)';
      ctx.fill();
    }

    ctx.restore();
  }

  /**
   * Draws all active burst particles using additive blending.
   * @param {!CanvasRenderingContext2D} ctx
   * @private
   */
  drawParticles_(ctx) {
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let i = 0; i < MAX_PARTICLES; i++) {
      if (this.pActive_[i] === 0) {
        continue;
      }
      const ratio = clamp(this.pLife_[i] / this.pMaxLife_[i], 0, 1);
      const r = this.pSize_[i] * (0.45 + 0.55 * ratio);
      ctx.fillStyle = `rgba(${this.pR_[i]}, ${this.pG_[i]}, ${this.pB_[i]}, ` +
          `${(ratio * 0.92).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(this.pX_[i], this.pY_[i], r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  /**
   * Draws a clean standby prompt inside the empty 4K highway.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @private
   */
  drawStandbyPrompt_(ctx, layout, palette) {
    const cx = layout.w * 0.5;
    const cy = layout.h * 0.48;
    const boxW = Math.min(layout.highwayWidth - 16, 232);
    const boxH = 54;

    traceRoundedRect(ctx, cx - boxW * 0.5, cy - boxH * 0.5, boxW, boxH, 10);
    ctx.fillStyle = 'rgba(14, 17, 32, 0.84)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = palette.hudAccent;
    ctx.font = '700 11px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('4K STAGE STANDBY', cx, cy - 9);

    ctx.fillStyle = 'rgba(203, 213, 225, 0.78)';
    ctx.font = '500 11px system-ui, sans-serif';
    ctx.fillText('Synthesize a chart to audition live', cx, cy + 10);
  }

  /**
   * Draws the translucent Studio mini HUD bar away from the judgement receptor.
   * @param {!CanvasRenderingContext2D} ctx
   * @param {!Object<string, number>} layout
   * @param {!Object} palette
   * @param {number} songTimeMs
   * @param {number} displayMs
   * @private
   */
  drawHud_(ctx, layout, palette, songTimeMs, displayMs) {
    const downscroll = this.options_.direction === 'downscroll';
    const hudH = 28;
    const padX = 10;
    const hudY = downscroll ? 8 : (layout.h - hudH - 8);
    const hudW = Math.max(160, layout.w - padX * 2);

    traceRoundedRect(ctx, padX, hudY, hudW, hudH, 8);
    ctx.fillStyle = 'rgba(10, 13, 26, 0.82)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.lineWidth = 1;
    ctx.stroke();

    const midY = hudY + hudH * 0.5 + 0.5;
    const bpm = this.getActiveBpm_(displayMs);
    const totalNotes = this.noteStarts_.length;
    const hitNotes = this.hasChart_ ?
        upperBound(this.noteStarts_, displayMs) : 0;

    const timeText = this.hasChart_ && this.durationMs_ > 0 ?
        `${formatTimeMs(songTimeMs, true)} / ` +
            `${formatTimeMs(this.durationMs_, false)}` :
        formatTimeMs(songTimeMs, true);
    const bpmText = bpm > 0 ? `${bpm.toFixed(1)} BPM` : '-- BPM';
    const leftText = `${timeText}  |  ${bpmText}`;

    const speedTag = `${Math.round(this.options_.approachMs)}ms ` +
        this.options_.slotAccent;
    const rightText = this.hasChart_ ?
        `${hitNotes}/${totalNotes}  |  ${speedTag}` :
        speedTag;

    ctx.font = '600 11px ui-monospace, Consolas, monospace';
    ctx.textBaseline = 'middle';

    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(241, 245, 249, 0.92)';
    ctx.fillText(leftText, padX + 10, midY);

    ctx.textAlign = 'right';
    ctx.fillStyle = palette.hudAccent;
    ctx.fillText(rightText, padX + hudW - 10, midY);
  }

  /**
   * Resolves the active BPM at a given chart timestamp from red_lines.
   * @param {number} timeMs
   * @return {number}
   * @private
   */
  getActiveBpm_(timeMs) {
    const redLines = this.redLines_;
    if (redLines.length === 0) {
      return this.primaryBpm_;
    }
    let active = redLines[0];
    for (let i = 1; i < redLines.length; i++) {
      if (redLines[i].timeMs <= timeMs) {
        active = redLines[i];
      } else {
        break;
      }
    }
    return 60000 / active.beatLengthMs;
  }

  /**
   * Ensures an AudioContext is available and resumed for metronome synthesis.
   * @return {?AudioContext}
   * @private
   */
  ensureAudioContext_() {
    if (!this.audioCtx_ && typeof window !== 'undefined') {
      const Ctor = window.AudioContext || window['webkitAudioContext'];
      if (typeof Ctor === 'function') {
        try {
          this.audioCtx_ = new Ctor();
          this.ownsAudioCtx_ = true;
        } catch (err) {
          return null;
        }
      }
    }
    if (this.audioCtx_ && this.audioCtx_.state === 'suspended') {
      this.audioCtx_.resume().catch(() => {});
    }
    return this.audioCtx_;
  }

  /**
   * Schedules crisp Web Audio metronome clicks within a short lookahead window
   * synced to red_lines and audioEl.currentTime without double-firing on seek.
   * @private
   */
  scheduleMetronomeTicks_() {
    const el = this.audioEl_;
    if (!el || el.paused || el.ended) {
      return;
    }
    const ctx = this.ensureAudioContext_();
    if (!ctx || ctx.state !== 'running') {
      return;
    }

    const audioMs = (Number.isFinite(el.currentTime) ? el.currentTime : 0) *
        1000;
    const rate = Number.isFinite(el.playbackRate) && el.playbackRate > 0 ?
        el.playbackRate : 1.0;

    // Detect seeks or discontinuities and reset scheduling horizon cleanly
    if (this.lastMetronomeAudioMs_ < 0 ||
        audioMs < this.lastMetronomeAudioMs_ - 10 ||
        audioMs - this.lastMetronomeAudioMs_ > 140) {
      this.scheduledMetronomeMs_ = audioMs;
    }
    this.lastMetronomeAudioMs_ = audioMs;

    const fromMs = Math.max(audioMs, this.scheduledMetronomeMs_);
    const horizonMs = audioMs + METRONOME_LOOKAHEAD_MS * rate;
    if (horizonMs <= fromMs) {
      return;
    }

    const redLines = this.redLines_;
    const numSegs = redLines.length;
    const ctxNow = ctx.currentTime;

    for (let s = 0; s < numSegs; s++) {
      const seg = redLines[s];
      const segMinMs = s === 0 ? fromMs : Math.max(fromMs, seg.timeMs);
      const segMaxMs = s + 1 < numSegs ?
          Math.min(horizonMs, redLines[s + 1].timeMs - 0.01) :
          horizonMs;
      if (segMinMs > segMaxMs) {
        continue;
      }

      const beatLen = seg.beatLengthMs;
      const meter = seg.meter;
      const kMin = Math.ceil((segMinMs - seg.timeMs) / beatLen);
      const kMax = Math.floor((segMaxMs - seg.timeMs) / beatLen);

      for (let k = kMin; k <= kMax; k++) {
        const beatMs = seg.timeMs + k * beatLen;
        if (beatMs <= fromMs || beatMs > segMaxMs) {
          continue;
        }
        const deltaSec = (beatMs - audioMs) / (1000 * rate);
        if (deltaSec < 0 || deltaSec > 0.25) {
          continue;
        }
        const isDownbeat = ((k % meter) + meter) % meter === 0;
        this.playMetronomeClick_(ctx, ctxNow + deltaSec, isDownbeat);
      }
    }

    this.scheduledMetronomeMs_ = horizonMs;
  }

  /**
   * Synthesizes a single short percussive Web Audio metronome click.
   * @param {!AudioContext} ctx
   * @param {number} startTimeSec
   * @param {boolean} isDownbeat
   * @private
   */
  playMetronomeClick_(ctx, startTimeSec, isDownbeat) {
    try {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const freq = isDownbeat ? 1200 : 800;
      const peakGain = isDownbeat ? 0.14 : 0.10;

      osc.type = isDownbeat ? 'triangle' : 'sine';
      osc.frequency.setValueAtTime(freq, startTimeSec);

      gain.gain.setValueAtTime(0.0001, startTimeSec);
      gain.gain.linearRampToValueAtTime(peakGain, startTimeSec + 0.0015);
      gain.gain.exponentialRampToValueAtTime(0.0001, startTimeSec + 0.0195);

      osc.connect(gain);
      gain.connect(ctx.destination);

      osc.start(startTimeSec);
      osc.stop(startTimeSec + 0.022);
      osc.onended = () => {
        osc.disconnect();
        gain.disconnect();
      };
    } catch (err) {
      // Ignore Web Audio scheduling errors when audio graph is closed.
    }
  }
}

export {ManiaPlayfieldEngine};
