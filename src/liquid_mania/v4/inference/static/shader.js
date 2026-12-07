/**
 * @fileoverview Audio-reactive WebGL2 liquid-neural plasma backdrop engine
 * with automatic Canvas2D fallback, reduced-motion static obsidian rendering,
 * and automatic pause on document visibility loss.
 */

/** @const {number} */
const MAX_DPR = 2.0;

/** @const {number} */
const MAX_FRAME_DT_SEC = 0.05;

/**
 * Per-stage visual parameter presets preserving high OLED legibility.
 * @const {!Object<string, !Object<string, number>>}
 */
const STAGE_PRESETS = {
  'idle': {
    speed: 0.24,
    warp: 0.72,
    aurora: 0.52,
    pulse: 0.15,
    ripple: 0.0,
    tintMix: 0.0,
  },
  'analyzing': {
    speed: 0.42,
    warp: 0.88,
    aurora: 0.68,
    pulse: 0.48,
    ripple: 0.55,
    tintMix: 0.12,
  },
  'queued': {
    speed: 0.34,
    warp: 0.78,
    aurora: 0.60,
    pulse: 0.35,
    ripple: 0.22,
    tintMix: 0.08,
  },
  'timing': {
    speed: 0.46,
    warp: 0.90,
    aurora: 0.70,
    pulse: 0.54,
    ripple: 0.68,
    tintMix: 0.15,
  },
  'demucs': {
    speed: 0.62,
    warp: 1.15,
    aurora: 0.82,
    pulse: 0.62,
    ripple: 0.42,
    tintMix: 0.28,
  },
  'generating': {
    speed: 0.96,
    warp: 1.48,
    aurora: 1.00,
    pulse: 0.86,
    ripple: 0.52,
    tintMix: 0.35,
  },
  'evaluating': {
    speed: 0.54,
    warp: 0.96,
    aurora: 0.74,
    pulse: 0.44,
    ripple: 0.30,
    tintMix: 0.20,
  },
  'packaging': {
    speed: 0.44,
    warp: 0.84,
    aurora: 0.72,
    pulse: 0.36,
    ripple: 0.18,
    tintMix: 0.16,
  },
  'done': {
    speed: 0.26,
    warp: 0.70,
    aurora: 0.62,
    pulse: 0.18,
    ripple: 0.04,
    tintMix: 0.05,
  },
  'failed': {
    speed: 0.20,
    warp: 0.64,
    aurora: 0.48,
    pulse: 0.24,
    ripple: 0.12,
    tintMix: 0.0,
  },
};

/** @const {!Object<string, string>} */
const STAGE_ALIASES = {
  'completed': 'done',
  'running': 'generating',
  'error': 'failed',
};

/**
 * Vertex shader for a single full-viewport clipped triangle (WebGL2).
 * @const {string}
 */
const VERTEX_SHADER_SRC = `#version 300 es
precision highp float;

out vec2 vUv;

void main() {
  vec2 pos = vec2(
    float((gl_VertexID & 1) << 2) - 1.0,
    float((gl_VertexID & 2) << 1) - 1.0
  );
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

/**
 * Fragment shader implementing domain-warped FBM liquid-neural plasma
 * interference waves over deep OLED obsidian with smooth audio reactivity.
 * @const {string}
 */
const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform vec2 uResolution;
uniform float uTime;
uniform float uBass;
uniform float uMid;
uniform float uHigh;
uniform float uSlotBlend;
uniform float uWarp;
uniform float uAurora;
uniform float uPulse;
uniform float uRipple;
uniform float uDoneBloom;
uniform float uErrorPulse;
uniform float uStaticMode;

const mat2 FBM_ROT = mat2(0.80, 0.60, -0.60, 0.80);

float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float noise2d(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
  float value = 0.0;
  float amp = 0.52;
  for (int i = 0; i < 4; i++) {
    value += amp * noise2d(p);
    p = FBM_ROT * p * 2.04 + vec2(11.3, 7.1);
    amp *= 0.50;
  }
  return value;
}

vec3 renderStaticGradient(vec2 uv) {
  vec3 obsidian = vec3(0.024, 0.027, 0.051);
  vec3 panel = vec3(0.055, 0.067, 0.125);
  vec3 cyanA = vec3(0.133, 0.827, 0.933);
  vec3 violetA = vec3(0.545, 0.361, 0.965);
  vec3 magentaB = vec3(0.957, 0.247, 0.369);
  vec3 orchidB = vec3(0.659, 0.333, 0.969);

  vec3 primary = mix(cyanA, magentaB, uSlotBlend);
  vec3 secondary = mix(violetA, orchidB, uSlotBlend);

  float d1 = length((uv - vec2(0.18, 0.82)) * vec2(1.15, 0.85));
  float d2 = length((uv - vec2(0.84, 0.22)) * vec2(1.10, 0.90));
  float g1 = exp(-d1 * d1 * 2.8);
  float g2 = exp(-d2 * d2 * 2.4);

  vec3 col = mix(obsidian, panel, uv.y * 0.45);
  col += primary * g1 * 0.14;
  col += secondary * g2 * 0.13;
  col += vec3(0.90, 0.30, 0.24) * uErrorPulse * 0.10 * g1;
  return col;
}

void main() {
  vec2 uv = vUv;
  if (uStaticMode > 0.5) {
    vec3 col = renderStaticGradient(uv);
    float dither = (hash21(gl_FragCoord.xy) - 0.5) / 255.0;
    fragColor = vec4(clamp(col + dither, 0.0, 1.0), 1.0);
    return;
  }

  float aspect = uResolution.x / max(uResolution.y, 1.0);
  vec2 p = (uv - 0.5) * vec2(aspect, 1.0);

  float t = uTime;
  float bassBoost = uBass * 0.34;
  float midBoost = uMid * 0.42;
  float highBoost = uHigh * 0.48;

  // First-stage curl-like domain warp
  vec2 flowA = vec2(t * 0.16, -t * 0.11);
  vec2 flowB = vec2(-t * 0.13, t * 0.15);
  vec2 q = vec2(
    fbm(p * 1.45 + flowA),
    fbm(p * 1.45 + vec2(4.2, -2.7) + flowB)
  );

  // Second-stage liquid silk interference warp
  float warpAmp = (0.72 + 0.34 * uWarp + bassBoost);
  vec2 r = vec2(
    fbm(p * 1.85 + warpAmp * q + vec2(1.7, 9.2) + t * 0.14),
    fbm(p * 1.85 + warpAmp * q + vec2(8.3, 2.8) - t * 0.12)
  );

  float field = fbm(p * 1.65 + (0.85 + 0.32 * uWarp) * r);

  // Liquid silk interference caustics
  float waveA = sin((p.x * 3.1 + r.x * 5.2 - r.y * 2.4) + t * 0.85);
  float waveB = cos((p.y * 2.8 - r.y * 4.8 + q.x * 3.1) - t * 0.68);
  float interference = abs(waveA * waveB);
  float silk = pow(1.0 - clamp(interference, 0.0, 1.0), 3.2);
  float fineFilament = pow(
    1.0 - abs(sin((field * 7.5 + r.x * 3.0) - t * 0.55)),
    6.0
  );

  // Harmonic sonar ripple during timing/analyzing/generating
  vec2 centerOff = p - vec2(-0.18 * aspect, 0.06);
  float dist = length(centerOff);
  float sonar = sin(dist * 14.0 - t * 2.8 + field * 2.4) * 0.5 + 0.5;
  sonar = pow(sonar, 4.0) * exp(-dist * 1.35) * (uRipple + bassBoost * 0.45);

  // OLED Liquid Synthesizer color tokens
  vec3 obsidian = vec3(0.024, 0.027, 0.051);
  vec3 deepIndigo = vec3(0.052, 0.064, 0.125);

  vec3 cyanA = vec3(0.133, 0.827, 0.933);
  vec3 violetA = vec3(0.545, 0.361, 0.965);
  vec3 specA = vec3(0.640, 0.950, 1.000);

  vec3 magentaB = vec3(0.957, 0.247, 0.369);
  vec3 orchidB = vec3(0.659, 0.333, 0.969);
  vec3 specB = vec3(0.990, 0.720, 0.360);

  vec3 primary = mix(cyanA, magentaB, uSlotBlend);
  vec3 secondary = mix(violetA, orchidB, uSlotBlend);
  vec3 specular = mix(specA, specB, uSlotBlend);

  // Compose base dark liquid field
  vec3 col = mix(obsidian, deepIndigo, smoothstep(0.18, 0.85, field));

  // Luminous aurora silk bands
  float auroraBand = smoothstep(0.28, 0.86, q.x * 0.65 + r.y * 0.55);
  float pulseMod = 1.0 + sin(t * 1.8) * 0.08 * uPulse;
  float energyLift = (0.17 + 0.14 * uAurora + midBoost * 0.16) * pulseMod;
  col += mix(secondary, primary, auroraBand) * silk * energyLift;

  // Fine high-frequency silk caustic filaments
  float causticStrength = 0.08 + 0.09 * uAurora + highBoost * 0.18;
  col += specular * fineFilament * causticStrength;

  // Bass-reactive sub-glow and sonar ripple
  float subGlow = exp(-dot(p * vec2(0.85, 1.05), p) * 1.25);
  col += secondary * subGlow * (0.06 + bassBoost * 0.16);
  col += primary * sonar * 0.18;

  // Completion sheen bloom and muted failed amber/crimson pulse
  vec3 doneTint = mix(vec3(0.133, 0.773, 0.369), primary, 0.55);
  col += doneTint * uDoneBloom * (0.10 + 0.12 * silk);

  vec3 failTint = vec3(0.92, 0.34, 0.20);
  col = mix(
    col,
    col * 0.65 + failTint * (0.14 + 0.18 * silk),
    clamp(uErrorPulse, 0.0, 0.85)
  );

  // Gentle reading-zone OLED vignette to protect >=4.5:1 card legibility
  float edgeDist = length((uv - 0.5) * vec2(1.18, 1.12));
  float vignette = smoothstep(1.12, 0.18, edgeDist);
  col = mix(obsidian * 0.88, col, 0.42 + 0.58 * vignette);

  // Soft ceiling compression so bright filaments stay classy OLED silk
  col = col / (1.0 + col * 0.55);
  col = max(col, obsidian * 0.92);

  // Subtle 8-bit OLED dithering to eliminate dark-gradient banding
  float dither = (hash21(gl_FragCoord.xy + fract(t) * 17.0) - 0.5) / 255.0;
  fragColor = vec4(clamp(col + dither, 0.0, 1.0), 1.0);
}
`;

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
 * Smooth exponential damping toward a target value.
 * @param {number} current
 * @param {number} target
 * @param {number} rate
 * @param {number} dt
 * @return {number}
 */
function damp(current, target, rate, dt) {
  const alpha = 1.0 - Math.exp(-rate * dt);
  return current + (target - current) * alpha;
}

/**
 * Audio-reactive WebGL2 liquid-neural plasma backdrop engine with automatic
 * Canvas2D fallback and reduced-motion static rendering.
 */
class LiquidBackdropEngine {
  /**
   * @param {?HTMLCanvasElement} canvasEl Target full-bleed backdrop canvas.
   */
  constructor(canvasEl) {
    /** @private {?HTMLCanvasElement} */
    this.canvas_ = canvasEl || null;

    /** @private {?WebGL2RenderingContext} */
    this.gl_ = null;

    /** @private {?CanvasRenderingContext2D} */
    this.ctx2d_ = null;

    /** @private {?WebGLProgram} */
    this.program_ = null;

    /** @private {?WebGLVertexArrayObject} */
    this.vao_ = null;

    /** @private {!Object<string, ?WebGLUniformLocation>} */
    this.uniforms_ = {};

    /** @private {string} */
    this.mode_ = 'none';

    /** @private {boolean} */
    this.running_ = false;

    /** @private {boolean} */
    this.destroyed_ = false;

    /** @private {number} */
    this.rafId_ = 0;

    /** @private {number} */
    this.lastFrameMs_ = 0;

    /** @private {number} */
    this.phaseTime_ = 0;

    /** @private {number} */
    this.width_ = 0;

    /** @private {number} */
    this.height_ = 0;

    /** @private {number} */
    this.dpr_ = 1;

    /** @private {string} */
    this.stage_ = 'idle';

    /** @private {number} */
    this.targetBass_ = 0;
    /** @private {number} */
    this.targetMid_ = 0;
    /** @private {number} */
    this.targetHigh_ = 0;

    /** @private {number} */
    this.smoothBass_ = 0;
    /** @private {number} */
    this.smoothMid_ = 0;
    /** @private {number} */
    this.smoothHigh_ = 0;

    /** @private {number} */
    this.targetSlotBlend_ = 0;
    /** @private {number} */
    this.slotBlend_ = 0;

    /** @private {number} */
    this.speed_ = STAGE_PRESETS['idle'].speed;
    /** @private {number} */
    this.warp_ = STAGE_PRESETS['idle'].warp;
    /** @private {number} */
    this.aurora_ = STAGE_PRESETS['idle'].aurora;
    /** @private {number} */
    this.pulse_ = STAGE_PRESETS['idle'].pulse;
    /** @private {number} */
    this.ripple_ = STAGE_PRESETS['idle'].ripple;

    /** @private {number} */
    this.doneBloom_ = 0;
    /** @private {number} */
    this.errorPulse_ = 0;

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

    /** @private {function(!Event): void} */
    this.boundContextLost_ = (event) => {
      event.preventDefault();
      this.cancelRaf_();
    };

    /** @private {function(): void} */
    this.boundContextRestored_ = () => {
      if (this.destroyed_) {
        return;
      }
      if (!this.initWebGL_()) {
        this.initCanvas2D_();
      }
      this.resize_();
      if (this.running_) {
        this.scheduleOrDrawStatic_();
      }
    };

    this.initEnvironment_();
    this.initRenderer_();
    this.bindObservers_();
    this.resize_();
  }

  /**
   * Starts the backdrop animation loop (or draws a static frame under
   * prefers-reduced-motion).
   */
  start() {
    if (this.destroyed_ || this.mode_ === 'none') {
      return;
    }
    this.running_ = true;
    this.scheduleOrDrawStatic_();
  }

  /**
   * Stops the animation loop cleanly without releasing GPU resources.
   */
  stop() {
    this.running_ = false;
    this.cancelRaf_();
  }

  /**
   * Releases all event listeners, observers, and WebGL2 resources.
   */
  destroy() {
    if (this.destroyed_) {
      return;
    }
    this.destroyed_ = true;
    this.running_ = false;
    this.cancelRaf_();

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
    if (this.canvas_) {
      this.canvas_.removeEventListener(
          'webglcontextlost', this.boundContextLost_);
      this.canvas_.removeEventListener(
          'webglcontextrestored', this.boundContextRestored_);
    }
    if (this.gl_) {
      if (this.vao_) {
        this.gl_.deleteVertexArray(this.vao_);
        this.vao_ = null;
      }
      if (this.program_) {
        this.gl_.deleteProgram(this.program_);
        this.program_ = null;
      }
      this.gl_ = null;
    }
    this.ctx2d_ = null;
    this.canvas_ = null;
    this.mode_ = 'none';
  }

  /**
   * Updates the active Studio pipeline stage driving shader dynamics.
   * @param {string} stageName Pipeline stage identifier.
   */
  setStage(stageName) {
    const raw = String(stageName || 'idle').toLowerCase();
    const mapped = STAGE_ALIASES[raw] || raw;
    const nextStage = STAGE_PRESETS[mapped] ? mapped : 'idle';
    const prevStage = this.stage_;
    this.stage_ = nextStage;

    if (nextStage === 'done' && prevStage !== 'done') {
      this.doneBloom_ = 1.0;
      this.errorPulse_ = 0.0;
    } else if (nextStage === 'failed' && prevStage !== 'failed') {
      this.errorPulse_ = 1.0;
      this.doneBloom_ = 0.0;
    } else if (nextStage !== 'failed') {
      this.errorPulse_ = Math.min(this.errorPulse_, 0.15);
    }

    if (this.reducedMotion_ && this.running_) {
      this.renderFrame_();
    }
  }

  /**
   * Feeds real-time audio energy bands in [0, 1], smoothly damped internally.
   * @param {number} bass Low-frequency band energy [0, 1].
   * @param {number} mid Mid-frequency band energy [0, 1].
   * @param {number} high High-frequency band energy [0, 1].
   */
  setAudioEnergy(bass, mid, high) {
    this.targetBass_ = clamp(Number(bass), 0.0, 1.0);
    this.targetMid_ = clamp(Number(mid), 0.0, 1.0);
    this.targetHigh_ = clamp(Number(high), 0.0, 1.0);
  }

  /**
   * Switches backdrop color accents between Slot A (cyan/violet) and
   * Slot B (magenta/orchid).
   * @param {string} slot Slot identifier ('A' or 'B').
   */
  setSlotAccent(slot) {
    const isSlotB = String(slot || 'A').toUpperCase() === 'B';
    this.targetSlotBlend_ = isSlotB ? 1.0 : 0.0;
    if (this.reducedMotion_) {
      this.slotBlend_ = this.targetSlotBlend_;
      if (this.running_) {
        this.renderFrame_();
      }
    }
  }

  /**
   * Detects reduced-motion media query preference.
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
   * Initializes WebGL2 renderer with automatic Canvas2D fallback.
   * @private
   */
  initRenderer_() {
    if (!this.canvas_) {
      return;
    }
    this.canvas_.addEventListener('webglcontextlost', this.boundContextLost_);
    this.canvas_.addEventListener(
        'webglcontextrestored', this.boundContextRestored_);

    if (this.initWebGL_()) {
      return;
    }
    this.initCanvas2D_();
  }

  /**
   * Attempts WebGL2 context and shader program initialization.
   * @return {boolean} True if WebGL2 initialized cleanly.
   * @private
   */
  initWebGL_() {
    if (!this.canvas_) {
      return false;
    }
    let gl = null;
    try {
      gl = /** @type {?WebGL2RenderingContext} */ (
          this.canvas_.getContext('webgl2', {
            alpha: false,
            antialias: false,
            depth: false,
            stencil: false,
            powerPreference: 'high-performance',
            preserveDrawingBuffer: false,
          }));
    } catch (err) {
      return false;
    }
    if (!gl) {
      return false;
    }

    const vs = this.compileShader_(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
    const fs = this.compileShader_(
        gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
    if (!vs || !fs) {
      if (vs) {
        gl.deleteShader(vs);
      }
      if (fs) {
        gl.deleteShader(fs);
      }
      return false;
    }

    const program = gl.createProgram();
    if (!program) {
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      return false;
    }
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      return false;
    }

    const vao = gl.createVertexArray();
    if (!vao) {
      gl.deleteProgram(program);
      return false;
    }

    this.gl_ = gl;
    this.ctx2d_ = null;
    this.program_ = program;
    this.vao_ = vao;
    this.uniforms_ = {
      uResolution: gl.getUniformLocation(program, 'uResolution'),
      uTime: gl.getUniformLocation(program, 'uTime'),
      uBass: gl.getUniformLocation(program, 'uBass'),
      uMid: gl.getUniformLocation(program, 'uMid'),
      uHigh: gl.getUniformLocation(program, 'uHigh'),
      uSlotBlend: gl.getUniformLocation(program, 'uSlotBlend'),
      uWarp: gl.getUniformLocation(program, 'uWarp'),
      uAurora: gl.getUniformLocation(program, 'uAurora'),
      uPulse: gl.getUniformLocation(program, 'uPulse'),
      uRipple: gl.getUniformLocation(program, 'uRipple'),
      uDoneBloom: gl.getUniformLocation(program, 'uDoneBloom'),
      uErrorPulse: gl.getUniformLocation(program, 'uErrorPulse'),
      uStaticMode: gl.getUniformLocation(program, 'uStaticMode'),
    };
    this.mode_ = 'webgl2';
    return true;
  }

  /**
   * Compiles a single WebGL2 shader stage.
   * @param {!WebGL2RenderingContext} gl
   * @param {number} type
   * @param {string} source
   * @return {?WebGLShader}
   * @private
   */
  compileShader_(gl, type, source) {
    const shader = gl.createShader(type);
    if (!shader) {
      return null;
    }
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  }

  /**
   * Initializes Canvas2D fallback renderer when WebGL2 is unavailable.
   * @return {boolean}
   * @private
   */
  initCanvas2D_() {
    if (!this.canvas_) {
      return false;
    }
    let ctx = null;
    try {
      ctx = /** @type {?CanvasRenderingContext2D} */ (
          this.canvas_.getContext('2d', {alpha: false}));
    } catch (err) {
      return false;
    }
    if (!ctx) {
      return false;
    }
    this.gl_ = null;
    this.program_ = null;
    this.vao_ = null;
    this.ctx2d_ = ctx;
    this.mode_ = 'canvas2d';
    return true;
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
   * Updates backing buffer resolution with DPR capped at MAX_DPR.
   * @private
   */
  resize_() {
    if (!this.canvas_ || this.destroyed_) {
      return;
    }
    const rawDpr = (typeof window !== 'undefined' && window.devicePixelRatio) ?
        window.devicePixelRatio : 1;
    const dpr = clamp(rawDpr, 1.0, MAX_DPR);
    const rect = this.canvas_.getBoundingClientRect ?
        this.canvas_.getBoundingClientRect() :
        {width: this.canvas_.clientWidth, height: this.canvas_.clientHeight};
    const fallbackW = typeof window !== 'undefined' ? window.innerWidth : 0;
    const fallbackH = typeof window !== 'undefined' ? window.innerHeight : 0;
    const cssW = Math.round(rect.width || this.canvas_.clientWidth ||
        fallbackW);
    const cssH = Math.round(rect.height || this.canvas_.clientHeight ||
        fallbackH);

    if (cssW <= 0 || cssH <= 0) {
      return;
    }

    const pixelW = Math.max(1, Math.round(cssW * dpr));
    const pixelH = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas_.width !== pixelW || this.canvas_.height !== pixelH) {
      this.canvas_.width = pixelW;
      this.canvas_.height = pixelH;
    }
    this.width_ = pixelW;
    this.height_ = pixelH;
    this.dpr_ = dpr;

    if (this.gl_) {
      this.gl_.viewport(0, 0, pixelW, pixelH);
    }

    if (this.running_) {
      this.renderFrame_();
    }
  }

  /**
   * Handles document hidden/visible transitions cleanly.
   * @private
   */
  onVisibilityChange_() {
    if (this.destroyed_ || !this.running_) {
      return;
    }
    if (typeof document !== 'undefined' && document.hidden) {
      this.cancelRaf_();
      this.lastFrameMs_ = 0;
    } else {
      this.scheduleOrDrawStatic_();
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
    if (this.running_) {
      this.scheduleOrDrawStatic_();
    }
  }

  /**
   * Starts animation loop or renders static obsidian frame if reduced-motion.
   * @private
   */
  scheduleOrDrawStatic_() {
    this.cancelRaf_();
    if (this.destroyed_ || !this.running_) {
      return;
    }
    if (this.reducedMotion_) {
      this.slotBlend_ = this.targetSlotBlend_;
      this.renderFrame_();
      return;
    }
    if (typeof document !== 'undefined' && document.hidden) {
      return;
    }
    this.lastFrameMs_ = 0;
    this.rafId_ = requestAnimationFrame(this.boundFrame_);
  }

  /**
   * Cancels any queued animation frame.
   * @private
   */
  cancelRaf_() {
    if (this.rafId_ !== 0) {
      cancelAnimationFrame(this.rafId_);
      this.rafId_ = 0;
    }
  }

  /**
   * Advances simulation state and renders one animation frame.
   * @param {number} nowMs High-resolution timestamp.
   * @private
   */
  onFrame_(nowMs) {
    this.rafId_ = 0;
    if (this.destroyed_ || !this.running_ || this.reducedMotion_) {
      return;
    }
    if (typeof document !== 'undefined' && document.hidden) {
      return;
    }

    const dt = this.lastFrameMs_ > 0 ?
        clamp((nowMs - this.lastFrameMs_) * 0.001, 0.001, MAX_FRAME_DT_SEC) :
        0.016;
    this.lastFrameMs_ = nowMs;

    this.stepState_(dt);
    this.renderFrame_();

    this.rafId_ = requestAnimationFrame(this.boundFrame_);
  }

  /**
   * Smoothly damps audio energy, stage parameters, and color accents.
   * @param {number} dt Elapsed frame delta in seconds.
   * @private
   */
  stepState_(dt) {
    const preset = STAGE_PRESETS[this.stage_] || STAGE_PRESETS['idle'];

    // Fast attack, smooth liquid release on audio bands
    const bassRate = this.targetBass_ > this.smoothBass_ ? 14.0 : 4.2;
    const midRate = this.targetMid_ > this.smoothMid_ ? 12.0 : 4.6;
    const highRate = this.targetHigh_ > this.smoothHigh_ ? 16.0 : 5.4;

    this.smoothBass_ = damp(this.smoothBass_, this.targetBass_, bassRate, dt);
    this.smoothMid_ = damp(this.smoothMid_, this.targetMid_, midRate, dt);
    this.smoothHigh_ = damp(this.smoothHigh_, this.targetHigh_, highRate, dt);

    this.speed_ = damp(this.speed_, preset.speed, 2.4, dt);
    this.warp_ = damp(this.warp_, preset.warp, 2.6, dt);
    this.aurora_ = damp(this.aurora_, preset.aurora, 2.8, dt);
    this.pulse_ = damp(this.pulse_, preset.pulse, 2.6, dt);
    this.ripple_ = damp(this.ripple_, preset.ripple, 2.6, dt);
    this.slotBlend_ = damp(this.slotBlend_, this.targetSlotBlend_, 4.5, dt);

    // Decay transient completion bloom and failure pulse cleanly
    this.doneBloom_ = damp(this.doneBloom_, 0.0, 1.15, dt);
    const failTarget = this.stage_ === 'failed' ? 0.14 : 0.0;
    this.errorPulse_ = damp(this.errorPulse_, failTarget, 1.35, dt);

    const audioAccel = 1.0 + this.smoothBass_ * 0.65 + this.smoothMid_ * 0.35;
    this.phaseTime_ += dt * this.speed_ * audioAccel;
  }

  /**
   * Dispatches a single frame draw to WebGL2 or Canvas2D fallback.
   * @private
   */
  renderFrame_() {
    if (this.width_ <= 0 || this.height_ <= 0) {
      return;
    }
    if (this.mode_ === 'webgl2') {
      this.renderWebGL_();
    } else if (this.mode_ === 'canvas2d') {
      this.renderCanvas2D_();
    }
  }

  /**
   * Renders one WebGL2 liquid shader frame.
   * @private
   */
  renderWebGL_() {
    const gl = this.gl_;
    if (!gl || !this.program_ || !this.vao_ || gl.isContextLost()) {
      return;
    }
    const u = this.uniforms_;
    gl.useProgram(this.program_);
    gl.bindVertexArray(this.vao_);
    gl.uniform2f(u.uResolution, this.width_, this.height_);
    gl.uniform1f(u.uTime, this.phaseTime_);
    gl.uniform1f(u.uBass, this.smoothBass_);
    gl.uniform1f(u.uMid, this.smoothMid_);
    gl.uniform1f(u.uHigh, this.smoothHigh_);
    gl.uniform1f(u.uSlotBlend, this.slotBlend_);
    gl.uniform1f(u.uWarp, this.warp_);
    gl.uniform1f(u.uAurora, this.aurora_);
    gl.uniform1f(u.uPulse, this.pulse_);
    gl.uniform1f(u.uRipple, this.ripple_);
    gl.uniform1f(u.uDoneBloom, this.doneBloom_);
    gl.uniform1f(u.uErrorPulse, this.errorPulse_);
    gl.uniform1f(u.uStaticMode, this.reducedMotion_ ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /**
   * Renders the Canvas2D liquid-wave fallback (or static obsidian gradient).
   * @private
   */
  renderCanvas2D_() {
    const ctx = this.ctx2d_;
    if (!ctx) {
      return;
    }
    const w = this.width_;
    const h = this.height_;
    const b = this.slotBlend_;

    // Deep OLED obsidian base
    const baseGrad = ctx.createLinearGradient(0, 0, 0, h);
    baseGrad.addColorStop(0.0, '#06070d');
    baseGrad.addColorStop(0.55, '#090b16');
    baseGrad.addColorStop(1.0, '#06070d');
    ctx.fillStyle = baseGrad;
    ctx.fillRect(0, 0, w, h);

    // Primary and secondary radial obsidian-aurora glows
    const pR = Math.round(34 + (244 - 34) * b);
    const pG = Math.round(211 + (63 - 211) * b);
    const pB = Math.round(238 + (94 - 238) * b);

    const sR = Math.round(139 + (168 - 139) * b);
    const sG = Math.round(92 + (85 - 92) * b);
    const sB = Math.round(246 + (247 - 246) * b);

    const glowA = ctx.createRadialGradient(
        w * 0.20, h * 0.22, 0,
        w * 0.20, h * 0.22, Math.max(w, h) * 0.62);
    const alphaA = this.reducedMotion_ ?
        0.13 : clamp(0.11 + this.aurora_ * 0.06 + this.smoothBass_ * 0.09,
            0.08, 0.24);
    glowA.addColorStop(0.0, `rgba(${pR}, ${pG}, ${pB}, ${alphaA.toFixed(3)})`);
    glowA.addColorStop(1.0, 'rgba(6, 7, 13, 0)');
    ctx.fillStyle = glowA;
    ctx.fillRect(0, 0, w, h);

    const glowB = ctx.createRadialGradient(
        w * 0.82, h * 0.78, 0,
        w * 0.82, h * 0.78, Math.max(w, h) * 0.58);
    const alphaB = this.reducedMotion_ ?
        0.12 : clamp(0.10 + this.aurora_ * 0.05 + this.smoothMid_ * 0.08,
            0.08, 0.22);
    glowB.addColorStop(0.0, `rgba(${sR}, ${sG}, ${sB}, ${alphaB.toFixed(3)})`);
    glowB.addColorStop(1.0, 'rgba(6, 7, 13, 0)');
    ctx.fillStyle = glowB;
    ctx.fillRect(0, 0, w, h);

    if (this.errorPulse_ > 0.01) {
      const failGlow = ctx.createRadialGradient(
          w * 0.5, h * 0.5, 0,
          w * 0.5, h * 0.5, Math.max(w, h) * 0.55);
      const errA = clamp(this.errorPulse_ * 0.20, 0.0, 0.20);
      failGlow.addColorStop(0.0, `rgba(235, 86, 52, ${errA.toFixed(3)})`);
      failGlow.addColorStop(1.0, 'rgba(6, 7, 13, 0)');
      ctx.fillStyle = failGlow;
      ctx.fillRect(0, 0, w, h);
    }

    if (this.reducedMotion_) {
      return;
    }

    // Layered silk interference waves in Canvas2D fallback
    const t = this.phaseTime_;
    const layers = 4;
    const stepX = Math.max(18, Math.round(w / 48));
    ctx.save();
    ctx.lineCap = 'round';
    for (let i = 0; i < layers; i++) {
      const ratio = i / (layers - 1);
      const yBase = h * (0.28 + ratio * 0.44);
      const amp = h * (0.045 + 0.025 * this.warp_ + this.smoothBass_ * 0.04);
      const freq1 = (0.0022 + i * 0.0007) / this.dpr_;
      const freq2 = (0.0048 - i * 0.0005) / this.dpr_;
      const phase1 = t * (0.85 + i * 0.18) + i * 1.4;
      const phase2 = -t * (0.62 + i * 0.12) + i * 2.1;

      ctx.beginPath();
      for (let x = 0; x <= w + stepX; x += stepX) {
        const wave = Math.sin(x * freq1 + phase1) * amp +
            Math.cos(x * freq2 + phase2) * (amp * 0.48);
        const y = yBase + wave;
        if (x === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }

      const usePrimary = (i % 2) === 0;
      const r = usePrimary ? pR : sR;
      const g = usePrimary ? pG : sG;
      const cB = usePrimary ? pB : sB;
      const strokeAlpha = clamp(
          0.10 + this.aurora_ * 0.07 + this.smoothHigh_ * 0.08, 0.06, 0.28);
      ctx.strokeStyle = `rgba(${r}, ${g}, ${cB}, ${strokeAlpha.toFixed(3)})`;
      ctx.lineWidth = (1.6 + (i === 1 ? 1.2 : 0.4)) * this.dpr_;
      ctx.stroke();
    }
    ctx.restore();
  }
}

export {LiquidBackdropEngine};
