# Product Guidelines: Liquid-Mania v4

## UX & Product Principles

1. **Truthful Measurement Only (Zero Placebo Controls)**:
   - Never display guessed or heuristic pre-generation Star Rating previews.
   - Difficulty selection is strictly mutually exclusive: **Dan Tier** OR **Sunny SR** (NPS is permanently excluded as an input).
   - `CFG Scale` MUST be visibly disabled with an explanatory tooltip whenever both `style_tags` and `negative_style_tags` are empty.
   - When optional `rosu-pp-py` is not installed, official osu!mania SR MUST report `null` / `"N/A (rosu-pp-py not installed)"` — never fabricate an estimate.
2. **Playability & Zero Stub-LN Guarantee**:
   - Every exported `v4-RC` `.osu` file MUST satisfy `OD=8.0`, integer-millisecond `[HitObjects]` (playable in both `osu!stable` and `osu!lazer`), exact `float64` `[TimingPoints]`, zero green SV lines, `note_count >= 1`, `stub_ln_count == 0` (`< 1.0 beat`), and `ln_count == 0` in `pure_rice` mode.
   - Phase-5 GRPO training is strictly gated behind empirical verification (`eval_real_chart_gate.json["gate_passed"] == True` on out-of-sample `val` human charts with `benchmark_holdout` sealed).

## Disk, Data & Security Boundaries (Ironclad)

1. **Read-Only Raw Corpus**: `F:\osufile` (`osu!lazer` Realm store and `F:\osufile\exports\`) MUST NEVER be mutated.
2. **Zero Writes to `C:` Drive**: Local `C:` has `< 2 GB` free. All datasets, caches (`UV_CACHE_DIR`, `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`), Realm temp copies, Studio work directories, and pytest temporary directories (`TEMP`, `TMP`, `--basetemp`) MUST target **`E:\liquid_mania_v4\`** (or caller-provided off-`C:` paths).
3. **Localhost Studio Security & Hygiene**:
   - Bind loopback by default with pure-ASGI `HostOriginMiddleware` layered outside `BodyLimitMiddleware` (`<= 51 MB` body / `<= 50 MB` file cap).
   - Zero external CDN links in `index_v4.html`; render all user-supplied strings strictly via `.textContent` (never `innerHTML`); sanitize Windows-illegal filename characters, control characters, and `.osu` INI newlines.

## Voice, Tone & Documentation Standards

- **Code, Identifiers & Tests**: Concise, precise English docstrings, type annotations, structured error codes (`snake_case` API contracts), and actionable error messages.
- **User-Facing Studio Copy & Engineering Reports**: Bilingual Chinese/English clarity preserving canonical 4K osu!mania terminology (`PURE_RC`, `DECO_LN`, Dan tiers, Sunny SR, Pitch Relevance, 留白, 纵连/交互/手序).
- **Spec-First Fidelity**: Authoritative contracts live in `spec/SPEC-*.md`; any deviation discovered during implementation MUST update the corresponding spec and `conductor/tech-stack.md` before proceeding.
