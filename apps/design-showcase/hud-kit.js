/**
 * Phidias × Meta Ray-Ban Display — Zero-Build HUD Kit & Neural Band Simulator
 * Handles 5 interactive HUD scenes, Neural Band (Arrows + Enter) grammar,
 * band.buzz haptic dictionary, optical backgrounds, and <=40-word redline check.
 */
(function () {
  "use strict";

  const HAPTICS = {
    NAV_DETENT: { name: "NAV_DETENT", durationMs: 18, strength: 25, alert: false },
    CONFIRM_TICK: { name: "CONFIRM_TICK", durationMs: 35, strength: 45, alert: false },
    PASSIVE_WHISPER: { name: "PASSIVE_WHISPER", durationMs: 45, strength: 35, alert: false },
    OBJECTIVE_DONE: { name: "OBJECTIVE_DONE", durationMs: 80, strength: 65, alert: false },
    ALERT_OVERLOAD: { name: "ALERT_OVERLOAD", durationMs: 180, strength: 95, alert: true },
  };

  const BACKGROUNDS = {
    lab: {
      label: "实验室机械臂台",
      pure: false,
      svg: `
        <svg viewBox="0 0 600 600" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <radialGradient id="labLamp" cx="72%" cy="18%" r="60%">
              <stop offset="0%" stop-color="#ffdcb0" stop-opacity="0.45"/>
              <stop offset="45%" stop-color="#5d4c3b" stop-opacity="0.25"/>
              <stop offset="100%" stop-color="#0f1215" stop-opacity="1"/>
            </radialGradient>
            <linearGradient id="benchSurface" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#20252b"/>
              <stop offset="100%" stop-color="#111417"/>
            </linearGradient>
            <pattern id="breadboard" width="24" height="24" patternUnits="userSpaceOnUse">
              <circle cx="12" cy="12" r="2" fill="#0a0c0e"/>
            </pattern>
          </defs>
          <rect width="600" height="600" fill="#13171b"/>
          <rect width="600" height="600" fill="url(#labLamp)"/>
          <!-- Optical breadboard table -->
          <polygon points="0,390 600,360 600,600 0,600" fill="url(#benchSurface)"/>
          <polygon points="0,390 600,360 600,600 0,600" fill="url(#breadboard)" opacity="0.7"/>
          <line x1="0" y1="390" x2="600" y2="360" stroke="#3b434d" stroke-width="2"/>
          <!-- Oscilloscope glow on back shelf -->
          <rect x="34" y="210" width="138" height="92" rx="6" fill="#1d2329" stroke="#363e47"/>
          <rect x="46" y="224" width="90" height="58" rx="3" fill="#0d1b18"/>
          <polyline points="50,254 64,254 70,236 82,272 92,248 106,254 132,254" fill="none" stroke="#2c7a5b" stroke-width="2"/>
          <!-- Articulated Robot Arm Silhouette -->
          <rect x="360" y="340" width="84" height="36" rx="4" fill="#2c3138"/>
          <rect x="386" y="215" width="32" height="130" rx="6" fill="#3a414a" transform="rotate(-14 402 340)"/>
          <circle cx="372" cy="218" r="20" fill="#4f5661" stroke="#23272c" stroke-width="3"/>
          <rect x="245" y="196" width="132" height="24" rx="6" fill="#464d57" transform="rotate(18 372 218)"/>
          <circle cx="248" cy="256" r="14" fill="#5e6570"/>
          <!-- Gripper fingers & red target cube -->
          <path d="M234 268 L226 302 M262 268 L270 302" stroke="#7c8490" stroke-width="5" stroke-linecap="round"/>
          <rect x="232" y="318" width="34" height="34" rx="3" fill="#6b3b2c" stroke="#92533f"/>
        </svg>`,
    },
    cafe: {
      label: "咖啡馆桌面",
      pure: false,
      svg: `
        <svg viewBox="0 0 600 600" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <radialGradient id="cafeSun" cx="24%" cy="22%" r="72%">
              <stop offset="0%" stop-color="#f2dec0" stop-opacity="0.72"/>
              <stop offset="50%" stop-color="#9e7f5f" stop-opacity="0.45"/>
              <stop offset="100%" stop-color="#2b211a" stop-opacity="1"/>
            </radialGradient>
            <linearGradient id="oakTable" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#614633"/>
              <stop offset="100%" stop-color="#3c2a1e"/>
            </linearGradient>
          </defs>
          <rect width="600" height="600" fill="#3a2d24"/>
          <rect width="600" height="600" fill="url(#cafeSun)"/>
          <!-- Soft window bokeh -->
          <circle cx="110" cy="120" r="68" fill="#fae8cb" opacity="0.22"/>
          <circle cx="230" cy="90" r="44" fill="#f7dcb3" opacity="0.18"/>
          <circle cx="490" cy="145" r="56" fill="#d9a574" opacity="0.16"/>
          <!-- Oak table plane -->
          <polygon points="0,350 600,330 600,600 0,600" fill="url(#oakTable)"/>
          <line x1="0" y1="350" x2="600" y2="330" stroke="#7a5b44" stroke-width="2" opacity="0.6"/>
          <!-- Ceramic cup & saucer -->
          <ellipse cx="430" cy="462" rx="68" ry="20" fill="#8f877b"/>
          <path d="M388 412 Q390 462 430 462 Q470 462 472 412 Z" fill="#b7afa2"/>
          <ellipse cx="430" cy="412" rx="42" ry="12" fill="#4b3222"/>
          <!-- Notebook edge -->
          <polygon points="75,415 260,396 290,520 96,545" fill="#9c9385"/>
        </svg>`,
    },
    stage: {
      label: "舞台现场",
      pure: false,
      svg: `
        <svg viewBox="0 0 600 600" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <radialGradient id="spotWarm" cx="30%" cy="10%" r="65%">
              <stop offset="0%" stop-color="#d8864f" stop-opacity="0.5"/>
              <stop offset="55%" stop-color="#4e2e20" stop-opacity="0.25"/>
              <stop offset="100%" stop-color="#0a0b0e" stop-opacity="1"/>
            </radialGradient>
            <radialGradient id="spotCyan" cx="76%" cy="14%" r="60%">
              <stop offset="0%" stop-color="#4c8796" stop-opacity="0.45"/>
              <stop offset="100%" stop-color="#0a0b0e" stop-opacity="0"/>
            </radialGradient>
          </defs>
          <rect width="600" height="600" fill="#090b0f"/>
          <rect width="600" height="600" fill="url(#spotWarm)"/>
          <rect width="600" height="600" fill="url(#spotCyan)"/>
          <!-- Stage truss & light beams -->
          <polygon points="150,0 205,0 320,440 40,440" fill="#d8864f" opacity="0.1"/>
          <polygon points="430,0 485,0 560,440 280,440" fill="#5b9aa8" opacity="0.1"/>
          <rect x="0" y="430" width="600" height="170" fill="#111319"/>
          <!-- Synth keyboard rig -->
          <rect x="150" y="388" width="300" height="34" rx="4" fill="#212630" stroke="#39404f"/>
          <rect x="166" y="394" width="268" height="10" fill="#464d59"/>
          <line x1="210" y1="422" x2="180" y2="570" stroke="#2c313b" stroke-width="8"/>
          <line x1="390" y1="422" x2="420" y2="570" stroke="#2c313b" stroke-width="8"/>
          <!-- Mic stand silhouette -->
          <line x1="115" y1="240" x2="115" y2="560" stroke="#2f343d" stroke-width="5"/>
          <ellipse cx="115" cy="232" rx="10" ry="14" fill="#3b424d"/>
        </svg>`,
    },
    pure: {
      label: "纯黑眼镜模式",
      pure: true,
      svg: `<svg viewBox="0 0 600 600" xmlns="http://www.w3.org/2000/svg"><rect width="600" height="600" fill="#000000"/></svg>`,
    },
  };

  const SCENE_META = [
    { id: "robotics-teleop", title: "Robotics Teleop HUD", sub: "AIRBOT / LeRobot 盲操驾驶舱" },
    { id: "gsplat-compass", title: "4DGS Scanner Compass", sub: "DepthCrafter 视角覆盖引导仪" },
    { id: "vision-snap", title: "AI Vision Snap", sub: "第一视角识物与空间记忆" },
    { id: "mnesis-bee", title: "Mnesis Bee Proactive Card", sub: "零录音留存主动记忆卡片" },
    { id: "stage-midi", title: "Stage MIDI Prompter", sub: "CoreMIDI / FLOW 8 舞台提词" },
  ];

  // Mutable state for the 5 interactive scenes
  const state = {
    sceneIndex: 0,
    bgKey: "lab",
    showSafeMargin: false,
    showPhiGrid: false,
    showWordRedline: true,
    glassesMode: false,

    // Per-scene interactive states
    teleop: {
      focus: 0,
      paused: false,
      overload: false,
      torque: 4.2,
      latencyMs: 14,
    },
    gsplat: {
      focus: 0,
      sectors: [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], // 8/12 captured
      elevationDeg: 15,
    },
    vision: {
      phase: "result", // "ready" | "capturing" | "result"
      focus: 0,
      savedToast: false,
      presetIndex: 0,
      presets: [
        {
          title: "Probe 10x · Calibrated",
          line2: "Tip intact · 1 kHz square",
          line3: "Saved: Lab Bench C2",
        },
        {
          title: "Hex Key · 4mm Ball",
          line2: "Magnetic tray · Left bay",
          line3: "Last seen: 18 min ago",
        },
      ],
    },
    bee: {
      cardIndex: 0,
      focus: 0,
      archivedNote: "",
      cards: [
        {
          badge: "TO-DO EXTRACTED",
          body: "Send Phidias HUD spec to Alex before 18:00.",
          actionLabel: "Confirm & Archive",
        },
        {
          badge: "CALENDAR · .ICS",
          body: "Lab Sync · Thu 14:30 · Room 402.",
          actionLabel: "Export .ics Invite",
        },
        {
          badge: "HARDWARE RADAR",
          body: "Keystation Mini 32 · USB-C MIDI.",
          actionLabel: "Save to Radar",
        },
      ],
    },
    stage: {
      focus: 0,
      bpm: 124,
      syncActive: false,
      beat: 0,
      cueIndex: 0,
      chords: ["Am7", "Dm9", "G13", "Cmaj7"],
      cues: [
        { current: "Hold bridge 4 bars, cue synth pad.", next: "Next: Chorus drop on Beat 1" },
        { current: "Chorus drop · Open filter cutoff.", next: "Next: Guitar solo 8 bars" },
        { current: "Outro decrescendo · Hold Am7.", next: "Next: Set end · Mute rig" },
      ],
    },
  };

  let stageBeatTimer = null;
  let hapticResetTimer = null;

  // DOM References
  const els = {};

  function cacheElements() {
    els.lensViewport = document.getElementById("lens-viewport");
    els.opticalBg = document.getElementById("optical-bg");
    els.hudSafeArea = document.getElementById("hud-safe-area");
    els.safeMarginOverlay = document.getElementById("safe-margin-overlay");
    els.phiGridOverlay = document.getElementById("phi-grid-overlay");
    els.cameraLed = document.getElementById("camera-led");
    els.bgSwitcher = document.getElementById("bg-switcher");
    els.sceneList = document.getElementById("scene-list");
    els.hapticBar = document.getElementById("haptic-bar");
    els.wordCountVal = document.getElementById("word-count-val");
    els.minFontVal = document.getElementById("min-font-val");
    els.marginAuditVal = document.getElementById("margin-audit-val");
    els.btnToggleMargin = document.getElementById("btn-toggle-margin");
    els.btnTogglePhi = document.getElementById("btn-toggle-phi");
    els.btnToggleRedline = document.getElementById("btn-toggle-redline");
    els.btnGlassesMode = document.getElementById("btn-glasses-mode");
  }

  function triggerHaptic(hapticKey) {
    const spec = HAPTICS[hapticKey] || HAPTICS.NAV_DETENT;
    if (navigator.vibrate) {
      try {
        navigator.vibrate(spec.alert ? [120, 70, 180] : spec.durationMs);
      } catch (_) {
        // Ignore browser permissions
      }
    }
    if (!els.hapticBar) return;
    els.hapticBar.textContent = `band.buzz · ${spec.name} (${spec.durationMs}ms / ${spec.strength}%)`;
    els.hapticBar.classList.remove("is-buzzing", "is-alert");
    void els.hapticBar.offsetWidth;
    els.hapticBar.classList.add(spec.alert ? "is-alert" : "is-buzzing");
    clearTimeout(hapticResetTimer);
    hapticResetTimer = setTimeout(() => {
      els.hapticBar.classList.remove("is-buzzing", "is-alert");
    }, 850);
  }

  function buildCompassSvg(sectors) {
    const cx = 98;
    const cy = 98;
    const rOuter = 82;
    const rInner = 58;
    const total = sectors.length;
    const activeIdx = sectors.indexOf(0);
    let paths = "";

    for (let i = 0; i < total; i++) {
      const a0 = ((i * 360) / total - 90 + 4) * (Math.PI / 180);
      const a1 = (((i + 1) * 360) / total - 90 - 4) * (Math.PI / 180);
      const x1 = cx + rOuter * Math.cos(a0);
      const y1 = cy + rOuter * Math.sin(a0);
      const x2 = cx + rOuter * Math.cos(a1);
      const y2 = cy + rOuter * Math.sin(a1);
      const x3 = cx + rInner * Math.cos(a1);
      const y3 = cy + rInner * Math.sin(a1);
      const x4 = cx + rInner * Math.cos(a0);
      const y4 = cy + rInner * Math.sin(a0);

      let fill = "rgba(54, 84, 92, 0.35)";
      let stroke = "#6FA7B5";
      if (sectors[i] === 1) {
        fill = "rgba(44, 230, 104, 0.28)";
        stroke = "#2CE668";
      } else if (i === activeIdx) {
        fill = "rgba(216, 121, 79, 0.35)";
        stroke = "#D8794F";
      }

      paths += `<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${rOuter} ${rOuter} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)} L ${x3.toFixed(1)} ${y3.toFixed(1)} A ${rInner} ${rInner} 0 0 0 ${x4.toFixed(1)} ${y4.toFixed(1)} Z" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>`;
    }

    const doneCount = sectors.filter((v) => v === 1).length;
    return `
      <svg class="compass-svg" viewBox="0 0 196 196" xmlns="http://www.w3.org/2000/svg">
        <circle cx="${cx}" cy="${cy}" r="42" fill="none" stroke="rgba(111,167,181,0.3)" stroke-width="1"/>
        ${paths}
        <text x="${cx}" y="${cy + 6}" text-anchor="middle" fill="#F4F0E7" font-family="Newsreader, Georgia, serif" font-size="30" font-weight="500">${doneCount}/${total}</text>
      </svg>`;
  }

  function renderActionList(items, focusIndex) {
    return `
      <div class="hud-action-list">
        ${items
          .map(
            (item, idx) => `
          <div class="hud-action-item ${idx === focusIndex ? "is-focused" : ""}">
            <span class="hud-action-item-left">${item.label}</span>
            <span class="hud-action-key">${idx === focusIndex ? (item.key || "Enter") : ""}</span>
          </div>`
          )
          .join("")}
      </div>`;
  }

  function renderPagerFooter(hint) {
    const dots = SCENE_META.map(
      (_, i) => `<span class="hud-pager-dot ${i === state.sceneIndex ? "is-active" : ""}"></span>`
    ).join("");
    return `
      <div class="hud-footer">
        <div class="hud-pager-dots">${dots}</div>
        <div class="hud-gesture-hint">${hint}</div>
      </div>`;
  }

  function renderScene() {
    const sceneId = SCENE_META[state.sceneIndex].id;
    let html = "";
    let cameraActive = false;

    if (sceneId === "robotics-teleop") {
      const t = state.teleop;
      const statusClass = t.overload ? "is-alert" : t.paused ? "is-terra" : "is-nominal";
      const statusText = t.overload ? "OVERLOAD" : t.paused ? "PAUSED" : `LIVE · ${t.latencyMs}MS`;
      const torquePct = Math.min(100, Math.round((t.torque / 12.0) * 100));
      const meterClass = t.overload ? "is-alert" : t.paused ? "is-terra" : "";

      const actions = [
        { label: t.paused ? "Resume Teleop" : "Pause Teleop", key: "Enter" },
        { label: t.overload ? "Clear E-Stop" : "Sim Overload", key: "Enter" },
        { label: "Zero Gripper", key: "Enter" },
      ];

      html = `
        <div class="hud-topbar">
          <div class="hud-brand-chip">
            <span class="hud-phi-badge">Φ</span>
            <span class="hud-mode-label">AIRBOT TELEOP</span>
          </div>
          <span class="hud-status-pill ${statusClass}"><span class="hud-dot"></span>${statusText}</span>
        </div>
        <div class="hud-main">
          <div class="hud-frame ${t.overload ? "is-alert" : ""}">
            <div class="hud-phi-split">
              <div>
                <p class="hud-label">${t.overload ? "J4 TORQUE CRITICAL" : "J4 GRIPPER TORQUE"}</p>
                <p class="hud-hero" style="color:${t.overload ? "var(--hud-red)" : "var(--hud-ivory)"}">${t.torque.toFixed(1)} Nm</p>
              </div>
              <div>
                <p class="hud-label">TARGET TASK</p>
                <p class="hud-body">Bin A → B</p>
              </div>
            </div>
            <div class="hud-meter-track" style="margin-top:12px;">
              <div class="hud-meter-fill ${meterClass}" style="width:${torquePct}%"></div>
            </div>
          </div>
          ${renderActionList(actions, t.focus)}
        </div>
        ${renderPagerFooter("↑↓ Focus · Enter Act · ←→ Scene")}`;
    } else if (sceneId === "gsplat-compass") {
      const g = state.gsplat;
      const done = g.sectors.filter((v) => v === 1).length;
      const pct = Math.round((done / g.sectors.length) * 100);
      const locked = done === g.sectors.length;
      const actions = [
        { label: locked ? "Reset 4DGS Orbit" : "Log Current Sector", key: "Enter" },
        { label: `Elevation +${g.elevationDeg}°`, key: "Enter" },
      ];

      html = `
        <div class="hud-topbar">
          <div class="hud-brand-chip">
            <span class="hud-phi-badge">Φ</span>
            <span class="hud-mode-label">4DGS COMPASS</span>
          </div>
          <span class="hud-status-pill ${locked ? "is-nominal" : "is-terra"}"><span class="hud-dot"></span>${locked ? "SCAN LOCKED" : `${pct}% COVER`}</span>
        </div>
        <div class="hud-main">
          <div class="compass-wrap">
            ${buildCompassSvg(g.sectors)}
            <div style="display:flex;flex-direction:column;gap:8px;">
              <p class="hud-label">NEXT VIEWPOINT</p>
              <p class="hud-heading">${locked ? "Orbit Ready" : "Step +30° Right"}</p>
              <p class="hud-body" style="color:var(--hud-aegean-lit);">Dist 0.85m · Elev +${g.elevationDeg}°</p>
            </div>
          </div>
          ${renderActionList(actions, g.focus)}
        </div>
        ${renderPagerFooter("Enter Log View · ←→ Scene")}`;
    } else if (sceneId === "vision-snap") {
      const v = state.vision;
      cameraActive = v.phase === "capturing";
      const preset = v.presets[v.presetIndex];
      const statusText = v.phase === "capturing" ? "VLM 1.2S" : v.phase === "ready" ? "CAM READY" : "IDENTIFIED";
      const statusClass = v.phase === "capturing" ? "is-terra" : "is-nominal";

      let centerHtml = "";
      if (v.phase === "ready") {
        centerHtml = `
          <div class="viewfinder-box">
            <span class="vf-corner vf-tl"></span><span class="vf-corner vf-tr"></span>
            <span class="vf-corner vf-bl"></span><span class="vf-corner vf-br"></span>
            <p class="hud-label">SPATIAL MEMORY READY</p>
            <p class="hud-heading">Point & Pinch to Snap</p>
            <p class="hud-body" style="color:var(--hud-muted);">Last: Keys · Desk Left</p>
          </div>`;
      } else if (v.phase === "capturing") {
        centerHtml = `
          <div class="viewfinder-box" style="border-color:var(--hud-terra);">
            <span class="vf-corner vf-tl"></span><span class="vf-corner vf-tr"></span>
            <span class="vf-corner vf-bl"></span><span class="vf-corner vf-br"></span>
            <p class="hud-label" style="color:var(--hud-terra);">1080P LED ON · LOCAL VLM</p>
            <p class="hud-heading">Analyzing Frame...</p>
          </div>`;
      } else {
        centerHtml = `
          <div class="viewfinder-box">
            <span class="vf-corner vf-tl"></span><span class="vf-corner vf-tr"></span>
            <span class="vf-corner vf-bl"></span><span class="vf-corner vf-br"></span>
            <p class="hud-heading">${preset.title}</p>
            <p class="hud-body">${preset.line2}</p>
            <p class="hud-body" style="color:var(--hud-terra);">${v.savedToast ? "Memory Clipped · FTS5" : preset.line3}</p>
          </div>`;
      }

      const actions =
        v.phase === "result"
          ? [
              { label: "Re-Snap Frame", key: "Enter" },
              { label: "Recall Spatial Memory", key: "Enter" },
            ]
          : [{ label: "Capture 1080p Frame", key: "Enter" }];

      html = `
        <div class="hud-topbar">
          <div class="hud-brand-chip">
            <span class="hud-phi-badge">Φ</span>
            <span class="hud-mode-label">VISION SNAP</span>
          </div>
          <span class="hud-status-pill ${statusClass}"><span class="hud-dot"></span>${statusText}</span>
        </div>
        <div class="hud-main">
          ${centerHtml}
          ${renderActionList(actions, Math.min(v.focus, actions.length - 1))}
        </div>
        ${renderPagerFooter("Enter Snap · ↑↓ Switch")}`;
    } else if (sceneId === "mnesis-bee") {
      const b = state.bee;
      const card = b.cards[b.cardIndex];
      const actions = [
        { label: card.actionLabel, key: "Enter" },
        { label: `Next Card (${b.cardIndex + 1}/${b.cards.length})`, key: "Enter" },
      ];

      html = `
        <div class="hud-topbar">
          <div class="hud-brand-chip">
            <span class="hud-phi-badge">Φ</span>
            <span class="hud-mode-label">MNESIS BEE</span>
          </div>
          <span class="hud-status-pill is-terra"><span class="hud-dot"></span>0 AUDIO KEPT</span>
        </div>
        <div class="hud-main">
          <div class="hud-frame is-terra">
            <p class="hud-label" style="color:var(--hud-terra);margin-bottom:8px;">${card.badge}</p>
            <p class="hud-body" style="font-size:27px;">${b.archivedNote || card.body}</p>
          </div>
          ${renderActionList(actions, b.focus)}
        </div>
        ${renderPagerFooter("Enter Archive · ↑↓ Focus")}`;
    } else if (sceneId === "stage-midi") {
      const s = state.stage;
      const cue = s.cues[s.cueIndex];
      const chordCells = s.chords
        .map((c, idx) => `<div class="chord-cell ${idx === s.beat % 4 ? "is-current" : ""}">${c}</div>`)
        .join("");

      const actions = [
        { label: s.syncActive ? "Stop MIDI Sync" : "Start MIDI Sync", key: "Enter" },
        { label: "Next Lyric Cue", key: "Enter" },
      ];

      html = `
        <div class="hud-topbar">
          <div class="hud-brand-chip">
            <span class="hud-phi-badge">Φ</span>
            <span class="hud-mode-label">STAGE MIDI</span>
          </div>
          <span class="hud-status-pill ${s.syncActive ? "is-nominal" : ""}"><span class="hud-dot"></span>${s.bpm} BPM · 4/4</span>
        </div>
        <div class="hud-main">
          <div class="chord-strip">${chordCells}</div>
          <div class="prompter-cue">
            <p class="hud-body" style="font-size:28px;">${cue.current}</p>
          </div>
          <p class="prompter-next">${cue.next}</p>
          ${renderActionList(actions, s.focus)}
        </div>
        ${renderPagerFooter("Enter Sync · ↑↓ Cue")}`;
    }

    els.hudSafeArea.innerHTML = html;
    els.cameraLed.classList.toggle("is-camera-on", cameraActive);
    auditRedline();
  }

  function countHudTokens(text) {
    const cleaned = text.replace(/\s+/g, " ").trim();
    if (!cleaned) return 0;
    const tokens = cleaned.match(/[\u4e00-\u9fff]|[A-Za-z0-9]+(?:[.'/:+\-→°]+[A-Za-z0-9]+)*|Φ/g);
    return tokens ? tokens.length : 0;
  }

  function auditRedline() {
    if (!els.hudSafeArea || !els.wordCountVal) return;

    // 1. Word/Token count <= 40
    const rawText = els.hudSafeArea.innerText || "";
    const count = countHudTokens(rawText);
    els.wordCountVal.textContent = `${count} / 40`;
    els.wordCountVal.classList.toggle("is-pass", count <= 40);
    els.wordCountVal.classList.toggle("is-fail", count > 40);

    // 2. Minimum body font-size >= 24px
    const bodyNodes = els.hudSafeArea.querySelectorAll(".hud-body, .hud-body-sans, .hud-action-item");
    let minPx = 99;
    bodyNodes.forEach((node) => {
      const sz = parseFloat(window.getComputedStyle(node).fontSize);
      if (!Number.isNaN(sz) && sz < minPx) minPx = sz;
    });
    if (minPx === 99) minPx = 24;
    els.minFontVal.textContent = `${Math.round(minPx)}px`;
    els.minFontVal.classList.toggle("is-pass", minPx >= 24);
    els.minFontVal.classList.toggle("is-fail", minPx < 24);

    // 3. Safe Margin Overflow Check
    const safeRect = els.hudSafeArea.getBoundingClientRect();
    const overflow = els.hudSafeArea.scrollHeight > els.hudSafeArea.clientHeight + 2;
    els.marginAuditVal.textContent = overflow ? "CLIP" : "48px OK";
    els.marginAuditVal.classList.toggle("is-pass", !overflow && safeRect.width > 0);
    els.marginAuditVal.classList.toggle("is-fail", overflow);
  }

  function handleAction(action) {
    const sceneId = SCENE_META[state.sceneIndex].id;

    if (action === "left") {
      state.sceneIndex = (state.sceneIndex - 1 + SCENE_META.length) % SCENE_META.length;
      triggerHaptic("NAV_DETENT");
      syncUiControls();
      renderScene();
      return;
    }

    if (action === "right") {
      state.sceneIndex = (state.sceneIndex + 1) % SCENE_META.length;
      triggerHaptic("NAV_DETENT");
      syncUiControls();
      renderScene();
      return;
    }

    if (action === "up" || action === "down") {
      const delta = action === "up" ? -1 : 1;
      const maxFocus =
        sceneId === "robotics-teleop"
          ? 3
          : sceneId === "vision-snap" && state.vision.phase !== "result"
          ? 1
          : 2;

      const targetObj =
        sceneId === "robotics-teleop"
          ? state.teleop
          : sceneId === "gsplat-compass"
          ? state.gsplat
          : sceneId === "vision-snap"
          ? state.vision
          : sceneId === "mnesis-bee"
          ? state.bee
          : state.stage;

      targetObj.focus = (targetObj.focus + delta + maxFocus) % maxFocus;
      triggerHaptic("NAV_DETENT");
      renderScene();
      return;
    }

    if (action === "back") {
      if (sceneId === "robotics-teleop" && state.teleop.overload) {
        state.teleop.overload = false;
        state.teleop.torque = 4.2;
      } else if (sceneId === "vision-snap") {
        state.vision.phase = "ready";
        state.vision.savedToast = false;
      } else if (sceneId === "stage-midi" && state.stage.syncActive) {
        toggleStageBeat(false);
      }
      triggerHaptic("CONFIRM_TICK");
      renderScene();
      return;
    }

    if (action === "enter") {
      if (sceneId === "robotics-teleop") {
        const t = state.teleop;
        if (t.focus === 0) {
          t.paused = !t.paused;
          triggerHaptic("CONFIRM_TICK");
        } else if (t.focus === 1) {
          t.overload = !t.overload;
          t.torque = t.overload ? 11.8 : 4.2;
          triggerHaptic(t.overload ? "ALERT_OVERLOAD" : "CONFIRM_TICK");
        } else {
          t.torque = 0.0;
          t.overload = false;
          triggerHaptic("OBJECTIVE_DONE");
        }
      } else if (sceneId === "gsplat-compass") {
        const g = state.gsplat;
        if (g.focus === 0) {
          const nextIdx = g.sectors.indexOf(0);
          if (nextIdx === -1) {
            g.sectors = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
            triggerHaptic("CONFIRM_TICK");
          } else {
            g.sectors[nextIdx] = 1;
            const complete = g.sectors.indexOf(0) === -1;
            triggerHaptic(complete ? "OBJECTIVE_DONE" : "CONFIRM_TICK");
          }
        } else {
          g.elevationDeg = g.elevationDeg >= 30 ? 0 : g.elevationDeg + 15;
          triggerHaptic("NAV_DETENT");
        }
      } else if (sceneId === "vision-snap") {
        const v = state.vision;
        if (v.phase === "ready" || (v.phase === "result" && v.focus === 0)) {
          v.phase = "capturing";
          v.savedToast = false;
          triggerHaptic("CONFIRM_TICK");
          renderScene();
          setTimeout(() => {
            v.phase = "result";
            v.presetIndex = 0;
            v.savedToast = true;
            triggerHaptic("OBJECTIVE_DONE");
            renderScene();
          }, 650);
          return;
        } else if (v.phase === "result" && v.focus === 1) {
          v.presetIndex = (v.presetIndex + 1) % v.presets.length;
          v.savedToast = false;
          triggerHaptic("NAV_DETENT");
        }
      } else if (sceneId === "mnesis-bee") {
        const b = state.bee;
        if (b.focus === 0) {
          b.archivedNote = "Archived · Ephemeral buffer cleared.";
          triggerHaptic("CONFIRM_TICK");
          renderScene();
          setTimeout(() => {
            b.archivedNote = "";
            b.cardIndex = (b.cardIndex + 1) % b.cards.length;
            triggerHaptic("PASSIVE_WHISPER");
            renderScene();
          }, 950);
          return;
        } else {
          b.archivedNote = "";
          b.cardIndex = (b.cardIndex + 1) % b.cards.length;
          triggerHaptic("PASSIVE_WHISPER");
        }
      } else if (sceneId === "stage-midi") {
        const s = state.stage;
        if (s.focus === 0) {
          toggleStageBeat(!s.syncActive);
          triggerHaptic("CONFIRM_TICK");
        } else {
          s.cueIndex = (s.cueIndex + 1) % s.cues.length;
          s.beat = (s.beat + 1) % 4;
          triggerHaptic("NAV_DETENT");
        }
      }
      renderScene();
    }
  }

  function toggleStageBeat(enable) {
    state.stage.syncActive = enable;
    clearInterval(stageBeatTimer);
    if (enable) {
      const intervalMs = Math.round(60000 / state.stage.bpm);
      stageBeatTimer = setInterval(() => {
        if (SCENE_META[state.sceneIndex].id !== "stage-midi") return;
        state.stage.beat = (state.stage.beat + 1) % 4;
        renderScene();
      }, intervalMs);
    }
  }

  function setBackground(bgKey) {
    if (!BACKGROUNDS[bgKey]) return;
    state.bgKey = bgKey;
    els.opticalBg.innerHTML = BACKGROUNDS[bgKey].svg;
    els.lensViewport.classList.toggle("is-pure-black", BACKGROUNDS[bgKey].pure);
    syncUiControls();
  }

  function syncUiControls() {
    if (els.bgSwitcher) {
      els.bgSwitcher.querySelectorAll(".bg-btn").forEach((btn) => {
        btn.classList.toggle("is-active", btn.dataset.bg === state.bgKey);
      });
    }
    if (els.sceneList) {
      els.sceneList.querySelectorAll(".scene-btn").forEach((btn, idx) => {
        btn.classList.toggle("is-active", idx === state.sceneIndex);
      });
    }
    if (els.safeMarginOverlay) {
      els.safeMarginOverlay.classList.toggle("is-visible", state.showSafeMargin);
    }
    if (els.phiGridOverlay) {
      els.phiGridOverlay.classList.toggle("is-visible", state.showPhiGrid);
    }
    if (els.btnToggleMargin) {
      els.btnToggleMargin.classList.toggle("is-on", state.showSafeMargin);
      els.btnToggleMargin.textContent = state.showSafeMargin ? "ON" : "OFF";
    }
    if (els.btnTogglePhi) {
      els.btnTogglePhi.classList.toggle("is-on", state.showPhiGrid);
      els.btnTogglePhi.textContent = state.showPhiGrid ? "ON" : "OFF";
    }
    if (els.btnToggleRedline) {
      els.btnToggleRedline.classList.toggle("is-on", state.showWordRedline);
      els.btnToggleRedline.textContent = state.showWordRedline ? "ON" : "OFF";
      const meter = document.getElementById("redline-meter");
      if (meter) meter.style.display = state.showWordRedline ? "grid" : "none";
    }
    if (els.btnGlassesMode) {
      els.btnGlassesMode.classList.toggle("is-active", state.glassesMode);
    }
    document.body.classList.toggle("glasses-mode", state.glassesMode);
  }

  function updateGlassesScale() {
    if (!els.lensViewport) return;
    const scale = Math.min(window.innerWidth / 600, window.innerHeight / 600, 1);
    els.lensViewport.style.setProperty("--glasses-scale", scale.toFixed(4));
  }

  function flashDpadButton(action) {
    const btn = document.querySelector(`.dpad-btn[data-action="${action}"]`);
    if (!btn) return;
    btn.classList.add("is-pressed");
    setTimeout(() => btn.classList.remove("is-pressed"), 140);
  }

  function bindEvents() {
    // Background buttons
    if (els.bgSwitcher) {
      els.bgSwitcher.addEventListener("click", (e) => {
        const btn = e.target.closest(".bg-btn");
        if (btn) setBackground(btn.dataset.bg);
      });
    }

    // Scene buttons
    if (els.sceneList) {
      els.sceneList.addEventListener("click", (e) => {
        const btn = e.target.closest(".scene-btn");
        if (!btn) return;
        state.sceneIndex = Number(btn.dataset.sceneIdx);
        triggerHaptic("NAV_DETENT");
        syncUiControls();
        renderScene();
      });
    }

    // Virtual Neural Band D-Pad
    document.querySelectorAll(".dpad-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.action;
        flashDpadButton(act);
        handleAction(act);
      });
    });

    // Inspector switches
    if (els.btnToggleMargin) {
      els.btnToggleMargin.addEventListener("click", () => {
        state.showSafeMargin = !state.showSafeMargin;
        syncUiControls();
      });
    }
    if (els.btnTogglePhi) {
      els.btnTogglePhi.addEventListener("click", () => {
        state.showPhiGrid = !state.showPhiGrid;
        syncUiControls();
      });
    }
    if (els.btnToggleRedline) {
      els.btnToggleRedline.addEventListener("click", () => {
        state.showWordRedline = !state.showWordRedline;
        syncUiControls();
      });
    }
    if (els.btnGlassesMode) {
      els.btnGlassesMode.addEventListener("click", () => {
        state.glassesMode = !state.glassesMode;
        syncUiControls();
      });
    }

    // Keyboard Neural Band bindings
    window.addEventListener("keydown", (e) => {
      const keyMap = {
        ArrowUp: "up",
        ArrowDown: "down",
        ArrowLeft: "left",
        ArrowRight: "right",
        Enter: "enter",
        " ": "enter",
        Escape: "back",
        Backspace: "back",
      };
      const act = keyMap[e.key];
      if (!act) return;
      if (e.key === "Escape" && state.glassesMode) {
        state.glassesMode = false;
        syncUiControls();
        return;
      }
      e.preventDefault();
      flashDpadButton(act);
      handleAction(act);
    });

    window.addEventListener("resize", updateGlassesScale);
  }

  function init() {
    cacheElements();
    const params = new URLSearchParams(window.location.search);
    if (params.get("mode") === "glasses") {
      state.glassesMode = true;
    }
    const reqScene = params.get("scene");
    if (reqScene) {
      const idx = SCENE_META.findIndex((s) => s.id === reqScene);
      if (idx !== -1) state.sceneIndex = idx;
    }

    setBackground(state.bgKey);
    syncUiControls();
    renderScene();
    updateGlassesScale();
    bindEvents();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
