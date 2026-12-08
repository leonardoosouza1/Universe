/* Long-track view (visor-junto): a 5 km lap in a 960 m world. Adds, on top of the player:
   - a follow camera on the selected car (about 150 m across, smoothed) and a track tour;
   - a whole-lap minimap with every car and the camera's window, always visible;
   - kerbs coloured by piece type, piece labels, holes outlined, surprise boxes while active;
   - an inspector section naming the piece the selected car is on, and the honest-car signals.
   Everything drawn comes from the recording: the centre line rebuilt and checked by
   replay_view, the run's piece table, its hole cells and its obstacles.jsonl. */
(function (root) {
  "use strict";
  const V = root.REPLAY_TRACKVIEW, R = root.__UNIVERSE_REPLAY__, T = root.TRACKVIEW_TEXT, M = root.UniverseReplayModel;
  if (!V || !R || !T || !M) return;
  const data = R.data, meta = data.meta, track = data.track, n = track.length;
  if (n < 3) return;
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const fmt = (v, d = 0) => (Number.isFinite(v) ? v.toFixed(d).replace(".", ",") : "—");
  const W = Number.isFinite(meta.track_width) ? meta.track_width : 18;
  const hz = meta.tick_rate || 64;
  const tick = () => data.ticks[R.state.index] ?? 0;

  // ── geometry of the centre line ──
  const arc = new Float64Array(n);
  for (let i = 1; i < n; i++) arc[i] = arc[i - 1] + Math.hypot(track[i][0] - track[i - 1][0], track[i][1] - track[i - 1][1]);
  const lap = arc[n - 1];
  const normal = track.map((_, i) => {
    const a = track[Math.max(0, i - 1)], b = track[Math.min(n - 1, i + 1)];
    const tx = b[0] - a[0], ty = b[1] - a[1], l = Math.hypot(tx, ty) || 1;
    return [-ty / l, tx / l];
  });
  const edge = (side) => track.map((p, i) => [p[0] + normal[i][0] * side * W / 2, p[1] + normal[i][1] * side * W / 2]);
  const leftEdge = edge(1), rightEdge = edge(-1);
  function nearestWp(x, y) {
    let best = 0, bestD = Infinity;
    for (let i = 0; i < n; i++) { const dx = track[i][0] - x, dy = track[i][1] - y, d = dx * dx + dy * dy; if (d < bestD) { bestD = d; best = i; } }
    return { i: best, d: Math.sqrt(bestD) };
  }

  // ── pieces ──
  const table = meta.piece_table && typeof meta.piece_table === "object" ? meta.piece_table : V.pieces;
  const kindOf = (k) => T.kind[k] || T.kindUnknown(k);
  const pieces = (Array.isArray(table?.intervals) ? table.intervals : [])
    .filter((iv) => Number.isInteger(iv.first_wp) && Number.isInteger(iv.last_wp) && iv.first_wp <= iv.last_wp && iv.last_wp < n)
    .map((iv) => {
      let net = 0, total = 0, rmin = Infinity;
      for (let i = iv.first_wp + 1; i < iv.last_wp; i++) {
        const a = track[i - 1], b = track[i], c = track[i + 1];
        const h1 = Math.atan2(b[1] - a[1], b[0] - a[0]), h2 = Math.atan2(c[1] - b[1], c[0] - b[0]);
        let d = h2 - h1; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI;
        net += d; total += Math.abs(d);
        const ab = Math.hypot(b[0] - a[0], b[1] - a[1]), bc = Math.hypot(c[0] - b[0], c[1] - b[1]), ca = Math.hypot(a[0] - c[0], a[1] - c[1]);
        const cross = Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
        if (ab > 0.5 && bc > 0.5 && cross > 1e-6) rmin = Math.min(rmin, ab * bc * ca / (2 * cross));
      }
      const [name, colour] = kindOf(iv.kind);
      const netDeg = net * 180 / Math.PI, totalDeg = total * 180 / Math.PI;
      const shape = Math.abs(netDeg) >= 20 ? T.turn(Math.round(Math.abs(netDeg)), netDeg > 0)
        : totalDeg >= 20 ? T.wiggle(Math.round(totalDeg)) : T.straight;
      return { ...iv, name, colour, netDeg, totalDeg, rmin, shape,
        line: totalDeg >= 10 && Number.isFinite(rmin) ? `${shape} · ${T.radius(Math.round(rmin))}` : shape };
    });
  const numbered = pieces.filter((p) => p.kind !== "CONN");
  numbered.forEach((p, k) => { p.number = k + 1; });
  function pieceAt(wp) {
    let lo = 0, hi = pieces.length - 1, found = -1;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (pieces[mid].first_wp <= wp) { found = mid; lo = mid + 1; } else hi = mid - 1; }
    return found;
  }
  /** Metres from the start line at waypoint `wp` (the piece table's own coordinates). */
  function metresAt(wp, k) {
    const p = pieces[k]; if (!p || !Number.isFinite(p.start_m)) return arc[wp];
    const span = arc[p.last_wp] - arc[p.first_wp];
    return p.start_m + (span > 0 ? (arc[wp] - arc[p.first_wp]) / span : 0) * (p.end_m - p.start_m);
  }

  // ── holes (recorded cells), grouped into holes for labels and distance ahead ──
  const terrain = meta.terrain, cell = terrain?.cell_size_m;
  const holeCells = Array.isArray(terrain?.hole_cells) && Number.isFinite(cell) ? terrain.hole_cells : [];
  const holes = [];
  {
    const seen = new Set(), key = (x, z) => `${x},${z}`, cells = new Set(holeCells.map(([x, z]) => key(x, z)));
    for (const [x0, z0] of holeCells) {
      if (seen.has(key(x0, z0))) continue;
      const stack = [[x0, z0]], members = []; seen.add(key(x0, z0));
      while (stack.length) {
        const [x, z] = stack.pop(); members.push([x, z]);
        for (let dx = -1; dx <= 1; dx++) for (let dz = -1; dz <= 1; dz++) {
          const k = key(x + dx, z + dz); if (cells.has(k) && !seen.has(k)) { seen.add(k); stack.push([x + dx, z + dz]); }
        }
      }
      const cx = members.reduce((s, m) => s + m[0], 0) / members.length * cell, cz = members.reduce((s, m) => s + m[1], 0) / members.length * cell;
      const near = nearestWp(cx, cz);
      holes.push({ x: cx, y: cz, cells: members.length, wp: near.i, at: arc[near.i] });
    }
    holes.sort((a, b) => a.at - b.at);
  }

  // ── boxes of this generation (obstacles.jsonl) ──
  const boxes = (V.boxes || []).map(([car, j, x0, z0, x1, z1, appear, end, hit, outcome]) => ({ car, j, x0, z0, x1, z1, appear, end, hit, outcome }));

  // ── DOM: overlay, minimap, chip, tools ──
  document.body.classList.add("tv-on");
  const stage = $("scene-stage"), scene = $("scene");
  const overlay = el("canvas", "tv-overlay"); overlay.id = "tv-overlay"; scene.after(overlay);
  const mini = el("canvas", "tv-minimap"); mini.id = "tv-minimap"; mini.title = T.minimapTitle;
  stage.append(mini);
  const chip = el("div", "tv-chip"); chip.id = "tv-chip"; stage.append(chip);
  const tools = $("focus-being")?.parentElement;
  const followButton = el("button", "tool-button", T.follow); followButton.type = "button"; followButton.id = "tv-follow";
  const tourButton = el("button", "tool-button", T.tour); tourButton.type = "button"; tourButton.id = "tv-tour";
  if ($("focus-being")) $("focus-being").hidden = true; // replaced by the 150 m follow camera
  if (tools) { $("fit-track").after(followButton, tourButton); $("fit-track").textContent = T.fit; }

  // ── camera ──
  const cam = { mode: "follow", cx: null, cy: null, span: 150, tourM: 0, last: performance.now(), userScale: null };
  function setMode(mode) {
    cam.mode = mode; cam.cx = null;
    followButton.setAttribute("aria-pressed", String(mode === "follow"));
    tourButton.setAttribute("aria-pressed", String(mode === "tour"));
    if (mode === "free") return;
    R.state.following = false;
  }
  followButton.addEventListener("click", () => setMode(cam.mode === "follow" ? "free" : "follow"));
  tourButton.addEventListener("click", () => { if (cam.mode !== "tour") { const f = selectedFrame(); cam.tourM = f ? arc[nearestWp(f.x, f.y).i] : 0; } cam.paused = false; setMode(cam.mode === "tour" ? "free" : "tour"); });
  $("fit-track").addEventListener("click", () => setMode("free"));
  scene.addEventListener("dblclick", () => setMode("free"));
  scene.addEventListener("pointerdown", () => { if (cam.mode !== "free") setMode("free"); });
  scene.addEventListener("wheel", () => { cam.userScale = R.state.camera?.scale ?? null; }, { passive: true });
  function selectedFrame() { const b = data.beings[R.state.selected]; return b ? M.frameAtOrBefore(b, tick()) : null; }
  function pointAtArc(m) {
    m = ((m % lap) + lap) % lap;
    let lo = 0, hi = n - 1; while (lo < hi - 1) { const mid = (lo + hi) >> 1; if (arc[mid] <= m) lo = mid; else hi = mid; }
    const t = arc[hi] > arc[lo] ? (m - arc[lo]) / (arc[hi] - arc[lo]) : 0;
    return { x: track[lo][0] + (track[hi][0] - track[lo][0]) * t, y: track[lo][1] + (track[hi][1] - track[lo][1]) * t, wp: lo };
  }
  function updateCamera(now) {
    const dt = Math.min(0.25, (now - cam.last) / 1000); cam.last = now;
    if (cam.mode === "free") return false;
    let target;
    if (cam.mode === "tour") {
      if (!cam.paused) cam.tourM += 80 * dt * Number($("playback-speed")?.value || 1);
      target = pointAtArc(cam.tourM);
    } else {
      const f = selectedFrame(); if (!f || !M.finite(f.x) || !M.finite(f.y)) return false;
      target = { x: f.x, y: f.y };
    }
    const rect = scene.getBoundingClientRect(); if (rect.width < 2) return false;
    const scale = cam.userScale || Math.min(rect.width, rect.height) / cam.span;
    if (cam.cx === null || Math.hypot(target.x - cam.cx, target.y - cam.cy) > 200) { cam.cx = target.x; cam.cy = target.y; }
    else { const k = 1 - Math.exp(-dt / 0.18); cam.cx += (target.x - cam.cx) * k; cam.cy += (target.y - cam.cy) * k; }
    const camera = R.state.camera || (R.state.camera = { x: 0, y: 0, scale });
    const x = rect.width / 2 - cam.cx * scale, y = rect.height / 2 + cam.cy * scale;
    if (Math.abs(camera.x - x) < 0.01 && Math.abs(camera.y - y) < 0.01 && camera.scale === scale) return false;
    camera.x = x; camera.y = y; camera.scale = scale; return true;
  }

  // ── drawing on the main scene ──
  function polyline(ctx, camera, pts, a, b) {
    ctx.beginPath();
    for (let i = a; i <= b; i++) { const p = M.project(camera, pts[i][0], pts[i][1]); if (i === a) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y); }
  }
  function label(ctx, text, x, y, colour, size) {
    ctx.font = `700 ${size}px system-ui, sans-serif`; const w = ctx.measureText(text).width;
    ctx.fillStyle = "rgba(6,10,14,0.86)"; ctx.fillRect(x - 5, y - size * 0.75, w + 10, size * 1.5);
    ctx.strokeStyle = colour; ctx.lineWidth = 1.5; ctx.strokeRect(x - 5, y - size * 0.75, w + 10, size * 1.5);
    ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.fillText(text, x, y);
  }
  let drawnHoleCells = 0;
  function drawOverlay() {
    const rect = scene.getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * ratio)), h = Math.max(1, Math.round(rect.height * ratio));
    if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
    const ctx = overlay.getContext("2d"); ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, rect.width, rect.height);
    const camera = R.state.camera; if (!camera) return;
    const s = camera.scale, inView = (x, y, pad) => { const p = M.project(camera, x, y); return p.x > -pad && p.y > -pad && p.x < rect.width + pad && p.y < rect.height + pad; };
    // kerbs: both road edges coloured by the piece they belong to
    ctx.lineJoin = "round"; ctx.lineCap = "butt";
    const kerb = Math.max(2, Math.min(9, 1.1 * s));
    for (const p of pieces) {
      if (p.kind === "CONN") continue;
      ctx.strokeStyle = p.colour; ctx.lineWidth = kerb;
      polyline(ctx, camera, leftEdge, p.first_wp, p.last_wp); ctx.stroke();
      polyline(ctx, camera, rightEdge, p.first_wp, p.last_wp); ctx.stroke();
    }
    // holes: bright outline on every recorded cell
    drawnHoleCells = 0;
    ctx.strokeStyle = "#ff1744"; ctx.lineWidth = Math.max(1.5, Math.min(3, s * 0.25));
    for (const [x, z] of holeCells) {
      const a = M.project(camera, (x - 0.5) * cell, (z + 0.5) * cell), side = cell * s;
      ctx.strokeRect(a.x, a.y, side, side); drawnHoleCells++;
    }
    if (s >= 2.5) for (const hl of holes) if (inView(hl.x, hl.y, 40)) { const p = M.project(camera, hl.x, hl.y); label(ctx, T.hole, p.x + cell * s * 0.9 + 6, p.y, "#ff1744", 13); }
    // surprise boxes of the selected car while they are on the road
    const t = tick(), sel = R.state.selected;
    for (const b of boxes) {
      if (b.car !== sel || t < b.appear || t > b.end) continue;
      const a = M.project(camera, b.x0, b.z1), c = M.project(camera, b.x1, b.z0);
      const hit = b.hit >= 0 && t >= b.hit;
      ctx.fillStyle = hit ? "rgba(255,82,82,0.55)" : "rgba(255,171,64,0.6)"; ctx.fillRect(a.x, a.y, c.x - a.x, c.y - a.y);
      ctx.strokeStyle = "#ffd180"; ctx.lineWidth = 2; ctx.strokeRect(a.x, a.y, c.x - a.x, c.y - a.y);
      if (s >= 1.5) label(ctx, hit ? T.boxHit : T.box, c.x + 6, (a.y + c.y) / 2, "#ffab40", 13);
    }
    // piece labels: full names when close, numbers when the whole lap is shown
    for (const p of numbered) {
      const mid = Math.floor((p.first_wp + p.last_wp) / 2), q = track[mid], nn = normal[mid];
      const off = W / 2 + 4 / Math.max(s, 0.2);
      const x = q[0] + nn[0] * off, y = q[1] + nn[1] * off;
      if (!inView(x, y, 60)) continue;
      const pt = M.project(camera, x, y);
      if (s >= 2) label(ctx, `${p.number}. ${p.name}`, pt.x, pt.y, p.colour, 13);
      else if (s >= 0.6) { ctx.font = "700 10px system-ui, sans-serif"; ctx.fillStyle = p.colour; ctx.textBaseline = "middle"; ctx.fillText(String(p.number), pt.x, pt.y); }
    }
    // start line
    const st = M.project(camera, track[0][0], track[0][1]);
    ctx.fillStyle = "#00e676"; ctx.beginPath(); ctx.arc(st.x, st.y, 5, 0, Math.PI * 2); ctx.fill();
  }

  // ── minimap ──
  const bounds = M.sceneBounds(data);
  let miniStatic = null, miniCam = null, miniSize = 0;
  function miniLayout() {
    const rect = mini.getBoundingClientRect(), ratio = Math.min(devicePixelRatio || 1, 2), size = Math.max(1, Math.round(rect.width * ratio));
    if (size === miniSize && miniStatic) return;
    miniSize = size; mini.width = size; mini.height = size;
    miniCam = M.fitCamera(bounds, rect.width, rect.width, 12);
    miniStatic = document.createElement("canvas"); miniStatic.width = size; miniStatic.height = size;
    const ctx = miniStatic.getContext("2d"); ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    ctx.strokeStyle = "#2c3a40"; ctx.lineWidth = Math.max(3, W * miniCam.scale); polyline(ctx, miniCam, track, 0, n - 1); ctx.stroke();
    for (const p of pieces) { ctx.strokeStyle = p.kind === "CONN" ? "#5d7380" : p.colour; ctx.lineWidth = 2.4; polyline(ctx, miniCam, track, p.first_wp, p.last_wp); ctx.stroke(); }
    if (!pieces.length) { ctx.strokeStyle = "#8fa3ad"; ctx.lineWidth = 2; polyline(ctx, miniCam, track, 0, n - 1); ctx.stroke(); }
    ctx.fillStyle = "#ff1744";
    for (const hl of holes) { const p = M.project(miniCam, hl.x, hl.y); ctx.fillRect(p.x - 2.5, p.y - 2.5, 5, 5); }
    const st = M.project(miniCam, track[0][0], track[0][1]); ctx.fillStyle = "#00e676"; ctx.beginPath(); ctx.arc(st.x, st.y, 4, 0, Math.PI * 2); ctx.fill();
  }
  function drawMini() {
    miniLayout(); const rect = mini.getBoundingClientRect(), ratio = mini.width / Math.max(1, rect.width);
    const ctx = mini.getContext("2d"); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, mini.width, mini.height); ctx.drawImage(miniStatic, 0, 0);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = "#c9d7e6"; ctx.font = "600 11px system-ui, sans-serif"; ctx.textBaseline = "top"; ctx.fillText(T.minimapTitle, 8, 6);
    // the main camera's window
    const camera = R.state.camera, srect = scene.getBoundingClientRect();
    if (camera) {
      const x0 = (0 - camera.x) / camera.scale, x1 = (srect.width - camera.x) / camera.scale, y0 = (camera.y - 0) / camera.scale, y1 = (camera.y - srect.height) / camera.scale;
      const a = M.project(miniCam, x0, y0), b = M.project(miniCam, x1, y1);
      ctx.strokeStyle = "#ffffffcc"; ctx.lineWidth = 1.5; ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
    }
    data.beings.forEach((being, i) => {
      const f = M.frameAtOrBefore(being, tick()); if (!f || !M.finite(f.x)) return;
      const p = M.project(miniCam, f.x, f.y), selected = i === R.state.selected;
      ctx.fillStyle = M.COLORS[i % M.COLORS.length]; ctx.beginPath(); ctx.arc(p.x, p.y, selected ? 5 : 3, 0, Math.PI * 2); ctx.fill();
      if (selected) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(p.x, p.y, 9, 0, Math.PI * 2); ctx.stroke(); }
    });
    if (cam.mode === "tour") { const p = M.project(miniCam, pointAtArc(cam.tourM).x, pointAtArc(cam.tourM).y); ctx.strokeStyle = "#ffee58"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(p.x, p.y, 7, 0, Math.PI * 2); ctx.stroke(); }
  }
  mini.addEventListener("click", (e) => {
    const rect = mini.getBoundingClientRect(), x = (e.clientX - rect.left - miniCam.x) / miniCam.scale, y = (miniCam.y - (e.clientY - rect.top)) / miniCam.scale;
    cam.tourM = arc[nearestWp(x, y).i]; cam.paused = true; setMode("tour");
  });

  // ── inspector sections ──
  const inspector = $("inspector"), head = inspector?.querySelector(".inspector-head");
  const section = el("section", "tv-section"); section.id = "tv-track";
  section.append(el("h2", null, T.sectionTitle));
  const pieceRow = el("div", "tv-piece"), swatch = el("i", "tv-swatch"), pieceName = el("span", "tv-piece-name"); pieceRow.append(swatch, pieceName);
  const pieceShape = el("p", "tv-line"), pieceWhere = el("p", "tv-line dim"), pieceNext = el("p", "tv-line"), holeNext = el("p", "tv-line");
  const kmText = Number.isFinite(table?.lap_m) ? table.lap_m / 1000 : lap / 1000;
  const summary = el("p", "tv-line dim", T.summary(fmt(kmText, 2), fmt(W, 0), numbered.length, holeCells.length, Number.isFinite(meta.hole_density) ? fmt(meta.hole_density, 1) : null));
  const counts = el("div", "tv-counts");
  const byKind = new Map(); for (const p of numbered) byKind.set(p.kind, (byKind.get(p.kind) || 0) + 1);
  for (const [k, c] of [...byKind].sort((a, b) => b[1] - a[1])) { const s = el("span"), sw = el("i"); sw.style.background = kindOf(k)[1]; s.append(sw, document.createTextNode(`${c} ${kindOf(k)[0]}`)); counts.append(s); }
  const checkBad = /^(NOT VERIFIED|DIFFERS FROM THE RECORDING)/.test(V.check || "");
  const check = el("p", "tv-check" + (checkBad ? " bad" : ""), checkBad ? T.checkBad(V.check) : T.check(V.check || "—"));
  const boxLine = el("p", "tv-line dim", V.boxes ? (boxes.length ? T.boxes(boxes.length, new Set(boxes.map((b) => b.car)).size) : T.noBoxes) : "");
  const onLabel = el("p", "tv-line dim", T.onPiece);
  section.append(onLabel, pieceRow, pieceShape, pieceWhere, pieceNext, holeNext, summary, counts, boxLine, check);
  if (!pieces.length) section.append(el("p", "tv-line warn", T.noPieces));
  if (head) head.after(section); else inspector?.prepend(section);

  // honest car: shown when the run had any of its switches (recorded) or an actuator stage
  const O = root.REPLAY_OBSERVATION, C = root.ObservationCodec;
  const hc = meta.honest_car || null;
  const obsHonest = !!O?.rows?.some((r) => r.trace?.actuator);
  const honestOn = !!hc || obsHonest;
  const honest = el("section", "tv-section"); honest.id = "tv-honest";
  const hgrid = el("div", "tv-grid");
  const meterRow = (label) => { const l = el("span", null, label), m = el("div", "tv-meter"), i = el("i"), o = el("output"); m.append(i); hgrid.append(l, m, o); return { i, o }; };
  const lifeRow = meterRow(hc?.no_life_regen ? T.lifeNoRegen : T.life), fuelRow = meterRow(T.fuel);
  const damageRow = meterRow(T.damage), strainRow = meterRow(T.strain);
  const pedalFlag = el("span", "tv-flag"), askedLines = el("div");
  const honestNote = el("p", "tv-line dim", "");
  honest.append(el("h2", null, T.honestTitle), hgrid, el("p", "tv-line dim", T.pedals), pedalFlag, askedLines, honestNote);
  if (hc) honest.append(el("p", "tv-line dim", T.rates(fmt(hc.throttle_rate_per_s, 2), fmt(hc.steer_rate_per_s, 2), fmt(hc.brake_rate_per_s, 2))));
  if (honestOn) section.after(honest);
  let bytes = null;
  const strainIndex = O?.channels?.findIndex((c) => c.i === 74 && /esforço/.test(c.name)) ?? -1;
  function setMeter(row, v) { row.i.style.width = Number.isFinite(v) ? `${Math.max(0, Math.min(1, v)) * 100}%` : "0"; row.o.textContent = Number.isFinite(v) ? `${Math.round(v * 100)}%` : T.notRecorded; }

  // ── per-frame updates ──
  let lastKey = "";
  function updatePanel() {
    const f = selectedFrame(), t = tick(), key = `${R.state.selected}|${t}|${cam.mode}|${Math.round(cam.tourM)}`;
    if (key === lastKey) return; lastKey = key;
    let wp = null, offD = 0;
    if (cam.mode === "tour") wp = pointAtArc(cam.tourM).wp;
    else if (f && M.finite(f.x)) { const nw = nearestWp(f.x, f.y); wp = nw.i; offD = nw.d; }
    const k = wp === null ? -1 : pieceAt(wp), p = pieces[k];
    onLabel.textContent = cam.mode === "tour" ? T.onTour : T.onPiece;
    if (p) {
      swatch.style.background = p.colour; pieceName.textContent = p.name; pieceShape.textContent = p.line;
      pieceWhere.textContent = T.pieceOf(p.number || "—", numbered.length, fmt(p.start_m, 0), fmt(p.end_m, 0)) + (offD > W / 2 + 2 ? ` · ${T.offTrack(fmt(offD, 0))}` : "");
      const here = metresAt(wp, k), next = pieces.slice(k + 1).find((q) => q.kind !== "CONN") || numbered[0];
      pieceNext.textContent = next ? T.nextPiece(next.name, fmt(((next.start_m - here) % (table?.lap_m || lap) + (table?.lap_m || lap)) % (table?.lap_m || lap), 0)) : "";
      chip.innerHTML = ""; chip.style.borderColor = p.colour;
      chip.append(document.createTextNode(cam.mode === "tour" ? T.tourChip(p.name, fmt(here, 0)) : T.carChip(M.beingLabel(data.beings[R.state.selected], R.state.selected), p.name)), el("small", null, p.line));
    } else {
      pieceName.textContent = wp === null ? T.noFrame : "—"; pieceShape.textContent = ""; pieceWhere.textContent = ""; pieceNext.textContent = "";
      chip.textContent = wp === null ? T.noFrame : "";
    }
    chip.hidden = !chip.textContent;
    if (wp !== null && holes.length) {
      const here = arc[wp]; let best = Infinity;
      for (const hl of holes) { const d = ((hl.at - here) % lap + lap) % lap; if (d < best) best = d; }
      holeNext.textContent = T.nextHole(fmt(best, 0));
    } else holeNext.textContent = holes.length ? "" : T.noHoleAhead;
    if (!honestOn) return;
    setMeter(lifeRow, f?.life); setMeter(fuelRow, f?.fuel);
    const thr = f?.thr, brk = f?.brk;
    pedalFlag.className = "tv-flag" + (thr > 0 && brk > 0 ? " on" : "");
    pedalFlag.textContent = !f ? T.noFrame : thr > 0 && brk > 0 ? T.bothPedals : thr > 0 ? T.onlyThrottle : brk > 0 ? T.onlyBrake : T.noPedal;
    askedLines.replaceChildren(...[["ithr", "thr"], ["istr", "str"], ["ibrk", "brk"]].map(([a, b], i) => el("p", "tv-line", T.asked(T.askedNames[i], fmt(f?.[a], 2), fmt(f?.[b], 2)))));
    // damage and strain exist only for the observed being (observation.jsonl)
    let dmg = NaN, strain = NaN;
    if (O && String(M.beingId(data.beings[R.state.selected], R.state.selected)) === String(O.being) && C) {
      const s = C.latestIndex(O.rows, t);
      if (s >= 0) {
        dmg = O.rows[s].body.damage;
        if (strainIndex >= 0) { bytes = bytes || C.base64ToBytes(O.blob); strain = C.waveValues(bytes, O.wave, s)[74] / 127; }
      }
    }
    setMeter(damageRow, dmg); setMeter(strainRow, strain);
    honestNote.textContent = O ? T.observedOnly(O.being) : "";
  }
  function loop(now) {
    try {
      if (updateCamera(now)) R.drawScene();
      drawOverlay(); drawMini(); updatePanel();
      section.dataset.drawnHoleCells = String(drawnHoleCells); section.dataset.recordedHoleCells = String(holeCells.length); section.dataset.trackPoints = String(n);
    } catch (error) { console.error(error); }
    requestAnimationFrame(loop);
  }
  // URL hash: car=N selects a car, cam=follow|tour|free, at=METRES places the tour, t=TICK when the visor is absent
  const hash = new URLSearchParams(location.hash.slice(1));
  if (hash.has("car")) R.selectBeing(Number(hash.get("car")));
  if (hash.get("view") === "track") setTimeout(() => R.study?.setView("track"), 0);
  if (hash.has("at")) { cam.tourM = Number(hash.get("at")) || 0; cam.paused = true; }
  if (hash.has("span")) cam.span = Math.max(20, Number(hash.get("span")) || 150);
  setMode(hash.get("cam") || (hash.has("at") ? "tour" : "follow"));
  if (hash.has("t") && !root.__VISOR__) {
    const target = Number(hash.get("t"));
    if (Number.isFinite(target)) setTimeout(() => { if (R.state.playing) $("play").click(); let lo = 0, hi = data.ticks.length - 1, found = 0; while (lo <= hi) { const mid = (lo + hi) >> 1; if (data.ticks[mid] <= target) { found = mid; lo = mid + 1; } else hi = mid - 1; } R.state.index = found; R.render(); }, 0);
  }
  root.__TRACKVIEW__ = { pieces, holes, boxes, cam, setMode, drawnHoleCells: () => drawnHoleCells, track, lap, pieceAt, nearestWp };
  requestAnimationFrame(loop);
})(window);
