/* Pixel theme for the front page, lobby, room panel and loading screen.
   Draws the dithered red velvet behind them (#pixbg; pixel-theme.css hides
   it at the table), with twinkles kept clear of the content, and swaps the
   smooth spades for the front page's pixel one. In the lobby it also lays
   out pixel art around the panel (#pixprops): the edge of a felt table with
   a neon rail, chip stacks, a pair of aces hovering over them and slowly
   rising suits. Runs after app.js and reads its `latest` room state. */
(() => {
  'use strict';

  const S = 4; // CSS px per art pixel
  const rgb = (hex) => { const n = parseInt(hex.slice(1), 16); return (0xff000000 | ((n & 255) << 16) | (n & 0xff00) | (n >> 16)) >>> 0; };
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const dith = (pal, v, x, y) => pal[Math.max(0, Math.min(pal.length - 1, Math.floor(v * (pal.length - 1) + (BAYER[(y & 3) * 4 + (x & 3)] + 0.5) / 16)))];
  const PAL = ['#0a0203', '#120304', '#1b0506', '#250709', '#30090c', '#3d0b10', '#4b0e14'].map(rgb);
  const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;

  const bg = document.createElement('div');
  bg.id = 'pixbg';
  bg.setAttribute('aria-hidden', 'true');
  const canvas = document.createElement('canvas');
  const props = document.createElement('div');
  props.id = 'pixprops';
  const propCanvas = document.createElement('canvas');
  props.append(propCanvas);
  bg.append(canvas, props);
  document.body.prepend(bg);

  const sizeCanvas = (cv, w, h) => {
    cv.width = w;
    cv.height = h;
    cv.style.width = `${w * S}px`;
    cv.style.height = `${h * S}px`;
  };

  /* velvet at quarter resolution: a dark gradient, two soft lights, curtain folds, a vignette */
  function draw() {
    const w = Math.ceil(innerWidth / S);
    const h = Math.ceil(innerHeight / S);
    sizeCanvas(canvas, w, h);
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    const buf = new Uint32Array(img.data.buffer);
    const fold = Math.max(16, Math.round(w / 12));
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const nx = x / w;
        const ny = y / h;
        const p = (x % fold) / fold;
        let f = 0.5 - 0.38 * ny;
        f += 0.32 * Math.max(0, 1 - Math.hypot((nx - 0.2) / 0.55, (ny - 0.22) / 0.5));
        f += 0.26 * Math.max(0, 1 - Math.hypot((nx - 0.82) / 0.5, (ny - 0.68) / 0.5));
        f += 0.12 * (p < 0.5 ? p * 2 : 2 - p * 2) - 0.06;
        f -= 0.3 * Math.max(0, Math.hypot(nx - 0.5, (ny - 0.45) * 1.25) - 0.5);
        buf[y * w + x] = dith(PAL, f, x, y);
      }
    }
    ctx.putImageData(img, 0, 0);
    refresh();
  }

  /* ------------------------------------------------------- lobby art */
  const CARDS = '/static/art/pixel-cards/';
  const FELT = ['#4e0710', '#650a14', '#7d0e19', '#8f1521'].map(rgb);
  const C = {
    dark: rgb('#1c0407'), hi: rgb('#5a1a1f'), rail: rgb('#3a0a0f'), glow: rgb('#a8560f'),
    neon: rgb('#ffd95e'), neon2: rgb('#f2b433'), shade: rgb('#3a050c'), outline: rgb('#1c0407'),
  };
  const CHIPS = {
    red: { m: rgb('#d8262f'), d: rgb('#8e1520'), l: rgb('#ff7a6e'), w: rgb('#fff4dc') },
    black: { m: rgb('#2c2833'), d: rgb('#141018'), l: rgb('#5d5866'), w: rgb('#e9e2d4') },
    gold: { m: rgb('#f2b433'), d: rgb('#a86e12'), l: rgb('#ffe58a'), w: rgb('#fff8e0') },
    blue: { m: rgb('#2f6fd0'), d: rgb('#1b3f80'), l: rgb('#86b6ff'), w: rgb('#fff4dc') },
  };
  // 7x7 suits for the rising sparks: [bitmap, colour]
  const SUITS = {
    s: [['...#...', '..###..', '.#####.', '#######', '#######', '...#...', '..###..'], '#f2b433'],
    h: [['.##.##.', '#######', '#######', '#######', '.#####.', '..###..', '...#...'], '#ff7a6e'],
    d: [['...#...', '..###..', '.#####.', '#######', '.#####.', '..###..', '...#...'], '#ff7a6e'],
    c: [['..###..', '..###..', '#######', '#######', '##.#.##', '...#...', '..###..'], '#f2b433'],
  };
  const suitUrl = {};
  for (const [k, [rows, color]] of Object.entries(SUITS)) {
    let d = '';
    rows.forEach((row, y) => [...row].forEach((c, x) => { if (c === '#') d += `M${x} ${y}h1v1h-1z`; }));
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 7 7" shape-rendering="crispEdges"><path fill="${color}" d="${d}"/></svg>`;
    suitUrl[k] = `url('data:image/svg+xml,${encodeURIComponent(svg)}')`; // no ' in the encoded SVG, so it is safe in a style attribute
  }

  let tableTop = null; // CSS x -> CSS y of the table's rail, while the lobby art is laid out
  let propBoxes = []; // where the art is, so twinkles keep clear

  /* a chip stack (the team's chip style): edge spots on top and sides, 1px outline */
  function chipStack(buf, w, h, s) {
    const pal = CHIPS[s.c];
    const rx = 7;
    const ry = 3.5;
    const t = 3;
    const top = s.base - Math.ceil(2 * ry + s.n * t);
    const cx = s.x + rx;
    const cyT = top + ry;
    const px = new Map();
    for (let y = top; y < s.base; y++) {
      for (let x = s.x; x < s.x + 2 * rx; x++) {
        const u = (x + 0.5 - cx) / rx;
        const py = y + 0.5 - cyT;
        const r = Math.hypot(u, py / ry);
        let c = 0;
        if (r <= 1) {
          const seg = Math.floor((Math.atan2(py / ry, u) / (2 * Math.PI) + 1) * 12) % 2;
          c = r > 0.76 ? (seg ? pal.w : pal.m) : r > 0.5 ? pal.l : pal.m;
        } else if (py > 0) {
          const dd = py - Math.sqrt(1 - u * u) * ry;
          if (dd >= 0 && dd < s.n * t) {
            const i = Math.floor(dd / t);
            if (dd - i * t >= t - 1) c = pal.d;
            else c = Math.floor((Math.asin(u) / Math.PI + 0.5) * 6 + (i & 1) * 0.5) % 2 ? pal.w : Math.abs(u) > 0.75 ? pal.d : pal.m;
          }
        }
        if (c && x >= 0 && y >= 0 && x < w && y < h) px.set(y * w + x, c);
      }
    }
    px.forEach((_, i) => {
      const x = i % w;
      const y = (i - x) / w;
      [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => {
        const X = x + dx;
        const Y = y + dy;
        if (X >= 0 && Y >= 0 && X < w && Y < h && !px.has(Y * w + X)) buf[Y * w + X] = C.outline;
      });
    });
    px.forEach((c, i) => { buf[i] = c; });
    propBoxes.push({ left: s.x * S - 8, right: (s.x + 2 * rx) * S + 8, top: top * S - 8, bottom: s.base * S + 8 });
  }

  function layoutProps() {
    props.querySelectorAll('img, i').forEach((el) => el.remove());
    propBoxes = [];
    tableTop = null;
    const lobby = document.getElementById('lobby');
    if (!lobby || lobby.hidden) return;
    const w = Math.ceil(innerWidth / S);
    const h = Math.ceil(innerHeight / S);
    sizeCanvas(propCanvas, w, h);
    const ctx = propCanvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    const buf = new Uint32Array(img.data.buffer);

    // The edge of a big felt table along the bottom, with the front page's neon rail.
    const cx = w / 2;
    const rx = w * 0.9;
    const ry = Math.max(h * 0.42, 60);
    const cy = h + ry * 0.55;
    const railY = (x) => cy - ry * Math.sqrt(Math.max(0, 1 - ((x + 0.5 - cx) / rx) ** 2));
    for (let y = Math.max(0, Math.floor(cy - ry)); y < h; y++) {
      for (let x = 0; x < w; x++) {
        const q = Math.hypot((x + 0.5 - cx) / rx, (y + 0.5 - cy) / ry);
        if (q > 1) continue;
        const e = (1 - q) * ry; // how far inside the table's edge
        const chk = (x + y) & 1;
        let c;
        if (e < 1) c = C.dark;
        else if (e < 2) c = C.hi;
        else if (e < 3) c = C.rail;
        else if (e < 4) c = chk ? C.glow : C.rail;
        else if (e < 5) c = C.neon;
        else if (e < 6) c = C.neon2;
        else if (e < 7) c = chk ? C.glow : C.rail;
        else if (e < 8) c = C.dark;
        else c = dith(FELT, 0.2 + 0.7 * Math.min(1, (e - 8) / 36) * (1 - 0.6 * Math.abs(x + 0.5 - cx) / rx), x, y);
        buf[y * w + x] = c;
      }
    }
    tableTop = (cssX) => railY(cssX / S) * S;

    // Free space beside the panel (the join panel and the room panel are the same width).
    const panel = lobby.querySelector('.panel:not([hidden])');
    const pr = panel ? panel.getBoundingClientRect() : null;
    const freeL = pr && pr.width ? Math.floor(pr.left / S) - 6 : 0;
    const freeR = pr && pr.width ? w - Math.ceil(pr.right / S) - 6 : 0;
    const cards = [];
    const stacks = [];

    if (freeL >= 40) { // chips on the felt, bottom left
      const x = Math.max(3, Math.round(freeL * 0.3));
      const base = Math.min(h - 3, Math.round(railY(x + 14) + 18));
      stacks.push({ x, base, n: 8, c: 'red' }, { x: x + 15, base: base - 3, n: 5, c: 'black' }, { x: x + 8, base: base + 5, n: 3, c: 'gold' });
    }
    let rightChips = null;
    if (freeR >= 40) { // and bottom right
      const x = w - Math.max(3, Math.round(freeR * 0.3)) - 14;
      const base = Math.min(h - 3, Math.round(railY(x) + 18));
      stacks.push({ x, base, n: 10, c: 'gold' }, { x: x - 15, base: base - 3, n: 6, c: 'blue' }, { x: x - 7, base: base + 5, n: 4, c: 'red' });
      rightChips = { x, top: base - 37 }; // centre of the group, top of the tall gold stack
    }
    // hard dithered shadows under the stacks, then the stacks back to front
    for (const s of stacks) {
      for (let y = s.base - 4; y < s.base + 3; y++) {
        for (let x = s.x - 2; x < s.x + 20; x++) {
          const qx = (x + 0.5 - s.x - 9) / 9;
          const qy = (y + 0.5 - s.base + 1) / 3.5;
          if (x >= 0 && y >= 0 && x < w && y < h && qx * qx + qy * qy <= 1 && buf[y * w + x] && (x + y) & 1) buf[y * w + x] = C.shade;
        }
      }
    }
    stacks.sort((a, b) => a.base - b.base).forEach((s) => chipStack(buf, w, h, s));
    ctx.putImageData(img, 0, 0);

    // A pair of aces hovering over the chips on the right: 4 CSS px per card
    // pixel, or 3 when the band beside a wide panel (the room) is narrower.
    if (rightChips && freeR >= 40) {
      const k = freeR >= 56 ? S : 3;
      const pairW = 47 * k;
      const bandL = (w - freeR) * S + 8;
      const bandR = w * S - 8;
      if (bandR - bandL >= pairW) {
        const left = Math.round(Math.max(bandL, Math.min(bandR - pairW, rightChips.x * S - pairW / 2)) / 4) * 4;
        const top = Math.round((rightChips.top * S - 48 - 49 * k) / 4) * 4;
        if (top >= 16) {
          cards.push({ n: 'Ah', left, top, k, bob: true, delay: 0.6 });
          cards.push({ n: 'Ad', left: left + 14 * k, top: top + 4 * k, k, bob: true, delay: 1 });
        }
      }
    }

    // Suits drifting up the free bands, from the rail toward the top.
    let html = '';
    const bands = [];
    if (freeL >= 30) bands.push([2, freeL - 9]);
    if (freeR >= 30) bands.push([w - freeR + 2, w - 9]);
    if (!RM) {
      for (const [a, b] of bands) {
        for (let i = 0; i < 3; i++) {
          const x = a + Math.floor(Math.random() * Math.max(1, b - a));
          const start = Math.round(railY(x + 3)) - 10;
          const rise = Math.round(start * (0.55 + Math.random() * 0.3));
          const kind = 'shdc'[Math.floor(Math.random() * 4)];
          html += `<i class="pp-suit" style="left:${x * S}px;top:${start * S}px;--img:${suitUrl[kind]};--rise:-${rise * S}px;--n:${rise};`
            + `--t:${(16 + Math.random() * 12).toFixed(1)}s;--dl:-${(Math.random() * 28).toFixed(1)}s"></i>`;
        }
      }
    }
    for (const c of cards) {
      html += `<img class="pp-card${c.bob ? ' bob' : ''}" src="${CARDS}${c.n}.png" alt="" width="33" height="45"`
        + ` style="left:${c.left}px;top:${c.top}px;width:${33 * c.k}px;height:${45 * c.k}px;--o:${c.k}px;--dl:-${c.delay || 0}s">`;
      propBoxes.push({ left: c.left - 12, right: c.left + 33 * c.k + 12, top: c.top - 16, bottom: c.top + 45 * c.k + 12 });
    }
    props.insertAdjacentHTML('beforeend', html);
  }

  /* a few gold pixels that blink, on the 4px grid and never behind content */
  const BUSY = '#lobby:not([hidden]) .brand > *, #lobby:not([hidden]) .panel:not([hidden]), #lobby:not([hidden]) .lobby-error:not([hidden]),'
    + ' #loading:not([hidden]) .loader, #loading:not([hidden]) .loading-text, #chat-widget:not([hidden]),'
    + ' #hero:not([hidden]) .brand > *, #hero:not([hidden]) .copy > *, #hero:not([hidden]) .pwin,'
    + ' #hero:not([hidden]) .menu-row, #hero:not([hidden]) .menu-sub';
  function twinkles() {
    const w = Math.ceil(innerWidth / S);
    const h = Math.ceil(innerHeight / S);
    bg.querySelectorAll(':scope > i').forEach((el) => el.remove());
    const busy = [...document.querySelectorAll(BUSY)].map((el) => el.getBoundingClientRect()).filter((r) => r.width && r.height).concat(propBoxes);
    let html = '';
    for (let i = 0, tries = 0; i < 14 && tries < 400; tries++) {
      const x = ((Math.random() * (w - 4)) | 0) * S + 4;
      const y = ((Math.random() * (h - 4)) | 0) * S + 4;
      if (busy.some((r) => x > r.left - 28 && x < r.right + 28 && y > r.top - 28 && y < r.bottom + 28)) continue;
      if (tableTop && y > tableTop(x) - 12) continue; // not on the table
      html += `<i style="left:${x}px;top:${y}px;--t:${(3 + Math.random() * 5).toFixed(1)}s;--dl:-${(Math.random() * 8).toFixed(1)}s"></i>`;
      i++;
    }
    bg.insertAdjacentHTML('beforeend', html);
  }

  function refresh() {
    layoutProps();
    twinkles();
  }

  draw();
  let resizeTimer;
  addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(draw, 150); });
  // screens and panels come and go (app.js toggles `hidden`): lay the art out again
  let moveTimer;
  const watch = new MutationObserver(() => { clearTimeout(moveTimer); moveTimer = setTimeout(refresh, 120); });
  for (const id of ['hero', 'lobby', 'loading', 'game', 'join-panel', 'room-panel', 'lobby-error', 'chat-widget']) {
    const el = document.getElementById(id);
    if (el) watch.observe(el, { attributes: true, attributeFilter: ['hidden'] });
  }
  if (document.fonts) document.fonts.ready.then(refresh);

  /* --------------------------- room panel: the seats around a pixel table */
  /* app.js still renders its seat list (#room-seats, hidden by the CSS); this
     draws the same seats around a mini table, adds "+ ADD AI" to open seats
     and a remove button to AI players (the add_ai / remove_ai messages in
     engine/room.py), and labels the settings, which move into a sidebar. */
  const roomPanel = document.getElementById('room-panel');
  const seatList = document.getElementById('room-seats');
  if (roomPanel && seatList) {
    const view = document.createElement('div');
    view.className = 'pp-table';
    view.innerHTML = '<canvas class="pp-felt" aria-hidden="true"></canvas><span class="pp-felt-label" aria-hidden="true"></span><ul class="pp-seats" aria-label="Seats at the table"></ul>';
    seatList.after(view);
    const felt = view.querySelector('.pp-felt');
    const feltLabel = view.querySelector('.pp-felt-label');
    const seats = view.querySelector('.pp-seats');

    const settings = roomPanel.querySelector('.room-settings');
    const field = (el, text, cls) => {
      if (!el) return;
      const box = document.createElement('div');
      box.className = `pp-field ${cls}`;
      const label = document.createElement('span');
      label.className = 'label';
      label.textContent = text;
      el.before(box);
      box.append(label, el);
    };
    field(settings.querySelector('.seg:not(#difficulty-seg)'), 'Opponents', 'pp-mode');
    field(document.getElementById('difficulty-seg'), 'AI difficulty', 'pp-diff');

    // a pill-shaped felt with the front page's neon rail, at 4 CSS px per art pixel
    const drawFelt = (fw, fh) => {
      sizeCanvas(felt, fw, fh);
      const ctx = felt.getContext('2d');
      const img = ctx.createImageData(fw, fh);
      const buf = new Uint32Array(img.data.buffer);
      const r = (fh - 1) / 2;
      const cxF = fw / 2;
      const hx = Math.max(0, fw / 2 - 0.5 - r);
      for (let y = 0; y < fh; y++) {
        for (let x = 0; x < fw; x++) {
          const d = Math.hypot(Math.max(Math.abs(x + 0.5 - cxF) - hx, 0), y + 0.5 - fh / 2) - r;
          if (d > 0) continue;
          const e = -d;
          const chk = (x + y) & 1;
          let c;
          if (e < 1) c = C.dark;
          else if (e < 2) c = chk ? C.glow : C.rail;
          else if (e < 3) c = C.neon;
          else if (e < 4) c = chk ? C.glow : C.rail;
          else if (e < 5) c = C.dark;
          else c = dith(FELT, 0.25 + 0.75 * Math.min(1, (e - 5) / (r * 0.7)), x, y);
          buf[y * fw + x] = c;
        }
      }
      ctx.putImageData(img, 0, 0);
    };

    const esc = (text) => String(text).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    function renderTable() {
      /* global latest, sendMessage (app.js) */
      const state = typeof latest !== 'undefined' ? latest : null;
      if (!state || !state.room || state.room.status !== 'lobby') return;
      const { room, you } = state;
      const W = view.clientWidth;
      const H = view.clientHeight;
      if (!W || !H) return;
      const n = room.seats.length;
      const narrow = W < 420;
      const dense = !narrow && n >= 9 && W < 640; // smaller plates for nine or ten seats on a small table
      const tiny = narrow && n >= 9; // and on a phone
      const roomy = W >= 640 && n <= 8; // bigger plates when the wide room panel has space
      seats.classList.toggle('dense', dense);
      seats.classList.toggle('tiny', tiny);
      seats.classList.toggle('roomy', roomy);
      const plateW = tiny ? 54 : narrow ? 64 : dense ? 74 : roomy ? 100 : 84;
      const plateH = tiny ? 52 : narrow ? 60 : dense ? 62 : roomy ? 82 : 70;
      // Seats go evenly along a rounded rectangle around the felt (an ellipse
      // this flat would bunch them up at the ends): seat 1 at the bottom, clockwise.
      const rx = (W - plateW) / 2 - 2;
      const ry = (H - plateH) / 2 - 2;
      const rr = Math.min(rx, ry); // radius of the rounded ends
      const L = rx - rr; // half the length of the straight sides
      const per = 4 * L + 2 * Math.PI * rr;
      const point = (t) => {
        let d = ((t % per) + per) % per;
        if (d < L) return [W / 2 - d, H / 2 + rr];
        d -= L;
        if (d < Math.PI * rr) { const f = Math.PI / 2 + d / rr; return [W / 2 - L + rr * Math.cos(f), H / 2 + rr * Math.sin(f)]; }
        d -= Math.PI * rr;
        if (d < 2 * L) return [W / 2 - L + d, H / 2 - rr];
        d -= 2 * L;
        if (d < Math.PI * rr) { const f = -Math.PI / 2 + d / rr; return [W / 2 + L + rr * Math.cos(f), H / 2 + rr * Math.sin(f)]; }
        d -= Math.PI * rr;
        return [W / 2 + L - d, H / 2 + rr];
      };
      // The felt is as tall as the seats above and below allow, then only as long
      // as keeps its rounded ends clear of every seat plate (exact box-to-pill distance).
      const gap = 14;
      const spots = Array.from({ length: n }, (_, i) => point((i * per) / n));
      const clearOf = (c, r) => spots.every(([x, y]) => {
        const dx = Math.max(0, x - plateW / 2 - (W / 2 + c), W / 2 - c - (x + plateW / 2));
        const dy = Math.max(0, Math.abs(y - H / 2) - plateH / 2);
        return Math.hypot(dx, dy) >= r + gap;
      });
      let fr = Math.max(14, rr - plateH / 2 - gap);
      let fc = L;
      while (fc > 0 && !clearOf(fc, fr)) fc -= 2;
      while (fr > 14 && !clearOf(Math.max(0, fc), fr)) fr -= 2;
      fc = Math.max(0, fc);
      drawFelt(Math.max(12, Math.floor((2 * (fc + fr)) / S)), Math.max(8, Math.floor((2 * fr) / S)));
      feltLabel.textContent = `${n}-MAX`;
      seats.innerHTML = room.seats.map((m, i) => {
        const [x, y] = spots[i];
        const pos = `--x:${x.toFixed(1)}px;--y:${y.toFixed(1)}px`;
        if (!m) {
          if (you.host) {
            return `<li class="pp-seat open" style="${pos}"><button type="button" class="pp-add" data-seat="${i}" aria-label="Add an AI player to seat ${i + 1}"><b>+</b><span>Add AI</span></button></li>`;
          }
          return `<li class="pp-seat open" style="${pos}"><div class="pp-plate"><span class="pp-name">${room.mode === 'pve' ? 'AI joins' : 'Open'}</span></div></li>`;
        }
        const tag = m.host ? 'Host' : m.kind === 'bot' ? 'AI' : m.away ? 'Away' : m.you ? 'You' : 'Player';
        const remove = m.kind === 'bot' && you.host
          ? `<button type="button" class="pp-x" data-seat="${i}" aria-label="Remove ${esc(m.name)}">&times;</button>` : '';
        return `<li class="pp-seat${m.you ? ' you' : ''}${m.kind === 'bot' ? ' bot' : ''}${m.away ? ' away' : ''}" style="${pos}">`
          + `<div class="pp-plate"><span class="face" data-portrait="${m.portrait || ''}"></span><span class="pp-name">${esc(m.name)}</span><small class="pp-tag">${tag}</small></div>${remove}</li>`;
      }).join('');
    }
    seats.addEventListener('click', (event) => {
      const add = event.target.closest('.pp-add');
      const remove = event.target.closest('.pp-x');
      if (add) sendMessage({ type: 'add_ai', seat: Number(add.dataset.seat) });
      else if (remove) sendMessage({ type: 'remove_ai', seat: Number(remove.dataset.seat) });
    });
    // app.js rebuilds its seat list on every room update: redraw ours from the same state
    new MutationObserver(renderTable).observe(seatList, { childList: true });
    new MutationObserver(() => setTimeout(renderTable, 0)).observe(roomPanel, { attributes: true, attributeFilter: ['hidden'] });
    addEventListener('resize', () => setTimeout(renderTable, 160));
  }

  /* the front page's pixel spade: light where the pixel above or left is empty, dark below or right */
  const SPADE = ['.....#.....', '....###....', '...#####...', '..#######..', '.#########.', '###########', '###########', '.###.#.###.', '.....#.....', '....###....', '..#######..'];
  const at = (x, y) => (SPADE[y] || '')[x] === '#';
  const tone = (x, y) => (!at(x, y - 1) || !at(x - 1, y) ? '#ffe58a' : !at(x, y + 1) || !at(x + 1, y) ? '#a86e12' : '#f2b433');
  let rects = '';
  SPADE.forEach((row, y) => [...row].forEach((c, x) => { if (c === '#') rects += `<rect x="${x}" y="${y}" width="1" height="1" fill="${tone(x, y)}"/>`; }));
  for (const old of document.querySelectorAll('#lobby .crest-spade, #loading .center-spade')) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', old.getAttribute('class'));
    svg.setAttribute('viewBox', '0 0 11 11');
    svg.setAttribute('shape-rendering', 'crispEdges');
    svg.setAttribute('aria-hidden', 'true');
    svg.innerHTML = rects;
    old.replaceWith(svg);
  }
})();
