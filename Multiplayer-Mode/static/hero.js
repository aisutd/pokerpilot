/* Front page (#hero): pixel art drawn at its own low resolution and scaled
   up by whole pixels (image-rendering: pixelated), so nothing is
   anti-aliased. PLAY opens the lobby; Stats and Leaderboard open pixel
   windows filled from /api/leaderboard. Runs after app.js and uses its
   api(), money(), showScreen() and showPanel(). The velvet behind the page
   is pixel-theme.js's #pixbg. */
(() => {
  'use strict';

  const hero = document.getElementById('hero');
  if (!hero) return;

  const $ = (s, r = hero) => r.querySelector(s);
  const $$ = (s, r = hero) => [...r.querySelectorAll(s)];
  const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const visible = () => !hero.hidden;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const hue = (s) => [...s].reduce((a, c) => a + c.charCodeAt(0) * 37, 0) % 360;
  const signed = (cents) => (cents > 0 ? '+' : cents < 0 ? '-' : '') + money(Math.abs(cents)); // app.js
  const count = (n) => Number(n).toLocaleString('en-US');

  /* ---------------- parallax (pointer only, while the page shows) ---------------- */
  let tx = 0, ty = 0, cx = 0, cy = 0;
  if (!RM) {
    addEventListener('pointermove', (e) => {
      if (e.pointerType === 'touch' || !visible()) return;
      tx = e.clientX / innerWidth * 2 - 1; ty = e.clientY / innerHeight * 2 - 1;
    });
    (function drift() {
      if (visible()) {
        const nx = cx + (tx - cx) * 0.07, ny = cy + (ty - cy) * 0.07;
        if (Math.abs(nx - cx) > 0.0005 || Math.abs(ny - cy) > 0.0005) {
          cx = nx; cy = ny;
          hero.style.setProperty('--mx', cx.toFixed(4)); hero.style.setProperty('--my', cy.toFixed(4));
        }
      }
      requestAnimationFrame(drift);
    })();
  }

  /* ---------------- pixel icons ---------------- */
  const POCKETS = [0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36, 11, 30, 8, 23, 10, 5, 24, 16, 33, 1, 20, 14, 31, 9, 22, 18, 29, 7, 28, 12, 35, 3, 26];
  const REDS = new Set([1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36]);

  /* bitmaps: '#' is a filled pixel */
  const PIX = {
    spade: ['.....#.....', '....###....', '...#####...', '..#######..', '.#########.', '###########', '###########', '.###.#.###.', '.....#.....', '....###....', '..#######..'],
    stats: ['.........###', '.........###', '.....###.###', '.....###.###', '.###.###.###', '.###.###.###', '.###.###.###', '.###.###.###', '............', '############'],
    trophy: ['############', '#.########.#', '#.########.#', '##.######.##', '..########..', '...######...', '....####....', '.....##.....', '.....##.....', '....####....', '...######...', '...######...'],
    left: ['....##', '...##.', '..##..', '.##...', '##....', '##....', '.##...', '..##..', '...##.', '....##'],
    close: ['##....##', '###..###', '.######.', '..####..', '..####..', '.######.', '###..###', '##....##'],
    cur: ['#######', '.#####.', '..###..', '...#...'],
  };
  PIX.right = PIX.left.map((r) => [...r].reverse().join(''));
  function pxPath(rows, ch = '#') {
    let d = '';
    rows.forEach((row, y) => {
      for (let x = 0; x < row.length;) {
        if (row[x] !== ch) { x++; continue; }
        let e = x; while (row[e] === ch) e++;
        d += `M${x} ${y}h${e - x}v1h${x - e}z`; x = e;
      }
    });
    return d;
  }
  /* one-colour icon at a whole-number scale (s CSS px per pixel) */
  function pxIcon(rows, s) {
    const w = Math.max(...rows.map((r) => r.length)), h = rows.length;
    return `<svg width="${w * s}" height="${h * s}" viewBox="0 0 ${w} ${h}" shape-rendering="crispEdges" aria-hidden="true"><path fill="currentColor" d="${pxPath(rows)}"/></svg>`;
  }
  /* three-tone version: light where the pixel above or left is empty, dark below or right */
  function pxShaded(rows, pal) {
    const at = (x, y) => (rows[y] || '')[x] === '#';
    const out = rows.map((r, y) => [...r].map((c, x) => (c !== '#' ? '.' : !at(x, y - 1) || !at(x - 1, y) ? 'L' : !at(x, y + 1) || !at(x + 1, y) ? 'D' : 'M')).join(''));
    const w = Math.max(...rows.map((r) => r.length));
    return `<svg viewBox="0 0 ${w} ${rows.length}" shape-rendering="crispEdges" aria-hidden="true">${['M', 'L', 'D'].map((k) => `<path fill="${pal[k]}" d="${pxPath(out, k)}"/>`).join('')}</svg>`;
  }
  $('#pxLogo').innerHTML = pxShaded(PIX.spade, { L: '#ffe58a', M: '#f2b433', D: '#a86e12' });
  $('#pwinIco').innerHTML = pxIcon(PIX.spade, 2);
  $('#prevOpt').innerHTML = pxIcon(PIX.left, 2);
  $('#nextOpt').innerHTML = pxIcon(PIX.right, 2);
  $$('[data-close]').forEach((b) => { b.innerHTML = pxIcon(PIX.close, 2); });

  /* colours as little-endian RGBA words for Uint32Array image buffers */
  const rgb = (hex) => { const n = parseInt(hex.slice(1), 16); return (0xff000000 | ((n & 255) << 16) | (n & 0xff00) | (n >> 16)) >>> 0; };
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  /* ordered dithering: v in 0..1 picks a palette entry, mixing neighbours in a 4x4 Bayer pattern */
  const dith = (pal, v, x, y) => pal[Math.max(0, Math.min(pal.length - 1, Math.floor(v * (pal.length - 1) + (BAYER[(y & 3) * 4 + (x & 3)] + 0.5) / 16)))];
  const C = {
    floor: rgb('#170405'),
    felt: ['#4e0710', '#650a14', '#7d0e19', '#8f1521'].map(rgb), shade: rgb('#3a050c'),
    railDark: rgb('#1c0407'), railHi: rgb('#5a1a1f'), rail: rgb('#3a0a0f'), glow: rgb('#a8560f'), neon: rgb('#ffd95e'), neon2: rgb('#f2b433'),
    rim: rgb('#e6b04a'), rimHi: rgb('#ffe58a'), rimLo: rgb('#a86e12'),
    bowl1: rgb('#5a2410'), bowl2: rgb('#2e0a06'), gring: rgb('#c98a12'), defl: rgb('#ffd95e'), fret: rgb('#c98a12'),
    red: rgb('#b8141c'), redD: rgb('#7c0c12'), blk: rgb('#1d0c0e'), blkD: rgb('#0c0405'), zero: rgb('#f2b433'), zeroD: rgb('#a86e12'),
    cone: ['#7e1219', '#5c0d13', '#3d070b'].map(rgb), spoke: rgb('#e6b04a'), spoke2: rgb('#a86e12'),
    hub: rgb('#f2b433'), hubHi: rgb('#fff3c8'), hubLo: rgb('#7a4f12'),
    side: ['#2a0c06', '#4a1a0c', '#5e2410'].map(rgb), sideTrim: rgb('#c98a12'), sideBot: rgb('#1c0407'),
    ball: rgb('#ffffff'), ballS: rgb('#a9aeb8'), outline: rgb('#1c0407'),
  };
  const CHIPS = {
    red: { m: rgb('#d8262f'), d: rgb('#8e1520'), l: rgb('#ff7a6e'), w: rgb('#fff4dc') },
    black: { m: rgb('#2c2833'), d: rgb('#141018'), l: rgb('#5d5866'), w: rgb('#e9e2d4') },
    gold: { m: rgb('#f2b433'), d: rgb('#a86e12'), l: rgb('#ffe58a'), w: rgb('#fff8e0') },
    blue: { m: rgb('#2f6fd0'), d: rgb('#1b3f80'), l: rgb('#86b6ff'), w: rgb('#fff4dc') },
  };

  /* ---- the felt-table scene: one low-res canvas, redrawn only while the wheel moves ---- */
  const sc = { el: $('#scene'), view: $('#pwinView'), cv: $('#wheelCv'), P: 0, w: 0, h: 0, img: null };
  sc.ctx = sc.cv.getContext('2d');
  function layoutScene() {
    const vw = sc.view.clientWidth, vh = sc.view.clientHeight;
    if (!vw || !vh) return;
    const P = Math.max(2, Math.round(vw / 176)), w = Math.floor(vw / P), h = Math.floor(vh / P);
    if (P === sc.P && w === sc.w && h === sc.h && sc.img) return;
    Object.assign(sc, { P, w, h });
    sc.el.style.setProperty('--P', `${P}px`);
    sc.el.style.width = `${w * P}px`; sc.el.style.height = `${h * P}px`;
    sc.cv.width = w; sc.cv.height = h;
    sc.img = sc.ctx.createImageData(w, h); sc.buf = new Uint32Array(sc.img.data.buffer);
    const k = 0.5, R = Math.max(24, Math.min(Math.floor(w * 0.3), Math.floor((h - 34) / 1.1))), T = Math.max(3, Math.round(R * 0.1));
    const g = sc.g = { k, R, T, cx: Math.round(w * 0.6), cy: Math.round(h * 0.47 - T / 2) };
    const front = g.cy + Math.round(R * k) + T;
    const chips = [
      { x: g.cx + Math.round(R * 0.42), base: front + 7, n: 5, c: 'red' },
      { x: g.cx + Math.round(R * 0.42) + 14, base: front + 4, n: 3, c: 'black' },
      { x: g.cx + Math.round(R * 0.42) + 7, base: front + 13, n: 4, c: 'gold' },
      { x: g.cx - Math.round(R * 0.2), base: front + 12, n: 2, c: 'blue' },
    ].sort((a, b) => a.base - b.base);
    sc.bg = buildFelt(w, h, g, chips);
    sc.fg = buildChips(w, h, chips);
    /* the two aces lean on the wheel's left rim (the block is 51 x 59 art pixels) */
    sc.el.style.setProperty('--ax', Math.max(4, g.cx - g.R - 34));
    sc.el.style.setProperty('--ay', Math.max(3, Math.round(g.cy - R * k * 0.9)));
    drawScene();
  }
  function buildFelt(w, h, g, chips) {
    const bg = new Uint32Array(w * h), RW = 8;
    const rr = (h - 2) / 2, mx = w / 2, my = h / 2, hx = Math.max(0, w / 2 - 1 - rr);
    const sx = g.cx + 3, sy = g.cy + g.T + 2, srx = g.R + 1, sry = g.R * g.k + 2;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const px = x + 0.5, py = y + 0.5, chk = (x + y) & 1;
        const d = Math.hypot(Math.max(Math.abs(px - mx) - hx, 0), py - my) - rr; // < 0 inside the pill-shaped table
        let c;
        if (d > 0) c = C.floor;
        else if (d > -RW) { // padded rail with a neon line, glow done by checkerboard dither
          const e = -d;
          c = e < 1 ? C.railDark : e < 2 ? C.railHi : e < 3 ? C.rail : e < 4 ? (chk ? C.glow : C.rail) : e < 5 ? C.neon : e < 6 ? C.neon2
            : e < 7 ? (chk ? C.glow : C.rail) : C.railDark;
        } else {
          const t = Math.min(1, (-d - RW) / (rr * 0.55));
          c = dith(C.felt, 0.2 + 0.8 * t, x, y);
          const ex = (px - sx) / srx, ey = (py - sy) / sry;
          if (ex * ex + ey * ey <= 1) c = chk ? C.felt[0] : C.shade; // hard dithered shadow under the wheel
          for (const s of chips) {
            const qx = (px - s.x - 9) / 8, qy = (py - s.base + 2) / 3.5;
            if (qx * qx + qy * qy <= 1) c = chk ? C.felt[0] : C.shade;
          }
        }
        bg[y * w + x] = c;
      }
    }
    return bg;
  }
  /* procedural chip stacks in the table's chip style: edge spots on top and sides, a 1px outline */
  function buildChips(w, h, chips) {
    const fg = new Uint32Array(w * h), rx = 7, ry = 3.5, t = 3;
    for (const s of chips) {
      const pal = CHIPS[s.c], top = s.base - Math.ceil(2 * ry + s.n * t), mx = s.x + rx, cyT = top + ry, px = new Map();
      for (let y = top; y < s.base; y++) {
        for (let x = s.x; x < s.x + 2 * rx; x++) {
          const u = (x + 0.5 - mx) / rx, py = y + 0.5 - cyT, v = py / ry, r = Math.hypot(u, v);
          let c = 0;
          if (r <= 1) {
            const seg = Math.floor((Math.atan2(v, u) / (2 * Math.PI) + 1) * 12) % 2;
            c = r > 0.76 ? (seg ? pal.w : pal.m) : r > 0.5 ? pal.l : pal.m;
          } else if (py > 0) {
            const dd = py - Math.sqrt(1 - u * u) * ry;
            if (dd >= 0 && dd < s.n * t) {
              const i = Math.floor(dd / t), row = dd - i * t;
              if (row >= t - 1) c = pal.d;
              else c = Math.floor((Math.asin(u) / Math.PI + 0.5) * 6 + (i & 1) * 0.5) % 2 ? pal.w : Math.abs(u) > 0.75 ? pal.d : pal.m;
            }
          }
          if (c && x >= 0 && y >= 0 && x < w && y < h) px.set(y * w + x, c);
        }
      }
      px.forEach((c, i) => {
        const x = i % w, y = (i - x) / w;
        [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => {
          const X = x + dx, Y = y + dy;
          if (X >= 0 && Y >= 0 && X < w && Y < h && !px.has(Y * w + X)) fg[Y * w + X] = C.outline;
        });
      });
      px.forEach((c, i) => { fg[i] = c; });
    }
    return fg;
  }
  function wheelTop(u, v, r, rot, R) {
    if (r > 0.955) return v < -0.3 ? C.rimHi : v > 0.55 ? C.rimLo : C.rim;
    const a = Math.atan2(v, u);
    if (r > 0.835) { // bowl and ball track, with the eight gold deflectors
      if (Math.abs(r - 0.895) < 0.035) {
        const q = Math.PI / 4; let da = (a + Math.PI / 2 - Math.PI / 8) % q; if (da < 0) da += q;
        if (Math.min(da, q - da) * r * R < 1.3) return C.defl;
      }
      return r > 0.9 ? C.bowl1 : C.bowl2;
    }
    if (r > 0.81) return C.gring;
    if (r > 0.6) { // 37 pockets with gold frets; the inner third is the darker pocket floor
      let f = (a + Math.PI / 2 - rot) / (2 * Math.PI / 37); f -= Math.floor(f / 37) * 37;
      const ni = Math.round(f);
      if (Math.abs(f - ni) > 0.4) return C.fret;
      const n = POCKETS[ni % 37], deep = r < 0.665;
      return n === 0 ? (deep ? C.zeroD : C.zero) : REDS.has(n) ? (deep ? C.redD : C.red) : (deep ? C.blkD : C.blk);
    }
    if (r > 0.575) return C.gring;
    const lr = a - rot;
    if (r < 0.3) { // turret: four arms with knobs
      const q = Math.PI / 2; let dq = lr % q; if (dq < 0) dq += q;
      const off = Math.min(dq, q - dq) * r * R;
      if (off < 0.8 || (r > 0.23 && off < 1.6)) return C.hub;
    }
    if (r > 0.2) { // cone with eight spokes
      const e = Math.PI / 4; let de = lr % e; if (de < 0) de += e;
      const j = Math.round(lr / e) & 1;
      if (r < 0.56 && Math.min(de, e - de) * r * R < (j ? 0.45 : 0.8)) return j ? C.spoke2 : C.spoke;
      return C.cone[r < 0.32 ? 0 : r < 0.45 ? 1 : 2];
    }
    return r > 0.14 ? C.hubLo : u < -0.03 && v < -0.03 && r > 0.04 ? C.hubHi : C.hub;
  }
  const st = { wheel: 0, ball: 180, br: 0.7 };
  let wheelT = 0, attached = false, attachW = 0, dropping = false, dropT, raf = 0, lastDraw = 0;
  const ballAngle = () => st.ball + (attached ? st.wheel - attachW : 0);
  const BALL = ['.W.', 'WWS', '.S.'];
  function drawScene() {
    if (!sc.img) return;
    const { w, h, g, buf, bg, fg } = sc, { R, k, T } = g, mx = g.cx, my = g.cy, Rk = R * k, rot = st.wheel * Math.PI / 180;
    buf.set(bg);
    const x0 = Math.max(0, Math.floor(mx - R - 1)), x1 = Math.min(w - 1, Math.ceil(mx + R + 1));
    const y0 = Math.max(0, Math.floor(my - Rk - 1)), y1 = Math.min(h - 1, Math.ceil(my + Rk + T + 1));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5 - mx, py = y + 0.5 - my, u = px / R, v = py / Rk, r = Math.hypot(u, v);
        let c = 0;
        if (r <= 1) c = wheelTop(u, v, r, rot, R);
        else if (py > 0 && Math.abs(u) < 1) { // the wheel's wooden side, shaded in three bands
          const d = py - Math.sqrt(1 - u * u) * Rk;
          if (d >= 0 && d < T) c = d < 1 ? C.sideTrim : d >= T - 1 ? C.sideBot : C.side[Math.abs(u) > 0.8 ? 0 : Math.abs(u) > 0.4 ? 1 : 2];
        }
        if (c) buf[y * w + x] = c;
      }
    }
    const ba = (ballAngle() - 90) * Math.PI / 180;
    const bx = Math.round(mx + Math.cos(ba) * st.br * R) - 1, by = Math.round(my + Math.sin(ba) * st.br * Rk) - 1;
    BALL.forEach((row, j) => [...row].forEach((ch, i) => {
      const X = bx + i, Y = by + j;
      if (ch !== '.' && X >= 0 && Y >= 0 && X < w && Y < h) buf[Y * w + X] = ch === 'W' ? C.ball : C.ballS;
    }));
    for (let i = 0; i < fg.length; i++) if (fg[i]) buf[i] = fg[i];
    sc.ctx.putImageData(sc.img, 0, 0);
  }
  function bezier(x1, y1, x2, y2) {
    const B = (t, a, b) => 3 * a * t * (1 - t) * (1 - t) + 3 * b * t * t * (1 - t) + t * t * t;
    return (x) => {
      if (x <= 0) return 0; if (x >= 1) return 1;
      let lo = 0, hi = 1, t = x;
      for (let i = 0; i < 22; i++) { t = (lo + hi) / 2; if (B(t, x1, x2) < x) lo = t; else hi = t; }
      return B(t, y1, y2);
    };
  }
  const EASE_W = bezier(0.12, 0.72, 0.16, 1), EASE_B = bezier(0.2, 0.7, 0.2, 1), EASE_R = bezier(0.22, 1, 0.36, 1);
  const tw = {};
  function tween(key, to, dur, ease) {
    tw[key] = { from: st[key], to, t0: performance.now(), dur: Math.max(1, dur), ease };
    if (!raf) raf = requestAnimationFrame(tick);
  }
  /* about 30 frames a second, like a sprite animation, with the last frame always drawn */
  function tick(t) {
    let live = false;
    for (const key in tw) {
      const o = tw[key], p = Math.min(1, Math.max(0, (t - o.t0) / o.dur));
      st[key] = o.from + (o.to - o.from) * o.ease(p);
      if (p < 1) live = true; else delete tw[key];
    }
    if (dropping && !tw.br) { dropping = false; attached = true; attachW = st.wheel; } // the ball now rides its pocket
    if (!live || t - lastDraw > 30) { drawScene(); lastDraw = t; }
    raf = live ? requestAnimationFrame(tick) : 0;
  }
  function spin(dir) {
    st.ball = ballAngle(); attached = false; dropping = false;
    wheelT += dir * (360 + 120);
    tween('wheel', wheelT, RM ? 120 : 1900, EASE_W);
    tween('ball', st.ball - dir * 720, RM ? 120 : 1600, EASE_B);
    tween('br', 0.86, RM ? 60 : 500, EASE_R);
    clearTimeout(dropT);
    dropT = setTimeout(() => { dropping = true; tween('br', 0.7, RM ? 60 : 500, EASE_R); }, RM ? 60 : 1150);
  }
  new ResizeObserver(() => layoutScene()).observe(sc.view);
  layoutScene();

  /* ---------------- menu ---------------- */
  const ICONK = { play: 'spade', stats: 'stats', leaderboard: 'trophy' };
  const OPTS = [
    { k: 'play', label: 'Play', sub: 'Join or create a table' },
    { k: 'stats', label: 'Stats', sub: 'Your rank and winnings' },
    { k: 'leaderboard', label: 'Leaderboard', sub: 'Who is on top' },
  ];
  $('#mcards').innerHTML = OPTS.map((o, i) => `<button type="button" class="mcard pf pbtn${o.k === 'play' ? ' cta' : ''}${i ? '' : ' sel'}" data-i="${i}" aria-current="${i ? 'false' : 'true'}">`
    + `<span class="cur" aria-hidden="true">${pxIcon(PIX.cur, 3)}</span><span class="mi">${pxIcon(PIX[ICONK[o.k]], 2)}</span>`
    + `<span class="mt"><strong>${o.label.toUpperCase()}</strong><small>${o.sub}</small></span></button>`).join('');
  let sel = 0;
  function select(i, dir) {
    if (i === sel) return;
    dir = dir || ((i - sel + 3) % 3 === 1 ? 1 : -1);
    sel = i; spin(dir);
    $$('.mcard').forEach((c, j) => { c.classList.toggle('sel', j === i); c.setAttribute('aria-current', String(j === i)); });
    $('#menuSub').textContent = OPTS[i].sub;
    const tag = $('#optTag'); tag.style.opacity = 0;
    setTimeout(() => { tag.textContent = OPTS[i].label.toUpperCase(); tag.style.opacity = 1; }, 220);
  }
  let playT;
  function activate(i) {
    const was = sel; select(i);
    const btn = $$('.mcard')[i]; btn.classList.add('press'); setTimeout(() => btn.classList.remove('press'), 140);
    const k = OPTS[i].k;
    clearTimeout(playT);
    if (k === 'play') playT = setTimeout(openLobby, was === i || RM ? 80 : 700);
    else openSheet(k);
  }
  function openLobby() {
    if (!visible()) return;
    closeAll();
    showScreen('lobby'); // app.js
    showPanel('join');
    const name = document.getElementById('player-name');
    if (name && matchMedia('(hover: hover)').matches) name.focus();
  }

  /* ---------------- Stats and Leaderboard windows ---------------- */
  function closeAll() {
    $$('.sheet.open').forEach((el) => el.classList.remove('open'));
    $('#scrim').classList.remove('on');
  }
  let loadId = 0;
  function openSheet(k) {
    const s = $(`#sheet-${k}`);
    $('#scrim').classList.add('on'); s.classList.add('open');
    setTimeout(() => $('[data-close]', s).focus(), 50);
    loadStandings();
  }
  function showNote(text) {
    $('#statsBody').innerHTML = `<p class="sheet-note">${esc(text)}</p>`;
    $('#lb').innerHTML = `<li class="sheet-note">${esc(text)}</li>`;
  }
  async function loadStandings() {
    const id = ++loadId;
    showNote('Loading...');
    try {
      const data = await api('/api/leaderboard'); // app.js
      if (id === loadId) renderStandings(Array.isArray(data.standings) ? data.standings : []);
    } catch (error) {
      if (id === loadId) showNote(error.message);
    }
  }
  const badge = (name) => `<span class="av" style="--h:${hue(name)}" aria-hidden="true">${esc([...name].slice(0, 2).join('').toUpperCase())}</span>`;
  function row(r) {
    const net = Number(r.net_winnings_cents) || 0;
    const hands = Number(r.rounds_participated) || 0;
    return `<li class="tile${r.is_you ? ' me' : ''}${r.rank <= 3 ? ' top' : ''}"><span class="rk">#${esc(r.rank)}</span>${badge(r.name)}`
      + `<span class="nm">${esc(r.name)}${r.is_you ? ' (you)' : ''}<small>${count(hands)} hand${hands === 1 ? '' : 's'}</small></span>`
      + `<span class="amt${net < 0 ? ' l' : ''}">${signed(net)}</span></li>`;
  }
  function renderStandings(rows) {
    const me = rows.find((r) => r.is_you);
    const top = rows.slice(0, 10);
    $('#lb').innerHTML = rows.length
      ? top.map(row).join('') + (me && !top.includes(me) ? `<li class="gap" aria-hidden="true">...</li>${row(me)}` : '')
      : '<li class="sheet-note">No results yet. Finish a hand in a room to get on the board.</li>';

    const net = me ? Number(me.net_winnings_cents) || 0 : 0;
    const hands = me ? Number(me.rounds_participated) || 0 : 0;
    const perHand = hands ? Math.round(net / hands) : 0;
    const tone = (cents) => (cents > 0 ? ' class="w"' : cents < 0 ? ' class="l"' : '');
    $('#statsBody').innerHTML = `<div class="stat-grid">`
      + `<div class="stat tile"><span class="label">Rank</span><b>${me ? `#${esc(me.rank)}` : '-'}<small class="label"> of ${count(rows.length)}</small></b></div>`
      + `<div class="stat tile"><span class="label">Hands played</span><b>${count(hands)}</b></div>`
      + `<div class="stat tile"><span class="label">Net winnings</span><b${tone(net)}>${signed(net)}</b></div>`
      + `<div class="stat tile"><span class="label">Per hand</span><b${tone(perHand)}>${signed(perHand)}</b></div>`
      + `</div><p class="sheet-note">${hands
        ? 'From every multiplayer hand you finished, all time.'
        : 'Play a hand in a room and your results show up here.'}</p>`;
  }

  /* ---------------- wiring ---------------- */
  $$('.mcard').forEach((c) => c.addEventListener('click', () => activate(Number(c.dataset.i))));
  $('#prevOpt').addEventListener('click', () => select((sel + 2) % 3, -1));
  $('#nextOpt').addEventListener('click', () => select((sel + 1) % 3, 1));
  $('#scrim').addEventListener('click', closeAll);
  $$('[data-close]').forEach((b) => b.addEventListener('click', () => { closeAll(); $$('.mcard')[sel].focus(); }));
  addEventListener('keydown', (e) => {
    if (!visible()) return;
    if (e.key === 'Escape') { closeAll(); return; }
    if (e.target.matches('input, textarea') || e.metaKey || e.ctrlKey || e.altKey || $('.sheet.open')) return;
    if (e.key === 'ArrowRight') select((sel + 1) % 3, 1);
    if (e.key === 'ArrowLeft') select((sel + 2) % 3, -1);
  });

  // The page is shown and hidden by app.js (`hidden`); spin the wheel each time it appears.
  let shown = false;
  function onShow() {
    if (visible() === shown) return;
    shown = visible();
    if (!shown) { closeAll(); clearTimeout(playT); return; }
    layoutScene();
    setTimeout(() => spin(-1), RM ? 0 : 250);
  }
  new MutationObserver(onShow).observe(hero, { attributes: true, attributeFilter: ['hidden'] });
  onShow();

  // "Main menu" in the lobby comes back here.
  const back = document.getElementById('to-hero');
  if (back) back.addEventListener('click', () => showScreen('hero'));
})();
