import { svg, clamp, lerp } from './util.js';

// A Karachi skyline that disappears into haze as PM2.5 rises. Sky colour
// follows the real sun (sunrise and sunset from Open-Meteo); the haze in front
// of each skyline layer follows the air quality, thickest in front of the far
// buildings, so visibility loss reads the way it does outside.

const W = 1600, H = 720;
const HORIZON = 560;

// ---- colour helpers ----
const hex = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
const toHex = (c) => '#' + c.map((v) => Math.round(clamp(v, 0, 255)).toString(16).padStart(2, '0')).join('');
const mix = (a, b, t) => { const A = hex(a), B = hex(b); return toHex(A.map((v, i) => lerp(v, B[i], t))); };
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const luminance = (h) => { const c = hex(h).map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };

function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

function skyline(seed, base, minH, maxH, minW, maxW, gap) {
  const r = rng(seed); let x = -20; let d = ''; const wins = [];
  while (x < W + 20) {
    const w = minW + r() * (maxW - minW); const h = minH + r() * (maxH - minH);
    d += `M${x.toFixed(1)} ${base}V${(base - h).toFixed(1)}h${w.toFixed(1)}V${base}z`;
    if (r() < 0.35) { // roof detail
      const rw = w * (0.25 + r() * 0.3), rh = 6 + r() * 14;
      d += `M${(x + (w - rw) / 2).toFixed(1)} ${(base - h).toFixed(1)}v${-rh.toFixed(1)}h${rw.toFixed(1)}v${rh.toFixed(1)}z`;
    }
    if (w > 28 && h > 60) { // window grid
      for (let wy = base - h + 14; wy < base - 12; wy += 16) for (let wx = x + 7; wx < x + w - 9; wx += 12) if (r() < 0.38) wins.push(`M${wx.toFixed(1)} ${wy.toFixed(1)}h4v6h-4z`);
    }
    x += w + gap * r();
  }
  return { d, wins: wins.join('') };
}

function domeBuilding(cx, base) {
  const p = [];
  p.push(`M${cx - 70} ${base}V${base - 70}h140V${base}z`);
  p.push(`M${cx - 44} ${base - 70}a44 44 0 0 1 88 0z`); // dome
  p.push(`M${cx - 3} ${base - 118}h6v-24h-6z`); // finial
  for (const dx of [-84, 84]) p.push(`M${cx + dx - 5} ${base}V${base - 128}h10V${base}z M${cx + dx - 7} ${base - 128}a7 7 0 0 1 14 0z`); // minarets
  return p.join('');
}

function palm(x, base, lean) {
  const top = [x + lean, base - 120];
  const g = [`<path d="M${x} ${base}Q${x + lean * 0.2} ${base - 60} ${top[0]} ${top[1]}" stroke-width="7" />`];
  const fronds = [[-70, 10], [-52, -26], [-24, -44], [8, -50], [38, -40], [64, -20], [76, 14]];
  for (const [dx, dy] of fronds) g.push(`<path d="M${top[0]} ${top[1]}Q${top[0] + dx * 0.55} ${top[1] + dy - 18} ${top[0] + dx} ${top[1] + dy + 22}" stroke-width="4" />`);
  return g.join('');
}

const LAYERS = [
  { id: 'far', base: HORIZON, ...{ seed: 7, minH: 40, maxH: 150, minW: 22, maxW: 54, gap: 14 }, aerial: 0.6, haze: 1.0 },
  { id: 'mid', base: HORIZON + 44, ...{ seed: 21, minH: 60, maxH: 200, minW: 34, maxW: 80, gap: 18 }, aerial: 0.32, haze: 0.62 },
  { id: 'near', base: HORIZON + 100, ...{ seed: 5, minH: 50, maxH: 130, minW: 50, maxW: 120, gap: 70 }, aerial: 0.06, haze: 0.22 },
];

export function createScene(host) {
  const NS = 'http://www.w3.org/2000/svg';
  const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'xMidYMax slice', 'aria-hidden': 'true', focusable: 'false' });
  const defs = svg('defs');
  const skyGrad = svg('linearGradient', { id: 'skyG', x1: 0, y1: 0, x2: 0, y2: 1 });
  const sTop = svg('stop', { offset: '0' }); const sMid = svg('stop', { offset: '0.55' }); const sHor = svg('stop', { offset: '1' });
  skyGrad.append(sTop, sMid, sHor);
  const glow = svg('radialGradient', { id: 'sunGlow' });
  const g0 = svg('stop', { offset: '0', 'stop-opacity': '0.9' }); const g1 = svg('stop', { offset: '1', 'stop-opacity': '0' });
  glow.append(g0, g1);
  const blur = svg('filter', { id: 'cloudBlur', x: '-30%', y: '-60%', width: '160%', height: '220%' }, svg('feGaussianBlur', { stdDeviation: '14' }));
  defs.append(skyGrad, glow, blur);
  root.append(defs);

  const sky = svg('rect', { x: 0, y: 0, width: W, height: H, fill: 'url(#skyG)' });
  root.append(sky);

  // stars
  const r = rng(99); const stars = svg('g');
  for (let i = 0; i < 70; i++) stars.append(svg('circle', { cx: (r() * W).toFixed(0), cy: (r() * HORIZON * 0.75).toFixed(0), r: (0.6 + r() * 1.3).toFixed(1), fill: '#fff', opacity: (0.4 + r() * 0.6).toFixed(2) }));
  root.append(stars);

  // sun / moon
  const sunGlow = svg('circle', { r: 150, fill: 'url(#sunGlow)' });
  const sunDisc = svg('circle', { r: 34 });
  const sunG = svg('g', {}, sunGlow, sunDisc);
  root.append(sunG);

  const clouds = svg('g', { filter: 'url(#cloudBlur)' });
  const cloudPos = [[1180, 170, 170, 26], [900, 110, 190, 30], [1420, 230, 150, 24], [1050, 280, 120, 20], [1500, 90, 130, 22]];
  const cloudEls = cloudPos.map(([cx, cy, rx, ry]) => { const e = svg('ellipse', { cx, cy, rx, ry }); clouds.append(e); return e; });
  root.append(clouds);

  const skyVeil = svg('rect', { x: 0, y: 0, width: W, height: HORIZON + 10 });
  root.append(skyVeil);

  const layerEls = LAYERS.map((L) => {
    const sk = skyline(L.seed, L.base, L.minH, L.maxH, L.minW, L.maxW, L.gap);
    const g = svg('g');
    const body = svg('path', { d: sk.d });
    const ground = svg('rect', { x: 0, y: L.base - 1, width: W, height: H - L.base + 2 });
    const wins = svg('path', { d: sk.wins });
    g.append(body, ground);
    let extra = null;
    if (L.id === 'mid') { extra = svg('path', { d: domeBuilding(1010, L.base) }); g.append(extra); }
    g.append(wins);
    let palms = null;
    if (L.id === 'near') {
      palms = svg('g', { fill: 'none', 'stroke-linecap': 'round' });
      palms.innerHTML = '';
      const tmp = document.createElementNS(NS, 'g');
      tmp.innerHTML = [palm(150, L.base, 18), palm(250, L.base, -14), palm(1390, L.base, -16), palm(1490, L.base, 12)].join('');
      [...tmp.children].forEach((c) => palms.append(c));
      g.append(palms);
    }
    const veil = svg('rect', { x: 0, y: 150, width: W, height: H - 150 });
    root.append(g, veil);
    return { L, body, ground, extra, wins, palms, veil };
  });

  // gradient used by the veils (colour set per update)
  const veilGrad = svg('linearGradient', { id: 'veilG', x1: 0, y1: 0, x2: 0, y2: 1 });
  const v0 = svg('stop', { offset: '0', 'stop-opacity': '0' }); const v1 = svg('stop', { offset: '0.5', 'stop-opacity': '1' }); const v2 = svg('stop', { offset: '1', 'stop-opacity': '1' });
  veilGrad.append(v0, v1, v2); defs.append(veilGrad);
  const skyVeilGrad = svg('linearGradient', { id: 'skyVeilG', x1: 0, y1: 0, x2: 0, y2: 1 });
  const k0 = svg('stop', { offset: '0', 'stop-opacity': '0.35' }); const k1 = svg('stop', { offset: '1', 'stop-opacity': '1' });
  skyVeilGrad.append(k0, k1); defs.append(skyVeilGrad);
  skyVeil.setAttribute('fill', 'url(#skyVeilG)');
  layerEls.forEach((l) => l.veil.setAttribute('fill', 'url(#veilG)'));

  host.append(root);

  let last = null;
  function paint(st, hz) {
    // ---- sky palette from the real sun ----
    const tw = 50;
    const m = st.nowMin;
    const day = smooth(st.sunrise - tw, st.sunrise + tw, m) * (1 - smooth(st.sunset - tw, st.sunset + tw, m));
    const near = clamp(Math.max(1 - Math.abs(m - st.sunrise) / (tw * 2), 1 - Math.abs(m - st.sunset) / (tw * 2), 0), 0, 1);
    let top = mix('#070d1f', '#3f8fd0', day); let hor = mix('#16294a', '#bfdff2', day);
    top = mix(top, '#2b3f73', near * 0.85 * (1 - 0.3 * day)); hor = mix(hor, '#f2a56b', near * 0.9);
    const cloud = clamp(st.cloud || 0, 0, 5);
    if (cloud >= 3) { top = mix(top, '#8d9aa6', 0.35 * day); hor = mix(hor, '#c9d0d6', 0.3 * day); }

    const tan = mix('#6d6358', '#c4b295', day);
    const hazeCol = mix(hor, tan, clamp(0.25 + st.pm / 110, 0.25, 0.9));
    sTop.setAttribute('stop-color', mix(top, hazeCol, hz * 0.55));
    sMid.setAttribute('stop-color', mix(mix(top, hor, 0.55), hazeCol, hz * 0.8));
    sHor.setAttribute('stop-color', mix(hor, hazeCol, hz * 0.95));

    // sun or moon
    const f = (m - st.sunrise) / (st.sunset - st.sunrise);
    let ax, ay, discCol, glowCol, visible;
    if (f >= -0.04 && f <= 1.04) {
      const ff = clamp(f, 0, 1); ax = lerp(180, 1020, ff); ay = HORIZON - 40 - Math.sin(Math.PI * ff) * 300;
      discCol = mix('#fff1c4', '#ffb55e', near); glowCol = mix('#ffe9a8', '#ff9a4a', near); visible = 1;
    } else {
      const nightLen = 1440 - (st.sunset - st.sunrise);
      let nf = m >= st.sunset ? (m - st.sunset) / nightLen : (m + 1440 - st.sunset) / nightLen; nf = clamp(nf, 0, 1);
      ax = lerp(240, 1100, nf); ay = HORIZON - 60 - Math.sin(Math.PI * nf) * 280;
      discCol = '#eef2f8'; glowCol = '#9db4d8'; visible = 0.9;
    }
    sunG.setAttribute('transform', `translate(${ax.toFixed(0)} ${ay.toFixed(0)})`);
    sunDisc.setAttribute('fill', discCol); sunGlow.setAttribute('fill', 'url(#sunGlow)');
    g0.setAttribute('stop-color', glowCol); g1.setAttribute('stop-color', glowCol);
    const dim = 1 - hz * 0.8;
    sunG.setAttribute('opacity', (visible * Math.max(0.12, dim)).toFixed(2));
    sunDisc.setAttribute('r', (34 + hz * 6).toFixed(0));

    stars.setAttribute('opacity', (clamp(1 - day * 1.6, 0, 1) * (1 - hz * 1.1 > 0 ? 1 - hz * 1.1 : 0)).toFixed(2));
    const cc = mix(hor, '#ffffff', 0.55 + 0.25 * day);
    cloudEls.forEach((e, i) => { e.setAttribute('fill', cc); e.setAttribute('opacity', i < cloud ? (0.55 - hz * 0.25).toFixed(2) : '0'); });

    // haze veil colour
    [v0, v1, v2, k0, k1].forEach((s) => s.setAttribute('stop-color', hazeCol));
    skyVeil.setAttribute('opacity', clamp(hz * 0.85, 0, 0.9).toFixed(2));

    // skyline layers: distance fades them toward the sky, haze veils them further
    const silhouetteBase = mix('#0b1622', '#1d2c3c', day * 0.6);
    layerEls.forEach((l) => {
      const col = mix(silhouetteBase, hor, l.L.aerial);
      l.body.setAttribute('fill', col); l.ground.setAttribute('fill', col);
      if (l.extra) l.extra.setAttribute('fill', col);
      if (l.palms) l.palms.setAttribute('stroke', col);
      l.wins.setAttribute('fill', '#ffd98a');
      l.wins.setAttribute('opacity', (clamp(1 - day * 1.5, 0, 1) * 0.75 * (1 - hz * l.L.haze * 0.9)).toFixed(2));
      const a = clamp(hz * l.L.haze, 0, 0.97);
      l.veil.setAttribute('opacity', a.toFixed(2));
      l.veil.setAttribute('y', String(l.L.base - 330));
      l.veil.setAttribute('height', String(H - (l.L.base - 330)));
    });

    // text tone for the hero copy
    const probe = mix(mix(top, hor, 0.3), hazeCol, hz * 0.7);
    return { tone: luminance(probe) > 0.5 ? 'dark' : 'light', probe };
  }

  return {
    update(st, animate = true, done) {
      last = st;
      const target = clamp(st.pm / 140, 0.04, 0.93);
      if (!animate || matchMedia('(prefers-reduced-motion: reduce)').matches) { const r = paint(st, target); done && done(r); return; }
      const t0 = performance.now(); const dur = 2200;
      const step = (t) => {
        const p = clamp((t - t0) / dur, 0, 1); const e = 1 - (1 - p) ** 3;
        const r = paint(st, lerp(0.02, target, e));
        done && done(r);
        if (p < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    },
    repaint() { if (last) paint(last, clamp(last.pm / 140, 0.04, 0.93)); },
  };
}
