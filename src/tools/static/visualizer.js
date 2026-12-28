// The detections page of src/tools/visualizer.py: the boxes over the image, their hover, the class checkboxes,
// and the optional heatmap overlay (dense objectness + 270 per-class proposal heatmaps from the detector).
// DATA holds what the template rendered: syms (a row of [class index, conf, x0, y0, x1, y1] per detection, in the
// file's order), classes, cols (a colour per class), counts, and optionally heatmap metadata.
const S = DATA.syms, C = DATA.classes, P = DATA.cols, K = DATA.counts;
const NS = 'http://www.w3.org/2000/svg';
const ov = document.getElementById('ov'), tip = document.getElementById('tip'), img = document.getElementById('img');
const stage = document.getElementById('stage');
const UI_STATE_KEY = DATA.page_nav ? 'copisteria.visualizer.ui:' + DATA.page_nav.manifest : null;
const rects = {}, checks = {}, visible = [], rectByDetection = []; // per-class controls and source-order box refs
for (let i = 0; i < C.length; i++) visible[i] = true;
let hot = null;

function syncOv() {                                   // hide the whole overlay when no class is shown
  const any = visible.some(Boolean);
  ov.style.display = any ? '' : 'none';
  ov.style.visibility = any ? 'visible' : 'hidden';
}

function draw() {
  ov.setAttribute('viewBox', '0 0 ' + img.naturalWidth + ' ' + img.naturalHeight);
  for (let di = 0; di < S.length; di++) {
    const s = S[di];
    const r = document.createElementNS(NS, 'rect');
    r.setAttribute('x', s[2]); r.setAttribute('y', s[3]);
    r.setAttribute('width', s[4] - s[2]); r.setAttribute('height', s[5] - s[3]);
    r.setAttribute('stroke', P[s[0]]);
    if (!visible[s[0]]) r.style.display = 'none';
    ov.appendChild(r);
    rectByDetection[di] = r;
    (rects[s[0]] = rects[s[0]] || []).push(r);
  }
  syncOv();
}

function clearHot() {
  if (!hot) return;
  hot.setAttribute('stroke-width', 2);
  hot.style.fill = 'none';
  hot.style.fillOpacity = '';
  hot = null;
}

function hide() { tip.style.display = 'none'; tip.dataset.src = ''; clearHot(); }

function placeTip(clientX, clientY) {
  tip.style.display = 'block';
  let x = clientX + 12, y = clientY + 12;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  if (x + w > innerWidth - 4) x = Math.max(4, clientX - w - 12);
  if (y + h > innerHeight - 4) y = Math.max(4, clientY - h - 12);
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
}

function showMatches(matches, clientX, clientY) {
  matches.sort((a, b) => a.area - b.area);
  const best = matches[0];
  if (hot !== best.rect) {
    clearHot();
    hot = best.rect;
    hot.setAttribute('stroke-width', 4);
    hot.style.fill = P[best.sym[0]];
    hot.style.fillOpacity = '0.12';
  }
  tip.dataset.src = 'box';
  tip.textContent = matches.map(m => C[m.sym[0]] + ' ' + Number(m.sym[1]).toFixed(3)).join('\n');
  placeTip(clientX, clientY);
}
function on(i, v) {
  visible[i] = !!v;
  if (!v) hide();
  for (const r of rects[i] || []) {
    r.style.display = v ? '' : 'none';
    if (v) r.removeAttribute('display'); else r.setAttribute('display', 'none');
  }
  syncOv();
}

for (let i = 0; i < C.length; i++) {                  // one checkbox per class, all checked to start
  const lab = document.createElement('label'); lab.className = 'cls';
  const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = true;
  cb.addEventListener('change', () => on(i, cb.checked));
  const sw = document.createElement('span'); sw.className = 'sw'; sw.style.background = P[i];
  const nm = document.createElement('span'); nm.textContent = C[i];
  const n = document.createElement('span'); n.className = 'n'; n.textContent = K[i];
  lab.append(cb, sw, nm, n); document.getElementById('boxes').appendChild(lab);
  checks[i] = cb;
}

function all(v) { for (let i = 0; i < C.length; i++) { checks[i].checked = v; on(i, v); } }
document.getElementById('on').onclick = () => all(true);
document.getElementById('off').onclick = () => all(false);
let lastToggledClasses = [];
document.getElementById('toggleSelected').onclick = () => {
  const selected = C.map((_, i) => i).filter(i => checks[i].checked);
  const group = selected.length ? selected : lastToggledClasses;
  if (!group.length) return;
  const show = group.every(i => !visible[i]);
  group.forEach(i => {
    checks[i].checked = show;
    on(i, show);
  });
  lastToggledClasses = group;
};

// toggle the score image under the boxes / heatmap (keeps its layout space so overlays stay aligned)
const imgToggle = document.getElementById('imgToggle');
let imgShown = true;
function setImgShown(v) {
  imgShown = !!v;
  img.style.visibility = imgShown ? 'visible' : 'hidden';
  imgToggle.textContent = imgShown ? 'hide score image' : 'show score image';
  imgToggle.setAttribute('aria-pressed', String(!imgShown));
}
imgToggle.onclick = () => setImgShown(!imgShown);
setImgShown(true);

// --------------------------------------------------------------------------------------------------------- zoom
const pane = document.getElementById('pane');
const zoomRange = document.getElementById('zoomRange'), zoomV = document.getElementById('zoomV');
const zoomIn = document.getElementById('zoomIn'), zoomOut = document.getElementById('zoomOut');
const ZMIN = 0.25, ZMAX = 4;
let zoom = 1;
const pageParams = new URLSearchParams(location.search);

function setZoom(z, cx, cy) {
  z = Math.min(ZMAX, Math.max(ZMIN, z));
  if (Math.abs(z - zoom) < 1e-4) return;
  const pr = pane.getBoundingClientRect(), sr = stage.getBoundingClientRect();
  if (cx === undefined) cx = pr.left + pane.clientWidth / 2;
  if (cy === undefined) cy = pr.top + pane.clientHeight / 2;
  const fx = sr.width ? (cx - sr.left) / sr.width : 0;
  const fy = sr.height ? (cy - sr.top) / sr.height : 0;
  zoom = z;
  stage.style.width = (zoom * 100) + '%';
  const pct = Math.round(zoom * 100);
  zoomRange.value = pct;
  zoomV.textContent = pct + '%';
  zoomOut.disabled = zoom <= ZMIN + 1e-4;
  zoomIn.disabled = zoom >= ZMAX - 1e-4;
  const nr = stage.getBoundingClientRect();
  pane.scrollLeft += (nr.left + fx * nr.width) - cx;
  pane.scrollTop += (nr.top + fy * nr.height) - cy;
}
const zoomBy = (f, cx, cy) => setZoom(zoom * f, cx, cy);
zoomIn.onclick = () => zoomBy(1.25);
zoomOut.onclick = () => zoomBy(0.8);
document.getElementById('zoomFit').onclick = () => setZoom(1);
zoomRange.oninput = (e) => setZoom(Number(e.target.value) / 100);

function viewportAnchor() {
  const sr = stage.getBoundingClientRect(), pr = pane.getBoundingClientRect();
  const x = pr.left + pane.clientWidth / 2, y = pr.top + pane.clientHeight / 2;
  return {
    x: sr.width ? Math.max(0, Math.min(1, (x - sr.left) / sr.width)) : 0.5,
    y: sr.height ? Math.max(0, Math.min(1, (y - sr.top) / sr.height)) : 0.5,
  };
}

function goPage(n) {
  if (!DATA.page_nav || !n) return;
  saveUIState();
  const anchor = viewportAnchor(), url = new URL(location.href);
  url.searchParams.set('page', n);
  url.searchParams.set('zoom', zoom.toFixed(3));
  url.searchParams.set('view_x', anchor.x.toFixed(5));
  url.searchParams.set('view_y', anchor.y.toFixed(5));
  location.href = url.pathname + url.search;
}

function saveUIState() {
  if (!UI_STATE_KEY) return;
  const state = {
    hiddenClasses: C.filter((_, i) => !visible[i]),
    lastToggledClasses: lastToggledClasses.map(i => C[i]),
    imageShown: imgShown,
  };
  if (HM && HMD) {
    state.heatmap = {
      on: HM.on, mode: HM.mode, className: HMD.classes[HM.cls],
      opacity: HM.opacity, gamma: HM.gamma, thr: HM.thr, cmap: HM.cmap,
    };
  }
  try { sessionStorage.setItem(UI_STATE_KEY, JSON.stringify(state)); } catch (_) {}
}

function restoreUIState() {
  if (!UI_STATE_KEY) return;
  let state;
  try { state = JSON.parse(sessionStorage.getItem(UI_STATE_KEY) || 'null'); } catch (_) { return; }
  if (!state) return;
  const hidden = new Set(state.hiddenClasses || []);
  C.forEach((name, i) => {
    if (hidden.has(name)) { checks[i].checked = false; on(i, false); }
  });
  lastToggledClasses = (state.lastToggledClasses || [])
    .map(name => C.indexOf(name)).filter(i => i >= 0);
  if (typeof state.imageShown === 'boolean') setImgShown(state.imageShown);
  if (!HM || !HMD || !state.heatmap) return;
  const h = state.heatmap;
  HM.on = h.on !== false;
  HM.mode = ['obj', 'verified', 'class'].includes(h.mode) ? h.mode : 'obj';
  if (!HMD.has_verified && HM.mode !== 'obj') HM.mode = 'obj';
  const classIndex = HMD.classes.indexOf(h.className);
  HM.cls = classIndex >= 0 ? classIndex : 0;
  HM.opacity = Math.max(0, Math.min(1, Number(h.opacity) || 0));
  HM.gamma = Math.max(0.1, Math.min(3, Number(h.gamma) || 0.6));
  HM.thr = Math.max(0, Math.min(1, Number(h.thr) || 0));
  HM.cmap = ['inferno', 'viridis', 'magma', 'gray'].includes(h.cmap) ? h.cmap : 'inferno';
  document.getElementById('hmOn').checked = HM.on;
  document.getElementById('hmMode').value = HM.mode;
  document.getElementById('hmClass').value = HM.cls;
  document.getElementById('hmOpacity').value = Math.round(HM.opacity * 100);
  document.getElementById('hmOpacityV').textContent = Math.round(HM.opacity * 100) + '%';
  document.getElementById('hmGamma').value = Math.round(HM.gamma * 100);
  document.getElementById('hmGammaV').textContent = HM.gamma.toFixed(2);
  document.getElementById('hmThr').value = Math.round(HM.thr * 100);
  document.getElementById('hmThrV').textContent = HM.thr.toFixed(2);
  document.getElementById('hmCmap').value = HM.cmap;
  updateHMInfo();
}

function restorePageView() {
  if (!DATA.page_nav) return;
  const z = Number(pageParams.get('zoom'));
  if (Number.isFinite(z) && z >= ZMIN && z <= ZMAX) setZoom(z);
  if (!pageParams.has('view_x') || !pageParams.has('view_y')) return;
  const x = Number(pageParams.get('view_x')), y = Number(pageParams.get('view_y'));
  if (!Number.isFinite(x) || !Number.isFinite(y)) return;
  const sr = stage.getBoundingClientRect(), pr = pane.getBoundingClientRect();
  pane.scrollLeft += sr.left + Math.max(0, Math.min(1, x)) * sr.width -
    (pr.left + pane.clientWidth / 2);
  pane.scrollTop += sr.top + Math.max(0, Math.min(1, y)) * sr.height -
    (pr.top + pane.clientHeight / 2);
}

const pageSelect = document.getElementById('pageSelect');
if (pageSelect) pageSelect.onchange = () => goPage(Number(pageSelect.value));
const pagePrev = document.getElementById('pagePrev'), pageNext = document.getElementById('pageNext');
if (pagePrev) pagePrev.onclick = () => goPage(Number(pagePrev.dataset.page));
if (pageNext) pageNext.onclick = () => goPage(Number(pageNext.dataset.page));
const pageForm = document.querySelector('.pageNav');
if (pageForm) pageForm.onsubmit = (e) => e.preventDefault();

pane.addEventListener('wheel', (e) => {
  if (!e.ctrlKey && !e.metaKey) return;
  e.preventDefault();
  zoomBy(Math.exp(-e.deltaY * 0.002), e.clientX, e.clientY);
}, {passive: false});
addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target;
  if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return;
  if (e.key === '+' || e.key === '=') { zoomBy(1.25); e.preventDefault(); }
  else if (e.key === '-' || e.key === '_') { zoomBy(0.8); e.preventDefault(); }
  else if (e.key === '0') { setZoom(1); e.preventDefault(); }
  else if (DATA.page_nav && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
    const pages = DATA.page_nav.pages.filter(p => !p.error).map(p => p.page);
    const i = pages.indexOf(DATA.page_nav.current), j = i + (e.key === 'ArrowRight' ? 1 : -1);
    if (j >= 0 && j < pages.length) goPage(pages[j]);
    e.preventDefault();
  }
});
zoomOut.disabled = false;

// ------------------------------------------------------------------------------------------------------ heatmap
const HMD = DATA.heatmap || null;
const hmCanvas = document.getElementById('hm');
let HM = HMD ? {mode: 'obj', cls: 0, on: false, opacity: 0.65, gamma: 0.6, thr: 0.0, cmap: 'inferno'} : null;
let hmCur = null, hmReq = 0;
const hmCache = {};

const CMAP_STOPS = {
  inferno: [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66],
            [245, 125, 21], [250, 193, 39], [252, 255, 164]],
  viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
  magma:   [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
            [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]],
  gray:    [[0, 0, 0], [255, 255, 255]],
};
const luts = {};
function lut(name) {
  if (luts[name]) return luts[name];
  const st = CMAP_STOPS[name] || CMAP_STOPS.inferno, out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255 * (st.length - 1), j = Math.min(st.length - 2, Math.floor(t)), f = t - j;
    for (let k = 0; k < 3; k++) out[i * 3 + k] = Math.round(st[j][k] + (st[j + 1][k] - st[j][k]) * f);
  }
  luts[name] = out;
  return out;
}

function hmUrl() {
  if (!HM) return null;
  const page = DATA.page_nav ? '?page=' + DATA.page_nav.current : '';
  if (HM.mode === 'obj') return '/heatmap/obj.png' + page;
  if (HM.mode === 'verified') return '/heatmap/verified.png' + page;
  return '/heatmap/class/' + HM.cls + '.png' + page;
}

function hmLabel() {
  if (HM.mode === 'obj') return 'objectness (dense)';
  if (HM.mode === 'verified') return 'verified max (all classes)';
  return 'class: ' + (HMD.classes[HM.cls] || HM.cls);
}

function resizeHM() {
  if (!HMD || !img.naturalWidth) return;
  const pw = img.naturalWidth || HMD.page_w || 1, ph = img.naturalHeight || HMD.page_h || 1;
  const w = (HMD.cw * HMD.stride / HMD.scale) / pw * 100;
  const h = (HMD.ch * HMD.stride / HMD.scale) / ph * 100;
  hmCanvas.style.width = w + '%';
  hmCanvas.style.height = h + '%';
}

function paintHM() {
  if (!HM || !HM.on || !hmCur) { hmCanvas.style.display = 'none'; return; }
  const {grid, cw, ch} = hmCur;
  hmCanvas.width = cw; hmCanvas.height = ch;
  hmCanvas.style.display = 'block';
  resizeHM();
  const ctx = hmCanvas.getContext('2d');
  const out = ctx.createImageData(cw, ch), lutc = lut(HM.cmap);
  const alpha = Math.round(255 * HM.opacity);
  for (let i = 0; i < grid.length; i++) {
    const v = grid[i] / 255;
    if (v <= 0 || v < HM.thr) continue;
    const g = Math.min(1, Math.pow(v, HM.gamma)), c = Math.min(255, Math.round(g * 255));
    const o = i * 4, l = c * 3;
    out.data[o] = lutc[l]; out.data[o + 1] = lutc[l + 1]; out.data[o + 2] = lutc[l + 2];
    out.data[o + 3] = alpha;
  }
  ctx.putImageData(out, 0, 0);
}

function updateHMInfo() {
  if (!HMD || !HM) return;
  const el = document.getElementById('hmInfo');
  if (el) el.textContent = hmLabel() + ' · ' + HMD.cw + '×' + HMD.ch + ' cells' +
    (HMD.has_verified ? ' · ' + HMD.n_cand + ' proposals' : '');
}

function loadHM() {
  if (!HM || !HMD) return;
  const url = hmUrl(), token = ++hmReq;
  if (hmCache[url]) { hmCur = hmCache[url]; paintHM(); updateHMInfo(); return; }
  const im = new Image();
  im.onload = () => {
    if (token !== hmReq) return;
    const c = document.createElement('canvas'); c.width = HMD.cw; c.height = HMD.ch;
    const x = c.getContext('2d'); x.drawImage(im, 0, 0, HMD.cw, HMD.ch);
    const d = x.getImageData(0, 0, HMD.cw, HMD.ch).data;
    const grid = new Uint8ClampedArray(HMD.cw * HMD.ch);
    for (let i = 0; i < grid.length; i++) grid[i] = d[i * 4];     // the PNG is single-channel grayscale
    const rec = {grid, cw: HMD.cw, ch: HMD.ch};
    hmCache[url] = rec; hmCur = rec;
    paintHM(); updateHMInfo();
  };
  im.src = url;
}

function hmValueAt(clientX, clientY) {
  if (!HM || !HM.on || !hmCur || !img.naturalWidth) return null;
  const b = img.getBoundingClientRect();
  if (clientX < b.left || clientX > b.right || clientY < b.top || clientY > b.bottom) return null;
  const x = (clientX - b.left) / b.width * img.naturalWidth;
  const y = (clientY - b.top) / b.height * img.naturalHeight;
  const cx = Math.floor(x * HMD.scale / HMD.stride), cy = Math.floor(y * HMD.scale / HMD.stride);
  if (cx < 0 || cy < 0 || cx >= hmCur.cw || cy >= hmCur.ch) return null;
  return {cx, cy, val: hmCur.grid[cy * hmCur.cw + cx] / 255};
}

pane.addEventListener('mousemove', (e) => {
  const b = img.getBoundingClientRect();
  if (img.naturalWidth && e.clientX >= b.left && e.clientX <= b.right &&
      e.clientY >= b.top && e.clientY <= b.bottom) {
    const x = (e.clientX - b.left) / b.width * img.naturalWidth;
    const y = (e.clientY - b.top) / b.height * img.naturalHeight;
    const matches = [];
    for (let si = 0; si < S.length; si++) {
      const sym = S[si];
      if (!visible[sym[0]] || x < sym[2] || x > sym[4] || y < sym[3] || y > sym[5]) continue;
      matches.push({sym, rect: rectByDetection[si],
        area: Math.max(0, sym[4] - sym[2]) * Math.max(0, sym[5] - sym[3])});
    }
    if (matches.length) { showMatches(matches, e.clientX, e.clientY); return; }
  }
  clearHot();
  const v = hmValueAt(e.clientX, e.clientY);
  if (!v) { if (tip.dataset.src) hide(); return; }
  tip.dataset.src = 'hm';
  tip.textContent = hmLabel() + '   p ' + v.val.toFixed(3) + '   cell ' + v.cx + ',' + v.cy;
  placeTip(e.clientX, e.clientY);
});
pane.addEventListener('mouseleave', hide);

if (HMD && HM) {
  const mode = document.getElementById('hmMode'), sel = document.getElementById('hmClass');
  for (let i = 0; i < HMD.classes.length; i++) {
    const o = document.createElement('option'); o.value = i; o.textContent = HMD.classes[i];
    sel.appendChild(o);
  }
  if (!HMD.has_verified) {
    mode.querySelector('option[value="verified"]').disabled = true;
    mode.querySelector('option[value="class"]').disabled = true;
    sel.disabled = true;
  }
  const setMode = (m) => {
    if (!HMD.has_verified && m !== 'obj') m = 'obj';
    HM.mode = m; mode.value = m; loadHM();
  };
  document.getElementById('hmOn').onchange = (e) => { HM.on = e.target.checked; paintHM(); };
  mode.onchange = () => setMode(mode.value);
  sel.onchange = () => { HM.cls = Number(sel.value); setMode('class'); };
  const stepCls = (d) => {
    if (!HMD.has_verified || !HMD.n_classes) return;
    HM.cls = (HM.cls + d + HMD.n_classes) % HMD.n_classes;
    sel.value = HM.cls; setMode('class');
  };
  document.getElementById('hmPrev').onclick = () => stepCls(-1);
  document.getElementById('hmNext').onclick = () => stepCls(1);
  document.getElementById('hmOpacity').oninput = (e) => {
    HM.opacity = Number(e.target.value) / 100;
    document.getElementById('hmOpacityV').textContent = e.target.value + '%'; paintHM();
  };
  document.getElementById('hmGamma').oninput = (e) => {
    HM.gamma = Number(e.target.value) / 100;
    document.getElementById('hmGammaV').textContent = HM.gamma.toFixed(2); paintHM();
  };
  document.getElementById('hmThr').oninput = (e) => {
    HM.thr = Number(e.target.value) / 100;
    document.getElementById('hmThrV').textContent = HM.thr.toFixed(2); paintHM();
  };
  document.getElementById('hmCmap').onchange = (e) => { HM.cmap = e.target.value; paintHM(); };
  addEventListener('resize', resizeHM);
}

restoreUIState();
function readyImage() { draw(); loadHM(); restorePageView(); }
if (img.complete) readyImage(); else img.addEventListener('load', readyImage);
