/* Left of whom? — interactive demo. No dependency, no build step.
 *
 * 1. Scene explorer: real test photos, the two people's masks, depth maps, a top-down view and
 *    the answers of the trained network (DualHead BERT, probabilities exported from Kaggle).
 * 2. Play: a small network (model.json, trained by scripts/train_demo_model.py) runs here, in JS,
 *    on the top-down geometry only.
 */
"use strict";

const WORDS = ["left", "right", "front", "behind"];
const PHRASE = { left: "to the left of", right: "to the right of", front: "in front of", behind: "behind" };
const C = {
  ink: "#1d2433", ink2: "#5b6475", line: "#e2e7ef", ego: "#257de0", exo: "#f47230",
  egoT: ["#e6f0fc", "#c4dcf8"], exoT: ["#fdebe1", "#fbd2bb"], person: "#1d2433", personA: "#7a8394",
};
const TINT_OF = { left: 0, right: 0, front: 1, behind: 1 };
const $ = (s) => document.querySelector(s);

/* Facing direction on the top-down map (x to the right, z away from the camera).
   Sign convention chosen on the training data (src/leftofwhom/geometry.py). */
const facing = (deg) => { const t = deg * Math.PI / 180; return [-Math.sin(t), Math.cos(t)]; };
const angleOf = (fx, fz) => ((Math.atan2(-fx, fz) * 180 / Math.PI) + 360) % 360;

/* ---------------------------------------------------------------- small network */
function forward(net, x) {
  let h = x.map((v, i) => (v - net.mean[i]) / net.scale[i]);
  for (let l = 0; l < net.W.length; l++) {
    const W = net.W[l], out = net.b[l].slice();
    for (let i = 0; i < h.length; i++) {
      const hi = h[i], row = W[i];
      for (let j = 0; j < out.length; j++) out[j] += hi * row[j];
    }
    h = l < net.W.length - 1 ? out.map(net.activation === "tanh" ? Math.tanh : (z) => Math.max(0, z)) : out;
  }
  const m = Math.max(...h), e = h.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
const inputs = (dx, dz, ta, tb) => {
  const a = ta * Math.PI / 180, b = tb * Math.PI / 180;
  return [dx, dz, Math.sin(a), Math.cos(a), Math.sin(b), Math.cos(b)];
};
const argmax = (p) => p.indexOf(Math.max(...p));

/* ---------------------------------------------------------------- drawing helpers */
function person(ctx, x, y, deg, r, fill, label, scaleZ = -1) {
  const [fx, fz] = facing(deg);
  const dx = fx, dy = fz * scaleZ;            // screen y grows downwards
  const sx = dy, sy = -dx;
  ctx.beginPath();
  ctx.moveTo(x + dx * r * 2.1, y + dy * r * 2.1);
  ctx.lineTo(x + sx * r * 0.75, y + sy * r * 0.75);
  ctx.lineTo(x - sx * r * 0.75, y - sy * r * 0.75);
  ctx.closePath();
  ctx.fillStyle = fill; ctx.strokeStyle = "#fff"; ctx.lineWidth = r * 0.14;
  ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill(); ctx.lineWidth = r * 0.18; ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.font = `700 ${Math.round(r * 1.05)}px Segoe UI, system-ui, sans-serif`;
  ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(label, x, y + 1);
}

function camera(ctx, x, y, s) {
  ctx.fillStyle = C.ink;
  roundRect(ctx, x - s * 1.4, y - s * 0.7, s * 2.8, s * 1.4, s * 0.25); ctx.fill();
  ctx.beginPath(); ctx.moveTo(x - s * 0.5, y - s * 0.7); ctx.lineTo(x + s * 0.5, y - s * 0.7);
  ctx.lineTo(x + s * 0.8, y - s * 1.2); ctx.lineTo(x - s * 0.8, y - s * 1.2); ctx.closePath(); ctx.fill();
  ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x, y, s * 0.42, 0, Math.PI * 2); ctx.fill();
}
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

/* ================================================================= 1. scenes */
const S = { index: [], cache: {}, scene: null, img: null, depth: {}, layer: "photo", order: "01" };

async function loadScene(id) {
  if (!S.cache[id]) {
    const sc = await (await fetch(`scenes/${id}/scene.json`)).json();
    const img = await loadImg(`scenes/${id}/image.jpg`);
    S.cache[id] = { sc, img, depth: {} };
  }
  const c = S.cache[id];
  S.scene = c.sc; S.img = c.img; S.depth = c.depth;
  document.querySelectorAll(".thumbs button").forEach((b) => b.classList.toggle("active", +b.dataset.id === id));
  if (S.layer !== "photo" && !S.scene.depth.includes(S.layer)) setLayer("photo");
  await ensureDepth();
  renderScene();
}
const loadImg = (src) => new Promise((ok, ko) => { const i = new Image(); i.onload = () => ok(i); i.onerror = ko; i.src = src; });
async function ensureDepth() {
  if (S.layer !== "photo" && !S.depth[S.layer]) S.depth[S.layer] = await loadImg(`scenes/${S.scene.id}/depth_${S.layer}.jpg`);
}
function setLayer(l) {
  S.layer = l;
  document.querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b.dataset.layer === l));
}

function renderScene() {
  const sc = S.scene, [w, h] = sc.size, cv = $("#photo"), ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  cv.width = w * dpr; cv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.drawImage(S.layer === "photo" ? S.img : S.depth[S.layer], 0, 0, w, h);
  const ref = S.order === "01" ? 1 : 0;      // the reference person (whose point of view)
  sc.objects.forEach((o, k) => {
    for (const poly of o.polygons) {
      ctx.beginPath(); poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(29,36,51,.85)"; ctx.lineWidth = 5; ctx.stroke();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.2; ctx.stroke();
    }
    const [cx, cy] = o.center;
    ctx.beginPath(); ctx.arc(cx, cy, 15, 0, Math.PI * 2);
    ctx.fillStyle = k === ref ? C.ink : "#fff"; ctx.fill();
    ctx.lineWidth = 2.5; ctx.strokeStyle = k === ref ? "#fff" : C.ink; ctx.stroke();
    ctx.fillStyle = k === ref ? "#fff" : C.ink; ctx.font = "700 16px Segoe UI, system-ui, sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("AB"[k], cx, cy + 1);
    if (S.layer !== "photo") {
      ctx.font = "600 13px Segoe UI, system-ui, sans-serif";
      const t = S.layer === "zoe" ? `${o.depth.toFixed(1)} m` : "";
      if (t) { const tw = ctx.measureText(t).width + 10; ctx.fillStyle = "rgba(255,255,255,.92)";
        roundRect(ctx, cx - tw / 2, cy + 20, tw, 20, 6); ctx.fill(); ctx.fillStyle = C.ink; ctx.fillText(t, cx, cy + 31); }
    }
  });
  const caps = sc.captions.filter(Boolean);
  $("#caption").textContent = caps.length ? `RefCOCO+ captions — A: “${sc.captions[0]}” · B: “${sc.captions[1]}”`
    : "COCO image · test split";
  renderTop(); renderAnswers();
}

function renderTop() {
  const sc = S.scene, svg = $("#top"), W = 320, H = 300, pad = 26;
  const P = sc.objects.map((o) => o.top);           // [x, z]
  const zmax = Math.max(...P.map((p) => p[1])) * 1.18 + 0.2;
  const xmax = Math.max(zmax * 0.75, ...P.map((p) => Math.abs(p[0]) * 1.25));
  const sx = (x) => W / 2 + (x / xmax) * (W / 2 - pad);
  const sz = (z) => H - 34 - (z / zmax) * (H - 34 - pad);
  const ref = S.order === "01" ? 1 : 0;
  let g = `<defs><linearGradient id="fov" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#e9eef5"/><stop offset="1" stop-color="#f7f9fc"/></linearGradient></defs>`;
  // field of view of the image: x = ±z in this frame
  g += `<path d="M${sx(0)},${sz(0)} L${sx(-zmax)},${sz(zmax)} L${sx(zmax)},${sz(zmax)} Z" fill="url(#fov)" stroke="${C.line}"/>`;
  for (let d = 1; d < zmax; d += 1) g += `<text x="${sx(0) + 4}" y="${sz(d) - 3}" font-size="10" fill="${C.ink2}">${d} m</text><line x1="${sx(-0.12)}" x2="${sx(0.12)}" y1="${sz(d)}" y2="${sz(d)}" stroke="${C.ink2}"/>`;
  P.forEach(([x, z], k) => {
    const [fx, fz] = facing(sc.objects[k].orientation), r = 15, cx = sx(x), cy = sz(z);
    const dx = fx, dy = -fz, px = dy, py = -dx;
    const fill = k === ref ? C.person : C.personA;
    g += `<path d="M${cx + dx * r * 2.1},${cy + dy * r * 2.1} L${cx + px * r * .75},${cy + py * r * .75} L${cx - px * r * .75},${cy - py * r * .75}Z" fill="${fill}" stroke="#fff" stroke-width="2"/>`;
    g += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="#fff" stroke-width="2.5"/>`;
    g += `<text x="${cx}" y="${cy + 5}" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">${"AB"[k]}</text>`;
  });
  const cx = sx(0), cy = sz(0) + 12;
  g += `<rect x="${cx - 15}" y="${cy - 8}" width="30" height="16" rx="3" fill="${C.ink}"/><circle cx="${cx}" cy="${cy}" r="5" fill="#fff"/>`;
  g += `<text x="${cx}" y="${cy + 22}" text-anchor="middle" font-size="11" fill="${C.ink2}">camera</text>`;
  svg.innerHTML = g;
}

function renderAnswers() {
  const sc = S.scene, o = S.order, [a, b] = o === "01" ? ["A", "B"] : ["B", "A"];
  for (const view of ["ego", "exo"]) {
    const truth = sc.relations[`${view}_rel${o}`], p = sc.predictions[`${o}_${view}`];
    const pred = WORDS[argmax(p)], who = view === "ego" ? "the camera" : b;
    const valid = WORDS.includes(truth);
    let html = `<h4><span class="swatch ${view}"></span>For ${who}</h4>`;
    html += valid ? `<p class="truth">${a} is <b>${PHRASE[truth]}</b> ${b}</p>`
      : `<p class="truth muted">annotated as “${truth}” (not one of the four directions)</p>`;
    html += `<div class="bars" role="table" aria-label="Model probability for each word">`;
    WORDS.forEach((w, i) => {
      const v = p[i], top = i === argmax(p);
      html += `<span class="w ${w === truth ? "annot" : ""}" role="cell">${w}</span>
        <span class="track" role="cell"><span class="fill" style="width:${(v * 100).toFixed(1)}%;background:${top ? C[view] : C[view + "T"][1]}"></span></span>
        <span class="v" role="cell">${Math.round(v * 100)} %</span>`;
    });
    html += `</div>`;
    if (valid) html += pred === truth ? `<p class="verdict">✓ The model agrees: ${a} is ${PHRASE[pred]} ${b}.</p>`
      : `<p class="verdict bad">✗ The model says ${a} is ${PHRASE[pred]} ${b}.</p>`;
    $(`#ans-${view}`).innerHTML = html;
  }
}

async function initScenes() {
  S.index = await (await fetch("scenes/index.json")).json();
  const th = $("#thumbs");
  S.index.forEach((id) => {
    const bt = document.createElement("button");
    bt.dataset.id = id; bt.setAttribute("role", "listitem"); bt.setAttribute("aria-label", `Scene ${id}`);
    bt.innerHTML = `<img src="scenes/${id}/image.jpg" alt="" loading="lazy">`;
    bt.onclick = () => loadScene(id);
    th.appendChild(bt);
  });
  document.querySelectorAll(".seg").forEach((b) => b.onclick = async () => { setLayer(b.dataset.layer); await ensureDepth(); renderScene(); });
  $("#swap").onclick = () => { S.order = S.order === "01" ? "10" : "01"; renderScene(); };
  await loadScene(S.index[0]);
}

/* ================================================================= 2. play */
const P = { model: null, A: { x: -1.75, z: 0.35, t: 180 }, B: { t: 180 }, rx: 3, rz: 2, drag: null, spin: null };

function mapGeom(cv) {
  const W = cv.width, H = cv.height, padB = 70, padT = 10;
  const plotH = H - padB - padT, plotW = plotH * (P.rx / P.rz);
  const x0 = (W - plotW) / 2;
  return { W, H, x0, y0: padT, plotW, plotH,
    toPx: (x, z) => [x0 + (x + P.rx) / (2 * P.rx) * plotW, padT + (P.rz - z) / (2 * P.rz) * plotH],
    toXZ: (px, py) => [(px - x0) / plotW * 2 * P.rx - P.rx, P.rz - (py - padT) / plotH * 2 * P.rz] };
}

const regionCache = {};
function regionImage(view, cv) {
  const key = `${view}|${P.A.t}|${P.B.t}`;
  if (regionCache[key]) return regionCache[key];
  const g = mapGeom(cv), n = 3, gw = Math.ceil(g.plotW / n), gh = Math.ceil(g.plotH / n);
  const lab = new Uint8Array(gw * gh), net = P.model[view];
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
    const x = (i + 0.5) / gw * 2 * P.rx - P.rx, z = P.rz - (j + 0.5) / gh * 2 * P.rz;
    lab[j * gw + i] = argmax(forward(net, inputs(x, z, P.A.t, P.B.t)));
  }
  const off = document.createElement("canvas"); off.width = gw; off.height = gh;
  const octx = off.getContext("2d"), im = octx.createImageData(gw, gh);
  const tints = (view === "ego" ? C.egoT : C.exoT).map(hex2rgb);
  const sums = WORDS.map(() => [0, 0, 0]);
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
    const k = lab[j * gw + i];
    const edge = (i > 0 && lab[j * gw + i - 1] !== k) || (j > 0 && lab[(j - 1) * gw + i] !== k);
    const c = edge ? [255, 255, 255] : tints[TINT_OF[WORDS[k]]];
    im.data.set([...c, 255], (j * gw + i) * 4);
    const d = Math.hypot(i / gw - 0.5, (j / gh - 0.5) * P.rz / P.rx);
    if (d > 0.22) { sums[k][0] += i; sums[k][1] += j; sums[k][2] += 1; }
  }
  octx.putImageData(im, 0, 0);
  const labels = sums.map(([si, sj, c], k) => c > 40 ? { w: WORDS[k], i: si / c / gw, j: sj / c / gh } : null).filter(Boolean);
  return (regionCache[key] = { off, labels });
}
const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

function drawMap(view) {
  const cv = $(`#map-${view}`), ctx = cv.getContext("2d"), g = mapGeom(cv), R = regionImage(view, cv);
  ctx.clearRect(0, 0, g.W, g.H);
  ctx.imageSmoothingEnabled = true;
  ctx.save(); roundRect(ctx, g.x0, g.y0, g.plotW, g.plotH, 14); ctx.clip();
  ctx.drawImage(R.off, g.x0, g.y0, g.plotW, g.plotH); ctx.restore();
  ctx.font = "500 34px Segoe UI, system-ui, sans-serif"; ctx.fillStyle = C.ink; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  R.labels.forEach((l) => ctx.fillText(l.w, g.x0 + l.i * g.plotW, g.y0 + l.j * g.plotH));
  const [bx, by] = g.toPx(0, 0), [ax, ay] = g.toPx(P.A.x, P.A.z);
  // rotation ring around B
  ctx.beginPath(); ctx.arc(bx, by, 78, 0, Math.PI * 2); ctx.setLineDash([6, 8]);
  ctx.strokeStyle = "rgba(29,36,51,.28)"; ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]);
  person(ctx, bx, by, P.B.t, 28, C.person, "B");
  person(ctx, ax, ay, P.A.t, 24, C.personA, "A");
  camera(ctx, g.W / 2, g.H - 36, 22);
  const p = forward(P.model[view], inputs(P.A.x, P.A.z, P.A.t, P.B.t)), k = argmax(p);
  $(`#read-${view}`).innerHTML = `A is <b>${PHRASE[WORDS[k]]}</b> B<span class="p">${Math.round(p[k] * 100)} % sure</span>`;
}
function drawMaps() { drawMap("ego"); drawMap("exo"); }

function initPlay() {
  ["ego", "exo"].forEach((view) => {
    const cv = $(`#map-${view}`);
    const pos = (e) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]; };
    cv.addEventListener("pointerdown", (e) => {
      const g = mapGeom(cv), [px, py] = pos(e), [ax, ay] = g.toPx(P.A.x, P.A.z), [bx, by] = g.toPx(0, 0);
      const dB = Math.hypot(px - bx, py - by);
      P.drag = Math.hypot(px - ax, py - ay) < 40 ? "A" : dB < 95 ? "B" : "A";
      stopSpin(); cv.setPointerCapture(e.pointerId); move(e);
    });
    const move = (e) => {
      if (!P.drag) return;
      const g = mapGeom(cv), [px, py] = pos(e), [x, z] = g.toXZ(px, py);
      if (P.drag === "A") { P.A.x = Math.max(-P.rx, Math.min(P.rx, x)); P.A.z = Math.max(-P.rz, Math.min(P.rz, z)); }
      else if (Math.hypot(x, z) > 0.05) setB(Math.round(angleOf(x, z) / 5) * 5 % 360);
      drawMaps();
    };
    cv.addEventListener("pointermove", move);
    cv.addEventListener("pointerup", () => (P.drag = null));
    cv.addEventListener("pointercancel", () => (P.drag = null));
  });
  $("#thetaB").oninput = (e) => { stopSpin(); setB(+e.target.value); drawMaps(); };
  $("#thetaA").oninput = (e) => { P.A.t = +e.target.value; $("#thetaA-out").textContent = `${P.A.t}°`; drawMaps(); };
  $("#spin").onclick = () => (P.spin ? stopSpin() : startSpin());
  setB(P.B.t); drawMaps();
}
function setB(t) { P.B.t = t; $("#thetaB").value = t; $("#thetaB-out").textContent = `${t}°`; }
function startSpin() {
  $("#spin").textContent = "■ Stop";
  P.spin = setInterval(() => { setB((P.B.t + 5) % 360); drawMaps(); }, 90);
}
function stopSpin() { if (P.spin) clearInterval(P.spin); P.spin = null; $("#spin").textContent = "▶ Spin B"; }

/* ================================================================= boot */
(async function main() {
  try {
    P.model = await (await fetch("model.json")).json();
    const acc = await fetch("demo_metrics.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (acc) $("#demo-acc").textContent = `${Math.round(acc.ego_rel_acc_test * 100)} % (camera) and ${Math.round(acc.exo_rel_acc_test * 100)} % (B)`;
    initPlay();
  } catch (e) { console.error("play", e); }
  try { await initScenes(); } catch (e) { console.error("scenes", e); }
})();
