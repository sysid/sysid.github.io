// One line through the 15 000 stipple points of 2002_processed.svg. The points themselves stay
// invisible: the pen draws the closed tour until the car appears, then goes round again and erases
// it. It never stops. Colours come from the site's --ink and --accent, so dark mode follows by itself.
(async () => {
  const canvas = document.getElementById("thread");
  const src = new URL("2002_processed.svg", document.currentScript.src);

  const LAP = 90 / 1.6, T = 2 * LAP; // seconds
  const HEIGHT = 550, PAD = 24; // SVG canvas height (the y flip of its transform), margin around the drawing

  const res = await fetch(src);
  if (!res.ok) throw new Error(`${src}: HTTP ${res.status}`);
  const d = (await res.text()).match(/\bd="([^"]+)"/)?.[1];
  if (!d) throw new Error(`${src}: no path data`);

  // The file wraps lines right after commas, so whitespace is not a safe pair separator.
  const P = [];
  let x = 0, y = 0;
  for (const [, dx, dy] of d.matchAll(/(-?\d+),\s*(-?\d+)/g)) { x += +dx; y += +dy; P.push([x, HEIGHT - y]); }
  P.pop(); // the last vertex repeats the first
  const N = P.length;

  const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
  const minX = Math.min(...xs), minY = Math.min(...ys);
  const VB = [minX - PAD, minY - PAD, Math.max(...xs) - minX + 2 * PAD, Math.max(...ys) - minY + 2 * PAD];

  // Arc length at each point, so the pen keeps one speed along the line. By point index
  // it would race through the sparse background and crawl through the shadows.
  const CUM = [0];
  for (let i = 0; i < N; i++) { const a = P[i], b = P[(i + 1) % N]; CUM.push(CUM[i] + Math.hypot(a[0] - b[0], a[1] - b[1])); }
  // fractional point index at fraction f of the tour's length
  const indexAt = f => {
    const s = f * CUM[N]; let lo = 0, hi = N;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (CUM[m] <= s) lo = m; else hi = m; }
    return lo + (s - CUM[lo]) / (CUM[hi] - CUM[lo]);
  };
  // position at a fractional point index; index N is point 0 again, which is what closes the loop
  const at = i => { const k = Math.floor(i), f = i - k, a = P[k % N], b = P[(k + 1) % N]; return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]; };

  const ctx = canvas.getContext("2d");
  let w = 0, h = 0, s = 1, ox = 0, oy = 0, visible = false;
  const fit = () => {
    const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
    canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
    w = r.width; h = r.height;
    s = Math.min(w / VB[2], h / VB[3]);
    ox = (w - VB[2] * s) / 2 - VB[0] * s;
    oy = (h - VB[3] * s) / 2 - VB[1] * s;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  new ResizeObserver(fit).observe(canvas); fit();
  new IntersectionObserver(e => { visible = e[0].isIntersecting; }).observe(canvas);
  const X = x => ox + x * s, Y = y => oy + y * s;
  const token = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function paint(t) {
    // the stretch of tour on screen, as point indices, and where the pen is
    const drawing = t < LAP;
    const tip = indexAt((drawing ? t : t - LAP) / LAP);
    const lo = drawing ? 0 : tip, hi = drawing ? tip : N;
    const ink = token("--ink");
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = ink; ctx.lineWidth = .8; ctx.lineJoin = "round"; ctx.beginPath();
    const a = at(lo); ctx.moveTo(X(a[0]), Y(a[1]));
    for (let i = Math.floor(lo) + 1; i < hi; i++) { const p = P[i % N]; ctx.lineTo(X(p[0]), Y(p[1])); }
    const b = at(hi); ctx.lineTo(X(b[0]), Y(b[1]));
    ctx.stroke();
    const p = at(tip); ctx.fillStyle = token("--accent"); ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 3.5, 0, 7); ctx.fill();
  }

  // reduced motion gets a still of the half-drawn line
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let t = reduced ? LAP * .6 : 0, last = performance.now();
  const loop = now => {
    const dt = Math.min(.05, (now - last) / 1000); last = now;
    // the clock runs only while on screen, so the pen starts when someone can see it
    if (visible) { if (!reduced) t = (t + dt) % T; paint(t); }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
})();
