// 만드는 동안 보이는 홀로그램 (대표 12-29 'tripo처럼 만드는 과정을 홀로그램으로, 배경이든 물체든').
// 물체: 고른 그림의 윤곽을 빛 그물로 세워(가장자리에서 멀수록 볼록, 밝은 곳은 앞으로) 좌우로 돌리고, 흩어진 빛 알갱이가 진행만큼 날아와 붙음.
// 그림이 없으면(그림 4장 그리는 중) 둥근 덩어리. 배경: 지형 그물이 진행만큼 솟아오르며 돎. 캔버스 2D 하나, 따로 받을 것 없음.
// 쓰기: const h = holo(canvas); h.start({ img, scene }); h.set(0~1); h.stop();
window.holo = (cv) => {
  const N = 60, g = cv.getContext('2d'), rnd = (s) => { const x = Math.sin(s * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
  let cells = [], p = 0, shown = 0, raf = 0, t0 = 0, scene = false, run = 0;
  const dust = Array.from({ length: 48 }, (_, i) => [rnd(i + 50), rnd(i + 90), rnd(i + 130)]);   // 빛기둥 속 떠오르는 금가루
  // 색: Dominion 메탈 골드 (gold #D4AF5A, gold-hi #F5E2A8, gold-lo #8A6A2B)
  async function mask(src) {   // 칸마다 -1 = 밖, 0~1 = 안(밝기)
    const m = new Float32Array(N * N).fill(-1);
    if (scene || !src) { for (let q = 0; q < N * N; q++) if (scene || Math.hypot(q % N - N / 2 + .5, (q / N | 0) - N / 2 + .5) < N * .36) m[q] = .6; return m; }
    const im = new Image(); im.src = src; await im.decode();
    const c = document.createElement('canvas'); c.width = c.height = N;
    const x = c.getContext('2d', { willReadFrequently: true }), k = N / Math.max(im.width, im.height), w = im.width * k, h = im.height * k;
    x.drawImage(im, (N - w) / 2, (N - h) / 2, w, h);
    const d = x.getImageData(0, 0, N, N).data, i0 = Math.ceil((N - w) / 2), j0 = Math.ceil((N - h) / 2), i1 = Math.floor((N + w) / 2) - 1, j1 = Math.floor((N + h) / 2) - 1;
    const bg = [0, 1, 2].map((ch) => [[i0, j0], [i1, j0], [i0, j1], [i1, j1]].reduce((s, [i, j]) => s + d[(j * N + i) * 4 + ch], 0) / 4);   // 네 귀퉁이 = 바탕색
    let n = 0, all = 0; const lum = new Float32Array(N * N), fg = new Uint8Array(N * N);
    for (let q = 0; q < N * N; q++) { const o = q * 4; if (d[o + 3] < 30) continue; all++; lum[q] = (d[o] * .3 + d[o + 1] * .59 + d[o + 2] * .11) / 255; if (Math.hypot(d[o] - bg[0], d[o + 1] - bg[1], d[o + 2] - bg[2]) > 40) { fg[q] = 1; n++; } }
    const plain = n > all * .03 && n < all * .92;   // 바탕이 고르지 않은 사진이면 그림 전체를 판으로
    for (let q = 0; q < N * N; q++) if (d[q * 4 + 3] >= 30 && (fg[q] || !plain)) m[q] = lum[q];
    return m;
  }
  function build(m) {   // 가장자리까지 거리(두 번 훑기)로 볼록함
    const d = new Float32Array(N * N); for (let q = 0; q < N * N; q++) d[q] = m[q] >= 0 ? 99 : 0;
    for (let q = 0; q < N * N; q++) if (d[q]) d[q] = Math.min(d[q], (q % N ? d[q - 1] : 0) + 1, (q >= N ? d[q - N] : 0) + 1);
    for (let q = N * N - 1; q >= 0; q--) if (d[q]) d[q] = Math.min(d[q], (q % N < N - 1 ? d[q + 1] : 0) + 1, (q < N * N - N ? d[q + N] : 0) + 1);
    cells = Array.from(m, (l, q) => l < 0 ? null : { u: (q % N) / (N - 1) - .5, v: .5 - (q / N | 0) / (N - 1), z: scene ? 0 : Math.sqrt(Math.min(d[q], 12) / 12) * .3 + (l - .5) * .06, l, r: rnd(q + 1) * .9,
      s: [(rnd(q + 7) - .5) * 3, (rnd(q + 9) - .5) * 3, (rnd(q + 11) - .5) * 3] });
  }
  const P = new Float32Array(N * N * 3);
  function frame(now) {
    raf = requestAnimationFrame(frame);
    const r = Math.min(2, devicePixelRatio || 1), W = Math.round(cv.clientWidth * r), H = Math.round(cv.clientHeight * r);
    if (!W || !H) return; if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const t = (now - t0) / 1000; shown += (Math.max(p, Math.min(.45, .08 + t / 80)) - shown) * .04;   // 진행이 멈춰 있어도 천천히 모임
    const a = scene ? t * .15 : Math.sin(t * .55) * .85, ca = Math.cos(a), sa = Math.sin(a), tl = scene ? .6 : .06, ct = Math.cos(tl), st = Math.sin(tl);
    const S = Math.min(W, H) * (scene ? 1 : 1), cx = W / 2, cy = H * (scene ? .56 : .46), amp = .15 + .85 * shown, scan = cy + Math.sin(t * 1.4) * S * .42;
    g.clearRect(0, 0, W, H); g.globalCompositeOperation = 'lighter';
    if (!scene) {   // 받침에서 위로 퍼지는 빛기둥
      const by = cy + S * .43, lc = g.createLinearGradient(0, by, 0, by - S * .95); lc.addColorStop(0, 'rgba(212,175,90,.18)'); lc.addColorStop(.6, 'rgba(212,175,90,.05)'); lc.addColorStop(1, 'rgba(212,175,90,0)');
      g.fillStyle = lc; g.beginPath(); g.moveTo(cx - S * .4, by); g.lineTo(cx - S * .5, by - S * .95); g.lineTo(cx + S * .5, by - S * .95); g.lineTo(cx + S * .4, by); g.fill();
      g.fillStyle = 'rgb(245,226,168)';
      for (const [a0, a1, a2] of dust) { const k = (t * .05 * (.5 + a1) + a2) % 1, w = .4 + .1 * k; g.globalAlpha = Math.sin(k * Math.PI) * (.35 + .4 * Math.max(0, Math.sin(t * 3 + a0 * 40))); const s = (.8 + a1 * 1.4) * r; g.fillRect(cx + (a0 - .5) * 2 * S * w, by - k * S * .95, s, s); }
      g.globalAlpha = 1;
    }
    for (let q = 0; q < N * N; q++) {
      const c = cells[q]; if (!c || c.r > shown + .15) { P[q * 3 + 2] = -1; continue; }
      let x = c.u, y = c.v, z = c.z;
      if (scene) { y = (Math.sin(c.u * 7.1 + 1.3) * Math.cos(c.v * 5.3 + .4) * .5 + Math.sin(c.u * 15 + c.v * 11) * .16 + Math.cos(c.v * 19 - c.u * 4) * .07) * amp * .3; z = c.v; }
      const k = Math.min(1, (shown + .15 - c.r) / .15), e = 1 - (1 - k) ** 3;   // 0 = 멀리 흩어짐, 1 = 제자리
      x += (c.s[0] - x) * (1 - e); y += (c.s[1] - y) * (1 - e); z += (c.s[2] - z) * (1 - e);
      const X = x * ca + z * sa, Z = -x * sa + z * ca, Y = y * ct - Z * st, Z2 = y * st + Z * ct, f = 2.4 / (2.4 + Z2);
      P[q * 3] = cx + X * S * f; P[q * 3 + 1] = cy - Y * S * f; P[q * 3 + 2] = k < 1 ? .55 * k : .45 + .5 * c.l;
    }
    g.lineWidth = r; g.strokeStyle = `rgba(212,175,90,${.26 + .04 * Math.sin(t * 7)})`; g.beginPath();   // 그물: 제자리에 붙은 이웃끼리
    for (let q = 0; q < N * N; q++) { if (!cells[q] || cells[q].r > shown) continue;
      for (const o of [q % N < N - 1 ? q + 1 : -1, q + N < N * N ? q + N : -1]) if (o >= 0 && cells[o] && cells[o].r <= shown) { g.moveTo(P[q * 3], P[q * 3 + 1]); g.lineTo(P[o * 3], P[o * 3 + 1]); } }
    g.stroke(); g.fillStyle = 'rgb(247,232,184)';
    const dot = (scene ? 1.3 : 1.7) * r;
    for (let q = 0; q < N * N; q++) { const al = P[q * 3 + 2]; if (al < 0) continue; g.globalAlpha = Math.min(1, al + Math.max(0, 1 - Math.abs(P[q * 3 + 1] - scan) / (14 * r)) * .7); g.fillRect(P[q * 3] - dot / 2, P[q * 3 + 1] - dot / 2, dot, dot); }
    g.globalAlpha = .55 + .1 * Math.sin(t * 9); const lg = g.createLinearGradient(0, 0, W, 0);   // 훑는 빛줄
    lg.addColorStop(0, 'rgba(138,106,43,0)'); lg.addColorStop(.3, 'rgba(212,175,90,.6)'); lg.addColorStop(.5, 'rgba(255,248,225,.95)'); lg.addColorStop(.7, 'rgba(212,175,90,.6)'); lg.addColorStop(1, 'rgba(138,106,43,0)'); g.fillStyle = lg; g.fillRect(0, scan - r, W, 2 * r);
    const sb = g.createLinearGradient(0, scan - 26 * r, 0, scan + 26 * r); sb.addColorStop(0, 'rgba(212,175,90,0)'); sb.addColorStop(.5, 'rgba(212,175,90,.09)'); sb.addColorStop(1, 'rgba(212,175,90,0)');
    g.globalAlpha = 1; g.fillStyle = sb; g.fillRect(0, scan - 26 * r, W, 52 * r);
    if (!scene) {   // 받침: 금빛 고리와 도는 눈금
      g.globalAlpha = .7; g.strokeStyle = 'rgba(212,175,90,.8)'; g.lineWidth = 1.2 * r; g.beginPath(); g.ellipse(cx, cy + S * .43, S * .4, S * .065, 0, 0, Math.PI * 2); g.stroke();
      g.setLineDash([3 * r, 9 * r]); g.lineDashOffset = -t * 30 * r; g.beginPath(); g.ellipse(cx, cy + S * .43, S * .46, S * .08, 0, 0, Math.PI * 2); g.stroke(); g.setLineDash([]);
      g.globalAlpha = .35; g.lineWidth = .8 * r; g.beginPath(); g.ellipse(cx, cy + S * .43, S * .34, S * .052, 0, 0, Math.PI * 2); g.stroke();
      g.globalAlpha = .9; g.fillStyle = 'rgb(245,226,168)';   // 고리 위를 도는 금빛 마름모 넷
      for (let i = 0; i < 4; i++) { const an = t * .5 + i * Math.PI / 2, x = cx + Math.cos(an) * S * .46, y = cy + S * .43 + Math.sin(an) * S * .08, d = (2.6 + 1.4 * Math.sin(an)) * r; g.beginPath(); g.moveTo(x, y - d); g.lineTo(x + d * .7, y); g.lineTo(x, y + d); g.lineTo(x - d * .7, y); g.fill(); }
    }
    g.globalCompositeOperation = 'source-over'; g.globalAlpha = .8; g.fillStyle = 'rgb(212,175,90)';   // 이름표
    g.font = `600 ${10.5 * r}px Cinzel, 'Times New Roman', serif`; if ('letterSpacing' in g) g.letterSpacing = `${3.5 * r}px`;
    g.fillText(scene ? 'DOMINION · WORLD FORGING' : 'DOMINION · FORGING', 16 * r, 24 * r);
    g.globalAlpha = 1; g.globalCompositeOperation = 'source-over';
  }
  return {
    async start({ img, scene: sc = false } = {}) {
      const my = ++run; cancelAnimationFrame(raf); scene = sc; p = 0; shown = 0; t0 = performance.now();
      const m = await mask(img).catch(() => mask(null)); if (my !== run) return;
      build(m); raf = requestAnimationFrame(frame);
    },
    set(v) { p = Math.max(p, Math.min(1, v)); },
    stop() { run++; cancelAnimationFrame(raf); raf = 0; g.clearRect(0, 0, cv.width, cv.height); },
  };
};
