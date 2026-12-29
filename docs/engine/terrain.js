// 지형: u16 높이 격자 + 섞임 지도(R 바위, G 모래, B 눈, 나머지 바탕) 4겹 PBR, 절벽은 triplanar, 높이 기반 섞기,
// 물가 젖음·물속 색, 큰 무늬 흔들기(타일 반복 숨김), 가장자리 너머 먼 산/바다(스커트). 사진·내보내기용 알베도 굽기.
import * as T from './three.js';
import { fogPatch, patch } from './shared.js';

const hash = (i, j) => { const s = Math.sin(i * 127.1 + j * 311.7) * 43758.5453; return s - Math.floor(s); };
function noise(x, z) {
  const i = Math.floor(x), j = Math.floor(z), fx = x - i, fz = z - j, u = fx * fx * (3 - 2 * fx), v = fz * fz * (3 - 2 * fz);
  return (hash(i, j) * (1 - u) + hash(i + 1, j) * u) * (1 - v) + (hash(i, j + 1) * (1 - u) + hash(i + 1, j + 1) * u) * v;
}
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export function heightSampler(h, n, S) {
  return (x, z) => {
    const fx = Math.min(Math.max((x / S + 0.5) * (n - 1), 0), n - 1.0001), fz = Math.min(Math.max((z / S + 0.5) * (n - 1), 0), n - 1.0001);
    const c = Math.floor(fx), r = Math.floor(fz), tx = fx - c, tz = fz - r, i = r * n + c;
    return (h[i] * (1 - tx) + h[i + 1] * tx) * (1 - tz) + (h[i + n] * (1 - tx) + h[i + n + 1] * tx) * tz;
  };
}

function grid(h, n, S, step) {
  const m = Math.floor((n - 1) / step) + 1, d = S / (n - 1), pos = new Float32Array(m * m * 3), uv = new Float32Array(m * m * 2);
  for (let r = 0; r < m; r++) for (let c = 0; c < m; c++) {
    const k = r * m + c;
    pos[3 * k] = -S / 2 + c * step * d; pos[3 * k + 1] = h[r * step * n + c * step]; pos[3 * k + 2] = -S / 2 + r * step * d;
    uv[2 * k] = c / (m - 1); uv[2 * k + 1] = 1 - r / (m - 1);
  }
  const idx = new Uint32Array((m - 1) * (m - 1) * 6); let j = 0;
  for (let r = 0; r < m - 1; r++) for (let c = 0; c < m - 1; c++) {
    const a = r * m + c, b = a + 1, e = a + m, f = e + 1;
    idx[j++] = a; idx[j++] = e; idx[j++] = b; idx[j++] = b; idx[j++] = e; idx[j++] = f;
  }
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.BufferAttribute(pos, 3)); g.setAttribute('uv', new T.BufferAttribute(uv, 2)); g.setIndex(new T.BufferAttribute(idx, 1));
  g.computeVertexNormals(); g.computeBoundingSphere(); g.computeBoundingBox();
  return g;
}

// 가장자리 둘레에서 바깥으로 뻗는 고리: 땅이면 먼 산으로 올라가고, 물이면 물 밑으로 내려가 바다가 지평선까지 열림
function skirt(h, n, S, H, W, seed, step) {
  const pts = [], d = S / (n - 1);
  for (let c = 0; c < n - 1; c += step) pts.push([0, c]);
  for (let r = 0; r < n - 1; r += step) pts.push([r, n - 1]);
  for (let c = n - 1; c > 0; c -= step) pts.push([n - 1, c]);
  for (let r = n - 1; r > 0; r -= step) pts.push([r, 0]);
  const P = pts.length, J = 18, wl = W ?? -1e9;
  const land0 = pts.map(([r, c]) => sstep(wl - 1, wl + 2, h[r * n + c])), land = land0.map((_, p) => {
    let s = 0; for (let k = -12; k <= 12; k++) s += land0[(p + k + P) % P]; return s / 25;
  });
  const pos = new Float32Array(P * (J + 1) * 3);
  for (let p = 0; p < P; p++) {
    const [r, c] = pts[p], bx = -S / 2 + c * d, bz = -S / 2 + r * d, bh = h[r * n + c], L = Math.hypot(bx, bz), dx = bx / L, dz = bz / L;
    for (let j = 0; j <= J; j++) {
      const dist = j === 0 ? 0 : S * 0.03 * (Math.pow(1.4, j) - 1), x = bx + dx * dist, z = bz + dz * dist;
      const f = sstep(0, S * 0.5, dist), g = sstep(S * 0.1, S * 2.5, dist);
      const nz = noise(x * 0.004 + seed * 3.1, z * 0.004) * 0.65 + noise(x * 0.012, z * 0.012 - seed) * 0.35;
      const hill = Math.max(bh, wl + 2) + H * (0.15 + 1.9 * nz * nz) * g;
      const sea = (W ?? bh) - 4 - 14 * f;
      const k = 3 * (p * (J + 1) + j);
      pos[k] = x; pos[k + 1] = j === 0 ? bh : bh + (hill * land[p] + sea * (1 - land[p]) - bh) * f; pos[k + 2] = z;
    }
  }
  const idx = [];
  for (let p = 0; p < P; p++) for (let j = 0; j < J; j++) {
    const a = p * (J + 1) + j, b = ((p + 1) % P) * (J + 1) + j;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(pos, 3)); g.setIndex(idx);
  g.computeVertexNormals(); g.computeBoundingSphere();
  return g;
}

const PARS_V = `varying vec3 vTW; varying vec3 vTN;`;
const BODY_V = `vTW = (modelMatrix * vec4(transformed, 1.0)).xyz; vTN = normalize(mat3(modelMatrix) * objectNormal);`;
const PARS_F = `
uniform sampler2D tSplat; uniform sampler2D tDiff[4]; uniform sampler2D tNor[4]; uniform sampler2D tRgh[4];
uniform vec4 uTile; uniform float uSize, uWater, uHasWater;
varying vec3 vTW; varying vec3 vTN;
float tLum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
vec3 tTop(vec3 tn, vec3 N) { return normalize(vec3(tn.x + N.x, abs(tn.z) * N.y, tn.y + N.z)); }
float tHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float tNoise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(tHash(i), tHash(i + vec2(1.0, 0.0)), f.x), mix(tHash(i + vec2(0.0, 1.0)), tHash(i + vec2(1.0, 1.0)), f.x), f.y); }`;
const BODY_F = `
vec3 tN0 = normalize(vTN);
vec3 tSp = texture2D(tSplat, clamp(vec2(vTW.x / uSize + 0.5, 0.5 - vTW.z / uSize), 0.0, 1.0)).rgb;   // 그림은 위아래 뒤집혀 올라감(imageOrientation flipY): 1행 = z -S/2
vec4 tW; tW.y = max(tSp.r, smoothstep(0.24, 0.40, 1.0 - tN0.y));   // 가파른 면(약 37도부터)은 늘어나지 않는 삼면 투영 바위로
tW.z = tSp.g * (1.0 - tW.y); tW.w = tSp.b * (1.0 - tW.y); tW.x = max(0.0, 1.0 - tW.y - tW.z - tW.w);
vec2 tU0 = vTW.xz / uTile.x, tU2 = vTW.xz / uTile.z, tU3 = vTW.xz / uTile.w;
vec3 tC0 = mix(texture2D(tDiff[0], tU0).rgb, texture2D(tDiff[0], tU0 * 0.137).rgb, 0.35);
vec3 tC2 = mix(texture2D(tDiff[2], tU2).rgb, texture2D(tDiff[2], tU2 * 0.137).rgb, 0.35);
vec3 tC3 = texture2D(tDiff[3], tU3).rgb;
vec3 tB = pow(abs(tN0), vec3(4.0)); tB /= (tB.x + tB.y + tB.z);
vec2 tUx = vTW.zy / uTile.y, tUy = vTW.xz / uTile.y, tUz = vTW.xy / uTile.y;
vec3 tC1 = texture2D(tDiff[1], tUx).rgb * tB.x + texture2D(tDiff[1], tUy).rgb * tB.y + texture2D(tDiff[1], tUz).rgb * tB.z;
tC1 = mix(tC1, texture2D(tDiff[1], tUx * 0.29 + 0.37).rgb * tB.x + texture2D(tDiff[1], tUy * 0.29 + 0.37).rgb * tB.y + texture2D(tDiff[1], tUz * 0.29 + 0.37).rgb * tB.z, 0.45);
vec4 tWW = tW * (0.3 + vec4(tLum(tC0), tLum(tC1), tLum(tC2), tLum(tC3)));
float tMx = max(max(tWW.x, tWW.y), max(tWW.z, tWW.w));
tWW = max(tWW - tMx + 0.16, 0.0) * step(0.002, tW); tWW /= max(tWW.x + tWW.y + tWW.z + tWW.w, 1e-4);
vec3 tAlb = tC0 * tWW.x + tC1 * tWW.y + tC2 * tWW.z + tC3 * tWW.w;
float tRough = texture2D(tRgh[0], tU0).g * tWW.x + texture2D(tRgh[2], tU2).g * tWW.z + texture2D(tRgh[3], tU3).g * tWW.w
  + (texture2D(tRgh[1], tUx).g * tB.x + texture2D(tRgh[1], tUy).g * tB.y + texture2D(tRgh[1], tUz).g * tB.z) * tWW.y;
vec3 tnx = texture2D(tNor[1], tUx).xyz * 2.0 - 1.0, tny = texture2D(tNor[1], tUy).xyz * 2.0 - 1.0, tnz = texture2D(tNor[1], tUz).xyz * 2.0 - 1.0;
tnx = vec3(tnx.xy + tN0.zy, abs(tnx.z) * tN0.x); tny = vec3(tny.xy + tN0.xz, abs(tny.z) * tN0.y); tnz = vec3(tnz.xy + tN0.xy, abs(tnz.z) * tN0.z);
vec3 tNr = normalize(tnx.zyx * tB.x + tny.xzy * tB.y + tnz.xyz * tB.z);
vec3 tNf = normalize(tTop(texture2D(tNor[0], tU0).xyz * 2.0 - 1.0, tN0) * tWW.x + tNr * tWW.y
  + tTop(texture2D(tNor[2], tU2).xyz * 2.0 - 1.0, tN0) * tWW.z + tTop(texture2D(tNor[3], tU3).xyz * 2.0 - 1.0, tN0) * tWW.w);
tAlb *= 0.8 + 0.4 * (tNoise(vTW.xz * 0.031) * 0.6 + tNoise(vTW.xz * 0.12) * 0.4);
float tWet = uHasWater * smoothstep(uWater + 1.6, uWater + 0.15, vTW.y);
tAlb *= 1.0 - 0.45 * tWet; tRough = mix(tRough, 0.12, tWet);
if (uHasWater > 0.5 && vTW.y < uWater) tAlb *= exp(-(uWater - vTW.y) * vec3(1.0, 0.36, 0.26)) * 0.8;
#ifdef T_BAKE
gl_FragColor = vec4(pow(clamp(tAlb, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0); return;
#endif
diffuseColor.rgb *= tAlb;`;

function terrainMaterial(U, bake) {
  const m = new T.MeshStandardMaterial({ roughness: 1, metalness: 0 });
  if (bake) m.defines = { T_BAKE: '' };
  patch(m, bake ? 'terrain-bake' : 'terrain', sh => {
    Object.assign(sh.uniforms, U);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\n' + PARS_V).replace('#include <begin_vertex>', '#include <begin_vertex>\n' + BODY_V);
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\n' + PARS_F).replace('#include <map_fragment>', BODY_F)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = clamp(tRough, 0.04, 1.0);')
      .replace('#include <normal_fragment_maps>', 'normal = normalize((viewMatrix * vec4(tNf, 0.0)).xyz);');
  });
  return bake ? m : fogPatch(m);
}

export async function buildTerrain(sc, eng) {
  const t = sc.terrain, S = sc.size, n = t.n, W = sc.water ? sc.water.level : null;
  const step = eng.hi ? 1 : 2, max = eng.hi ? 0 : 1024;
  const [buf, splat, ...maps] = await Promise.all([
    fetch(eng.urlOf(t.height)).then(r => { if (!r.ok) throw new Error('높이 지도 없음'); return r.arrayBuffer(); }),
    eng.tex(t.splat, { max: 0 }),
    ...t.layers.flatMap(L => [eng.tex(L.diff, { srgb: true, max }), eng.tex(L.nor, { max }), eng.tex(L.rough, { max })]),
  ]);
  splat.wrapS = splat.wrapT = T.ClampToEdgeWrapping; splat.anisotropy = 1;
  const u16 = new Uint16Array(buf), h = new Float32Array(n * n), k = (t.max - t.min) / 65535;
  for (let i = 0; i < n * n; i++) h[i] = t.min + u16[i] * k;
  const U = {
    tSplat: { value: splat }, tDiff: { value: [0, 3, 6, 9].map(i => maps[i]) }, tNor: { value: [1, 4, 7, 10].map(i => maps[i]) },
    tRgh: { value: [2, 5, 8, 11].map(i => maps[i]) }, uTile: { value: new T.Vector4(...t.layers.map(L => L.tile || 4)) },
    uSize: { value: S }, uWater: { value: W ?? -1e4 }, uHasWater: { value: W == null ? 0 : 1 },
  };
  const geo = grid(h, n, S, step), mat = terrainMaterial(U, false);
  const mesh = new T.Mesh(geo, mat); mesh.receiveShadow = true; mesh.castShadow = eng.hi; mesh.name = 'terrain';
  const sk = new T.Mesh(skirt(h, n, S, (t.skirt && t.skirt.height) || 20, W, (t.skirt && t.skirt.seed) || 1, step), mat);
  sk.receiveShadow = true; sk.name = 'terrain-skirt';
  eng.scene.add(mesh, sk);
  let baked = null;
  async function bake(size = 2048) {   // 위에서 내려다본 알베도(sRGB) -> CanvasTexture (경로추적 사진·GLB 내보내기용)
    if (baked) return baked;
    const r = eng.renderer, rt = new T.WebGLRenderTarget(size, size), cam = new T.OrthographicCamera(-S / 2, S / 2, S / 2, -S / 2, 1, 4000);
    cam.position.set(0, 2000, 0); cam.up.set(0, 0, -1); cam.lookAt(0, 0, 0);
    const s = new T.Scene(), bm = terrainMaterial(U, true); s.add(new T.Mesh(geo, bm));
    const prev = r.getRenderTarget(); r.setRenderTarget(rt); r.clear(); r.render(s, cam); r.setRenderTarget(prev);
    const px = new Uint8Array(size * size * 4); r.readRenderTargetPixels(rt, 0, 0, size, size, px);
    const cv = document.createElement('canvas'); cv.width = cv.height = size; const cx = cv.getContext('2d'), im = cx.createImageData(size, size);
    for (let y = 0; y < size; y++) im.data.set(px.subarray((size - 1 - y) * size * 4, (size - y) * size * 4), y * size * 4);
    cx.putImageData(im, 0, 0); rt.dispose(); bm.dispose();
    baked = new T.CanvasTexture(cv); baked.colorSpace = T.SRGBColorSpace; baked.anisotropy = 8;
    let a = [0, 0, 0]; for (let i = 0; i < px.length; i += 4 * 97) for (let c = 0; c < 3; c++) a[c] += Math.pow(px[i + c] / 255, 2.2);
    baked.userData.mean = a.map(v => v / (px.length / (4 * 97)));
    return baked;
  }
  return { mesh, skirt: sk, geometry: geo, heightAt: heightSampler(h, n, S), size: S, water: W, uniforms: U, layers: t.layers, maps, bake };
}
