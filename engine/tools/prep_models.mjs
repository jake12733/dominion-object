// 자산 한 번 손질(웹용 GLB): 가운데 맞추기(바닥 y=0), 나뭇잎 솎기(+크기 보정), 줄기·바위 단순화, 그림 1K WebP, meshopt 압축.
// 쓰기: node prep_models.mjs <폴리헤이븐 캐시> <blender_prep 작업 폴더> <출력: docs/assets/models>
// 도구: gltf-transform (MIT), meshoptimizer (MIT), sharp (Apache-2.0)
import fs from 'node:fs';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { flatten, clearNodeTransform, getBounds, transformMesh, weld, simplifyPrimitive, dedup, prune, textureCompress, meshopt, join } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder, MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';

const [cache, prep, outDir, only] = process.argv.slice(2);
await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
const man = JSON.parse(fs.readFileSync(path.join(cache, 'assets.json'), 'utf8'));
const src = role => path.join(cache, man.models[role].file);

// id: [원본, 변종으로 나눌지, 나뭇잎 목표 면 수(변종당), 나머지 단순화 비율]
const JOBS = {
  tree: [src('tree'), true, 300000, 0.25], pine: [src('pine'), true, 320000, 0.25],
  grass: [src('grass'), true, 0, 1], fern: [src('fern'), true, 0, 1], shrub_a: [src('shrub_a'), true, 0, 1], shrub_b: [src('shrub_b'), true, 0, 0.6],
  rocks: [src('rocks'), true, 0, 0.3], boulder: [src('boulder'), false, 0, 0.12], cliff_a: [src('cliff_a'), false, 0, 0.6], cliff_b: [src('cliff_b'), false, 0, 0.5],
  stump: [src('stump'), false, 0, 0.3], log: [src('log'), false, 0, 0.2], firepit: [src('firepit'), false, 0, 1], table: [src('table'), false, 0, 1],
  lantern: [src('lantern'), false, 0, 0.35], ship: [src('ship'), false, 0, 0.6], barrels: [src('barrels'), false, 0, 0.6], crate: [src('crate'), false, 0, 1],
  castle: [path.join(prep, 'castle.glb'), false, 0, 1], lighthouse: [path.join(prep, 'lighthouse.glb'), false, 0, 1],
};
const LEAF = /leaf|leaves|twig|needle|foliage/i;
const tris = p => (p.getIndices() ? p.getIndices().getCount() : p.getAttribute('POSITION').getCount()) / 3;

function rand(seed) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296); }

// 나뭇잎 솎기: 위치가 이어진 잎 덩어리(섬)를 찾아 일부만 남기고, 남긴 섬은 제자리에서 키워 잎 면적을 대략 유지
// (개선) 큰 섬(가지, 대각선 > small m)은 그대로 두고 작은 섬만 솎음, 키우는 배율은 최대 3배(잎 면적 유지)
function thin(prim, target, rnd, small) {
  const pa = prim.getAttribute('POSITION'), pos = pa.getArray(), ia = prim.getIndices(), idx = ia.getArray();
  const n = pa.getCount(), nt = idx.length / 3; if (nt <= target) return;
  const map = new Map(), wid = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const k = Math.round(pos[3 * i] * 2e3) * 73856093 ^ Math.round(pos[3 * i + 1] * 2e3) * 19349663 ^ Math.round(pos[3 * i + 2] * 2e3) * 83492791;
    let v = map.get(k); if (v === undefined) { v = map.size; map.set(k, v); } wid[i] = v;
  }
  const par = new Int32Array(map.size); for (let i = 0; i < par.length; i++) par[i] = i;
  const find = x => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
  for (let t = 0; t < nt; t++) {
    const a = find(wid[idx[3 * t]]);
    for (const j of [1, 2]) { const b = find(wid[idx[3 * t + j]]); if (a !== b) par[b] = a; }
  }
  const keep = new Map(), cen = new Map(), tc = new Map();
  for (let i = 0; i < n; i++) {
    const r = find(wid[i]); let c = cen.get(r); if (!c) cen.set(r, c = [0, 0, 0, 0, 1e9, -1e9, 1e9, -1e9, 1e9, -1e9]);
    for (let k = 0; k < 3; k++) { const v = pos[3 * i + k]; c[k] += v; c[4 + 2 * k] = Math.min(c[4 + 2 * k], v); c[5 + 2 * k] = Math.max(c[5 + 2 * k], v); } c[3]++;
  }
  for (let t = 0; t < nt; t++) { const r = find(wid[idx[3 * t]]); tc.set(r, (tc.get(r) || 0) + 1); }
  const big = r => { const c = cen.get(r); return Math.hypot(c[5] - c[4], c[7] - c[6], c[9] - c[8]) > small; };
  let tBig = 0, tSmall = 0; for (const [r, k] of tc) (big(r) ? (tBig += k) : (tSmall += k));
  const f = Math.min(1, Math.max(0.02, (target - tBig) / Math.max(1, tSmall))), s = Math.min(3, Math.pow(1 / f, 0.5));
  for (const r of cen.keys()) keep.set(r, big(r) ? 2 : (rnd() < f ? 1 : 0));
  const out = [];
  for (let t = 0; t < nt; t++) if (keep.get(find(wid[idx[3 * t]]))) out.push(idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]);
  const np = pos.slice();
  for (let i = 0; i < n; i++) {
    const r = find(wid[i]); if (keep.get(r) !== 1) continue; const c = cen.get(r);
    for (let k = 0; k < 3; k++) np[3 * i + k] = c[k] / c[3] + (pos[3 * i + k] - c[k] / c[3]) * s;
  }
  pa.setArray(np);
  ia.setArray(np.length / 3 > 65535 ? new Uint32Array(out) : new Uint16Array(out));
  return { islands: cen.size, bigTris: tBig, kept: out.length / 3, f: +f.toFixed(3), scale: +s.toFixed(2) };
}

function center(doc, nodes, meshOf) {
  const b = getBounds(nodes.length === 1 ? nodes[0] : doc.getRoot().listScenes()[0]);
  const m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -(b.min[0] + b.max[0]) / 2, -b.min[1], -(b.min[2] + b.max[2]) / 2, 1];
  for (const nd of nodes) transformMesh(meshOf(nd), m);
  return [0, 1, 2].map(i => +(b.max[i] - b.min[i]).toFixed(2));
}

fs.mkdirSync(outDir, { recursive: true });
const stats = {};
const stats0 = fs.existsSync(path.join(prep, 'models.json')) ? JSON.parse(fs.readFileSync(path.join(prep, 'models.json'), 'utf8')) : {};
for (const [id, [file, variants, leafTarget, ratio]] of Object.entries(JOBS)) {
  if (only && !only.split(',').includes(id)) { if (stats0[id]) stats[id] = stats0[id]; continue; }
  const t0 = Date.now(), doc = await io.read(file), rnd = rand(7);
  await doc.transform(flatten(), dedup());
  const nodes = doc.getRoot().listNodes().filter(n => n.getMesh());
  for (const nd of nodes) clearNodeTransform(nd);
  const sizes = variants ? nodes.map(nd => center(doc, [nd], n => n.getMesh())) : [center(doc, nodes, n => n.getMesh())];   // 솞기 전에 가운데 맞춤(빌보드와 같은 기준)
  const notes = [];
  for (const mesh of doc.getRoot().listMeshes()) for (const prim of mesh.listPrimitives()) {
    const mat = prim.getMaterial()?.getName() || '';
    if (leafTarget && LEAF.test(mat)) { const r = thin(prim, leafTarget, rnd, 0.5); if (r) notes.push(mat + ':' + JSON.stringify(r)); }
    else if (ratio < 1 && tris(prim) > 2000) { weld(); simplifyPrimitive(prim, { simplifier: MeshoptSimplifier, ratio, error: 0.004, lockBorder: false }); }
  }
  let vars;
  if (variants) {
    vars = nodes.map((nd, i) => ({ name: nd.getName(), size: sizes[i], tris: nd.getMesh().listPrimitives().reduce((a, p) => a + tris(p), 0) }));
  } else {
    vars = [{ name: id, size: sizes[0], tris: nodes.reduce((a, nd) => a + nd.getMesh().listPrimitives().reduce((b, p) => b + tris(p), 0), 0) }];
    await doc.transform(join({ keepNamed: false }));
  }
  await doc.transform(prune(), dedup(),
    textureCompress({ encoder: sharp, targetFormat: 'webp', resize: [1024, 1024], quality: 82 }),
    meshopt({ encoder: MeshoptEncoder, level: 'medium' }));
  const outFile = path.join(outDir, id + '.glb');
  await io.write(outFile, doc);
  stats[id] = { file: 'assets/models/' + id + '.glb', variants: vars, bytes: fs.statSync(outFile).size, notes };
  console.log(id, (fs.statSync(outFile).size / 1048576).toFixed(2) + 'MB', vars.length, 'var', vars.map(v => v.tris).join('/'), 'tris', ((Date.now() - t0) / 1000).toFixed(1) + 's', notes.join(' '));
}
fs.writeFileSync(path.join(prep, 'models.json'), JSON.stringify(stats, null, 1));
console.log('prep_models ok');
