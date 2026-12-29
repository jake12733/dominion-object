// 자산 한 번 손질(웹용 GLB): 가운데 맞추기(바닥 y=0), 나뭇잎 솎기(+크기 보정), 줄기·바위 단순화, 그림 WebP, meshopt 압축.
// 폰용 가벼운 판(lite)도 함께: 잎 1/4, 단순화 2배, 그림 512. 노드 이름·크기·가운데는 같음(엔진이 파일만 바꿔 읽음).
// 쓰기: node prep_models.mjs <폴리헤이븐 캐시> <작업 폴더(blender_prep 결과, buildings/)> <출력: docs/assets/models> [id,id,...] [--no-lite|--lite-only]
// 도구: gltf-transform (MIT), meshoptimizer (MIT), sharp (Apache-2.0)
import fs from 'node:fs';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { flatten, clearNodeTransform, getBounds, transformMesh, weld, simplifyPrimitive, dedup, prune, textureCompress, meshopt, join } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder, MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';

const args = process.argv.slice(2), flags = args.filter(a => a.startsWith('--')), [cache, prep, outDir, only] = args.filter(a => !a.startsWith('--'));
const liteDir = path.join(outDir, '..', 'lite', 'models');
await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
const man = JSON.parse(fs.readFileSync(path.join(cache, 'assets.json'), 'utf8'));
const src = role => path.join(cache, man.models[role].file), B = id => path.join(prep, 'buildings', id + '.glb');

// id: [원본, 변종으로 나눌지, 나뭇잎 목표 면 수(변종당, -1 = 잎 빼기), 나머지 단순화 비율, {small: 가지로 보는 잎 덩이 크기 m, error: 단순화 허용 오차}]
const JOBS = {
  tree: [src('tree'), true, 300000, 0.25], pine: [src('pine'), true, 320000, 0.25],
  grass: [src('grass'), true, 0, 1], fern: [src('fern'), true, 0, 1], shrub_a: [src('shrub_a'), true, 0, 1], shrub_b: [src('shrub_b'), true, 0, 0.6],
  rocks: [src('rocks'), true, 0, 0.3], boulder: [src('boulder'), false, 0, 0.12], cliff_a: [src('cliff_a'), false, 0, 0.6], cliff_b: [src('cliff_b'), false, 0, 0.5],
  stump: [src('stump'), false, 0, 0.3], log: [src('log'), false, 0, 0.2], firepit: [src('firepit'), false, 0, 1], table: [src('table'), false, 0, 1],
  lantern: [src('lantern'), false, 0, 0.35], ship: [src('ship'), false, 0, 0.6], barrels: [src('barrels'), false, 0, 0.6], crate: [src('crate'), false, 0, 1],
  castle: [path.join(prep, 'castle.glb'), false, 0, 1], lighthouse: [path.join(prep, 'lighthouse.glb'), false, 0, 1],
  // v3: 나무
  broadleaf: [src('broadleaf'), true, 220000, 0.3], jacaranda: [src('jacaranda'), true, 170000, 0.08, { small: 3, error: 0.02 }],
  deadtree: [src('jacaranda'), true, -1, 0.06, { error: 0.02 }],
  quiver: [src('quiver'), true, 40000, 0.4], palm: [src('palm'), true, 0, 0.5], cactus: [B('cactus'), true, 0, 1],
  // v3: 꽃·덤불·풀
  flowers_a: [src('flowers_a'), true, 0, 1], flowers_b: [src('flowers_b'), true, 0, 1], flowers_c: [src('flowers_c'), true, 0, 0.35],
  dandelion: [src('dandelion'), true, 0, 0.4], bush_dry: [src('bush_dry'), true, 0, 1], nettle: [src('nettle'), true, 0, 1],
  succulent_a: [src('succulent_a'), true, 0, 1], succulent_b: [src('succulent_b'), true, 0, 0.4], drybranch: [src('drybranch'), true, 0, 0.6],
  // v3: 사막 바위
  dboulder_a: [src('dboulder_a'), false, 0, 0.12], dboulder_b: [src('dboulder_b'), false, 0, 0.2], dstones: [src('dstones'), true, 0, 0.25],
  dcliff_a: [src('dcliff_a'), false, 0, 0.2], dcliff_b: [src('dcliff_b'), false, 0, 0.12],
  // v3: 소품
  streetlamp: [src('streetlamp'), false, 0, 0.5], bench: [src('bench'), false, 0, 1], picnic: [src('picnic'), false, 0, 1], pier: [src('pier'), false, 0, 0.6],
  ship_b: [src('ship_b'), false, 0, 0.8], statue: [src('statue'), false, 0, 0.5], wine_barrel: [src('wine_barrel'), false, 0, 1], bucket: [src('bucket'), false, 0, 1],
  basket: [src('basket'), false, 0, 0.5], lantern_b: [src('lantern_b'), false, 0, 1], planter: [src('planter'), false, 0, 1], chest: [src('chest'), false, 0, 0.2],
  crate_b: [src('crate_b'), false, 0, 1],
  // v3: 건물·구조물 (make_buildings.py, 모양 자체 제작 + Poly Haven CC0 그림)
  ...Object.fromEntries(['cottage_stone', 'house_timber', 'house_plaster', 'cabin_log', 'barn', 'shed', 'market_stall', 'well', 'fence', 'bridge_wood', 'bridge_stone',
    'ruins', 'cart', 'hay_bale'].map(id => [id, [B(id), false, 0, 1]])),
};
const LEAF = /leaf|leaves|twig|needle|foliage/i;
const tris = p => (p.getIndices() ? p.getIndices().getCount() : p.getAttribute('POSITION').getCount()) / 3;

function rand(seed) { return () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296); }

// 나뭇잎 솎기: 위치가 이어진 잎 덩어리(섬)를 찾아 일부만 남기고, 남긴 섬은 제자리에서 키워 잎 면적을 대략 유지
// 큰 섬(가지, 대각선 > small m)은 그대로 두고 작은 섬만 솎음, 키우는 배율은 최대 3배(잎 면적 유지)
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

async function build(id, [file, variants, leafTarget, ratio, opt = {}], lite) {
  const t0 = Date.now(), doc = await io.read(file), rnd = rand(7);
  await doc.transform(flatten(), dedup());
  const nodes = doc.getRoot().listNodes().filter(n => n.getMesh());
  for (const nd of nodes) clearNodeTransform(nd);
  const sizes = variants ? nodes.map(nd => center(doc, [nd], n => n.getMesh())) : [center(doc, nodes, n => n.getMesh())];   // 솎기 전에 가운데 맞춤(빌보드와 같은 기준)
  const notes = [], leafT = lite ? Math.max(15000, Math.round(leafTarget / 4)) : leafTarget, r = lite ? ratio * 0.5 : ratio;
  for (const mesh of doc.getRoot().listMeshes()) for (const prim of mesh.listPrimitives()) {
    const mat = prim.getMaterial()?.getName() || '';
    if (leafTarget < 0 && LEAF.test(mat)) { mesh.removePrimitive(prim); prim.dispose(); notes.push(mat + ':removed'); }
    else if (leafTarget > 0 && LEAF.test(mat)) { const t = thin(prim, leafT, rnd, lite ? 1e9 : (opt.small || 0.5)); if (t) notes.push(mat + ':' + JSON.stringify(t)); }   // 폰용: 큰 잎 덩이도 솎음
    else if (r < 1 && tris(prim) > (lite ? 800 : 2000)) { simplifyPrimitive(prim, { simplifier: MeshoptSimplifier, ratio: r, error: (opt.error || 0.004) * (lite ? 2 : 1), lockBorder: false }); }
  }
  let vars;
  if (variants) {
    vars = nodes.map((nd, i) => ({ name: nd.getName(), size: sizes[i], tris: nd.getMesh().listPrimitives().reduce((a, p) => a + tris(p), 0) }));
  } else {
    vars = [{ name: id, size: sizes[0], tris: nodes.reduce((a, nd) => a + nd.getMesh().listPrimitives().reduce((b, p) => b + tris(p), 0), 0) }];
    await doc.transform(join({ keepNamed: false }));
  }
  const px = lite ? 512 : 1024;
  await doc.transform(prune(), dedup(),
    textureCompress({ encoder: sharp, targetFormat: 'webp', resize: [px, px], quality: lite ? 72 : 82 }),
    meshopt({ encoder: MeshoptEncoder, level: 'medium' }));
  const outFile = path.join(lite ? liteDir : outDir, id + '.glb');
  fs.mkdirSync(path.dirname(outFile), { recursive: true });
  await io.write(outFile, doc);
  const bytes = fs.statSync(outFile).size;
  console.log((lite ? 'lite ' : '') + id, (bytes / 1048576).toFixed(2) + 'MB', vars.length, 'var', vars.map(v => v.tris).join('/'), 'tris', ((Date.now() - t0) / 1000).toFixed(1) + 's', notes.join(' '));
  return { vars, bytes, notes, file: (lite ? 'assets/lite/models/' : 'assets/models/') + id + '.glb' };
}

const statsPath = path.join(prep, 'models.json');
const stats = fs.existsSync(statsPath) ? JSON.parse(fs.readFileSync(statsPath, 'utf8')) : {};
for (const [id, job] of Object.entries(JOBS)) {
  if (only && only !== 'all' && !only.split(',').includes(id)) continue;
  if (!fs.existsSync(job[0])) { console.log('skip (no file)', id, job[0]); continue; }
  const e = stats[id] || {};
  if (!flags.includes('--lite-only')) { const r = await build(id, job, false); Object.assign(e, { file: r.file, variants: r.vars, bytes: r.bytes, notes: r.notes }); }
  if (!flags.includes('--no-lite')) { const r = await build(id, job, true); Object.assign(e, { lite: r.file, lite_bytes: r.bytes, lite_tris: r.vars.map(v => v.tris) }); }
  stats[id] = e;
  fs.writeFileSync(statsPath, JSON.stringify(stats, null, 1));
}
console.log('prep_models ok');
