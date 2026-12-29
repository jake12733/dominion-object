// 식생·바위 인스턴싱: 변종마다 InstancedMesh. 나무는 가까운 것만 실제 모델, 나머지는 교차 빌보드(3방향 그림).
// 풀·고사리·덤불은 거리·시야로 거르고, 나무·풀은 바람에 흔들림. 0.25초마다 LOD 갱신.
import * as T from './three.js';
import { fogPatch, windPatch } from './shared.js';

const WIND_AMP = { tree: 0.025, grass: 0.12, fern: 0.08, shrub: 0.06 };   // 높이 대비 끝 흔들림
const SMALL = { grass: 1, fern: 1, shrub: 1 };

function bbGeometry(b) {
  const views = (Array.isArray(b.views) ? b.views : String(b.views).split(/[ ,]+/)).map(Number), F = b.frames || views.length;
  const pos = [], nor = [], uv = [], idx = [], w = b.width, h = b.height;
  views.forEach((az, k) => {
    const th = (90 + az) * Math.PI / 180, ex = Math.cos(th), ez = -Math.sin(th), fx = Math.sin(th), fz = Math.cos(th);   // 판의 오른쪽, 앞쪽
    for (const side of [1, -1]) {
      const b0 = pos.length / 3, nx = fx * side * 0.35, nz = fz * side * 0.35, nl = Math.hypot(nx, 1, nz);
      for (const [sx, sy] of [[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]]) {
        pos.push(ex * sx * w, sy * h, ez * sx * w); nor.push(nx / nl, 1 / nl, nz / nl); uv.push((k + sx + 0.5) / F, sy);
      }
      if (side > 0) idx.push(b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3); else idx.push(b0, b0 + 2, b0 + 1, b0, b0 + 3, b0 + 2);
    }
  });
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new T.Float32BufferAttribute(nor, 3));
  g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2)); g.setIndex(idx);
  return g;
}

// meshopt 양자화(KHR_mesh_quantization) 모델은 노드 행렬에 실제 크기가 들어 있음 -> 형상에 구워 미터 단위로 만듦(바람·LOD·사진이 같은 기준)
function bakeGeo(geo, m) {
  const g = geo.clone();
  for (const name of ['position', 'normal', 'tangent']) {
    const a = g.getAttribute(name); if (!a) continue;
    if (a.normalized || a.isInterleavedBufferAttribute || !(a.array instanceof Float32Array)) {
      const n = a.itemSize, f = new Float32Array(a.count * n), get = ['getX', 'getY', 'getZ', 'getW'];
      for (let i = 0; i < a.count; i++) for (let k = 0; k < n; k++) f[i * n + k] = a[get[k]](i);
      g.setAttribute(name, new T.BufferAttribute(f, n));
    }
  }
  g.applyMatrix4(m); g.computeBoundingBox(); g.computeBoundingSphere();
  return g;
}

export async function buildVegetation(sc, eng) {
  const { scene, hi } = eng, LIB = sc.models || {};
  const files = [...new Set((sc.instances || []).map(g => LIB[g.asset] && LIB[g.asset].file).filter(Boolean))];
  const loaded = new Map(await Promise.all(files.map(f => eng.loadGLB(f).then(x => [f, x], e => { console.warn('식생 모델 없음', f, e); return [f, null]; }))));
  const groups = [], m4 = new T.Matrix4(), q = new T.Quaternion(), p3 = new T.Vector3(), s3 = new T.Vector3(), Y = new T.Vector3(0, 1, 0);
  for (const g of sc.instances || []) {
    const L = LIB[g.asset], gltf = L && loaded.get(L.file); if (!gltf) continue;
    const byV = new Map();
    for (const it of g.items) { const v = Math.min(Math.max(it[5] | 0, 0), L.variants.length - 1); if (!byV.has(v)) byV.set(v, []); byV.get(v).push(it); }
    for (const [vi, items] of byV) {
      const V = L.variants[vi], node = (L.variants.length > 1 && gltf.scene.getObjectByName(V.name)) || gltf.scene, kind = g.kind;
      gltf.scene.updateMatrixWorld(true);
      const inv = new T.Matrix4().copy(gltf.scene.matrixWorld).invert(), H = V.size[1], parts = [];
      node.traverse(o => { if (o.isMesh) parts.push({ geo: o.geometry, mat: o.material, rel: new T.Matrix4().multiplyMatrices(inv, o.matrixWorld) }); });
      for (const pt of parts) {
        if (pt.rel.equals(new T.Matrix4())) pt.rel = null; else { pt.geo = bakeGeo(pt.geo, pt.rel); pt.rel = null; }
        for (const m of [].concat(pt.mat)) {
          if (WIND_AMP[kind] && m.map && (m.transparent || m.alphaTest > 0)) { m.transparent = false; m.depthWrite = true; m.alphaTest = m.alphaTest || 0.42; }   // 잎: 섞기 대신 잘라 내기(정렬 문제·그림자 네모 없앰)
          fogPatch(m); if (WIND_AMP[kind]) windPatch(m, H, H * WIND_AMP[kind]);
          if (hi && m.alphaTest > 0) m.alphaToCoverage = true;
        }
      }
      const mats = items.map(it => m4.compose(p3.set(it[0], it[1], it[2]), q.setFromAxisAngle(Y, it[3] * Math.PI / 180), s3.setScalar(it[4])).clone());
      const meshes = parts.map(pt => {
        const im = new T.InstancedMesh(pt.geo, pt.mat, items.length);
        im.castShadow = !(kind === 'grass' || kind === 'fern') && (hi || !SMALL[kind]);   // 폰: 덤불 그림자 안 그림
        im.receiveShadow = true; im.frustumCulled = false; im.userData.rel = pt.rel; im.count = 0;
        scene.add(im); return im;
      });
      let bb = null;
      if (kind === 'tree' && V.billboard) {
        try {
          const t = await eng.tex(V.billboard.file, { srgb: true, alpha: true }); t.wrapS = t.wrapT = T.ClampToEdgeWrapping;
          const mat = new T.MeshStandardMaterial({ map: t, alphaTest: 0.4, roughness: 0.92, metalness: 0, side: T.FrontSide });
          if (hi) mat.alphaToCoverage = true;
          fogPatch(mat); windPatch(mat, H, H * WIND_AMP.tree);
          bb = new T.InstancedMesh(bbGeometry(V.billboard), mat, items.length);
          bb.castShadow = true; bb.receiveShadow = true; bb.frustumCulled = false; bb.count = 0; scene.add(bb);
        } catch (e) { console.warn('빌보드 없음', V.billboard.file, e); }
      }
      groups.push({ asset: g.asset, kind, items, mats, parts, meshes, bb, H, tris: V.tris || 0, flag: new Uint8Array(items.length) });
    }
  }
  const tmp = new T.Matrix4();
  const put = (im, i, m) => im.setMatrixAt(i, im.userData.rel ? tmp.multiplyMatrices(m, im.userData.rel) : m);
  for (const g of groups) if (g.kind !== 'tree' && !SMALL[g.kind]) {      // 바위·소품: 늘 전부
    g.mats.forEach((m, i) => g.meshes.forEach(im => put(im, i, m)));
    g.meshes.forEach(im => { im.count = g.items.length; im.instanceMatrix.needsUpdate = true; im.computeBoundingSphere(); });
  }
  const NEAR = hi ? 55 : 26, MAXN = hi ? 10 : 3, BUDGET = hi ? 2.4e6 : 0.6e6, CULL = hi ? 85 : 26, HEAVY = hi ? 1e9 : 12;   // 폰: 면 많은 풀(2500면 넘음)은 12m 안만   // 가까운 나무 실제 모델: 개수·면 수 예산
  const fr = new T.Frustum(), pm = new T.Matrix4(), sph = new T.Sphere();
  function tick(cam) {
    cam.updateMatrixWorld(); pm.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); fr.setFromProjectionMatrix(pm);
    const c = cam.position, cand = [];
    for (const g of groups) if (g.kind === 'tree') {
      g.flag.fill(0);
      g.items.forEach((it, i) => { const d = (it[0] - c.x) ** 2 + (it[1] - c.y) ** 2 + (it[2] - c.z) ** 2; if (d < NEAR * NEAR) cand.push([d, g, i]); });
    }
    let sum = 0, cnt = 0;
    for (const [, g, i] of cand.sort((a, b) => a[0] - b[0])) { if (cnt >= MAXN || sum + g.tris > BUDGET) break; g.flag[i] = 1; sum += g.tris; cnt++; }
    for (const g of groups) {
      if (g.kind === 'tree') {
        let n = 0, b = 0;
        for (let i = 0; i < g.items.length; i++) {
          const it = g.items[i];
          if (g.flag[i]) { for (const im of g.meshes) put(im, n, g.mats[i]); n++; continue; }
          if (!g.bb) continue;
          sph.center.set(it[0], it[1] + g.H * 0.5 * it[4], it[2]); sph.radius = g.H * it[4];
          if (fr.intersectsSphere(sph)) g.bb.setMatrixAt(b++, g.mats[i]);
        }
        for (const im of g.meshes) { im.count = n; im.instanceMatrix.needsUpdate = true; }
        if (g.bb) { g.bb.count = b; g.bb.instanceMatrix.needsUpdate = true; }
      } else if (SMALL[g.kind]) {
        let n = 0;
        for (let i = 0; i < g.items.length; i++) {
          const it = g.items[i];
          const d2 = (it[0] - c.x) ** 2 + (it[1] - c.y) ** 2 + (it[2] - c.z) ** 2;
          if (d2 > CULL * CULL || (g.tris > 2500 && d2 > HEAVY * HEAVY)) continue;
          sph.center.set(it[0], it[1], it[2]); sph.radius = 1.5 * it[4];
          if (!fr.intersectsSphere(sph)) continue;
          for (const im of g.meshes) put(im, n, g.mats[i]); n++;
        }
        for (const im of g.meshes) { im.count = n; im.instanceMatrix.needsUpdate = true; }
      }
    }
  }
  return { groups, tick, nearDist: NEAR, maxNear: MAXN };
}
