// 편집기: 고르기·이동/회전/크기(TransformControls), 복제·삭제, GLB 내보내기, 사진 렌더(three-gpu-pathtracer 점진 경로추적 + 실시간과 같은 높이 안개)
import * as T from './three.js';
import { FOG } from './shared.js';

export function attachEditor(eng) {
  const { camera, renderer, scene, controls } = eng, dom = renderer.domElement;
  const tc = new T.TransformControls(camera, dom);
  tc.addEventListener('dragging-changed', e => { controls.enabled = !e.value; });
  tc.addEventListener('objectChange', () => eng.onChange && eng.onChange(sel));
  const helper = tc.getHelper(); scene.add(helper);
  const ray = new T.Raycaster(), p = new T.Vector2(); let down = null, sel = null;
  const top = o => { while (o && !o.userData.obj) o = o.parent; return o; };
  function select(o) { sel = o || null; if (sel) tc.attach(sel); else tc.detach(); eng.onSelect && eng.onSelect(sel); }
  dom.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  dom.addEventListener('pointerup', e => {
    if (!down || tc.dragging || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6) { down = null; return; }
    down = null;
    const r = dom.getBoundingClientRect(); p.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    ray.setFromCamera(p, camera);
    const hit = ray.intersectObjects(eng.objects, true)[0];
    select(hit ? top(hit.object) : null);
  });
  function duplicate() {
    if (!sel) return null;
    const c = sel.clone(); c.userData = { obj: { ...sel.userData.obj, id: sel.userData.obj.id + '-copy' } };
    const s = Math.max(1, new T.Box3().setFromObject(sel).getSize(new T.Vector3()).x);
    c.position.x += s * 1.1; scene.add(c); eng.objects.push(c); select(c); return c;
  }
  function remove() {
    if (!sel) return; const o = sel; select(null); scene.remove(o);
    eng.objects.splice(eng.objects.indexOf(o), 1);
  }
  const onKey = e => {
    if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    const k = e.key.toLowerCase();
    if (k === 'w' || k === 'g') tc.setMode('translate'); else if (k === 'e' || k === 'r' && e.shiftKey) tc.setMode('rotate');
    else if (k === 'r' || k === 's') tc.setMode('scale'); else if (k === 'delete' || k === 'x') remove();
    else if (k === 'd' && (e.ctrlKey || e.shiftKey)) { e.preventDefault(); duplicate(); } else if (k === 'escape') select(null);
  };
  addEventListener('keydown', onKey);
  return {
    tc, helper, select, duplicate, remove, setMode: m => tc.setMode(m), get selected() { return sel; },
    dispose() { removeEventListener('keydown', onKey); tc.detach(); tc.dispose(); scene.remove(helper); },
  };
}

// 내보내기: 지형(구운 알베도) + 물 + 물체 + 식생(EXT_mesh_gpu_instancing, 실제 모델)
export async function exportGLB(eng) {
  const root = new T.Group(); root.name = 'dominion-scene';
  if (eng.terrain) {
    const t = eng.terrain, map = await t.bake();
    const m = new T.Mesh(t.geometry, new T.MeshStandardMaterial({ map, roughness: 0.95 })); m.name = 'terrain'; root.add(m);
    if (t.water != null) {
      const w = new T.Mesh(new T.PlaneGeometry(t.size * 1.6, t.size * 1.6).rotateX(-Math.PI / 2),
        new T.MeshStandardMaterial({ color: eng.waterColor, roughness: 0.05, metalness: 0, transparent: true, opacity: 0.85 }));
      w.position.y = t.water; w.name = 'water'; root.add(w);
    }
  }
  for (const o of eng.objects) { const c = o.clone(); c.name = o.userData.obj.id; root.add(c); }
  for (const g of eng.veg ? eng.veg.groups : []) for (const pt of g.parts) {
    const im = new T.InstancedMesh(pt.geo, pt.mat, g.items.length); im.name = g.asset;
    g.mats.forEach((m, i) => im.setMatrixAt(i, pt.rel ? m.clone().multiply(pt.rel) : m)); root.add(im);
  }
  // 그림은 1K, 투명이 필요 없는 것은 JPEG 로 (PNG 그대로면 캠핑장 164MB)
  const keys = ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap'], set = [];
  root.traverse(c => { for (const m of c.isMesh ? [].concat(c.material) : []) for (const k of keys) {
    const t = m[k]; if (!t || (k === 'map' && (m.alphaTest > 0 || m.transparent))) continue;
    set.push([t, t.userData.mimeType]); t.userData.mimeType = 'image/jpeg';
  } });
  let buf;
  try { buf = await new T.GLTFExporter().parseAsync(root, { binary: true, maxTextureSize: 1024 }); }
  finally { for (const [t, v] of set) t.userData.mimeType = v; }
  return new Blob([buf], { type: 'model/gltf-binary' });
}

// 경로추적기는 모든 형상을 하나로 합치며 첫 형상의 배열 형식을 따름 -> 양자화(정규화 정수) 속성은 Float32 로 바꿔 둠
const F32 = new WeakMap();
function f32(geo) {
  if (F32.has(geo)) return F32.get(geo);
  const g = new T.BufferGeometry(), get = ['getX', 'getY', 'getZ', 'getW'];
  g.setIndex(geo.index);
  for (const [name, a] of Object.entries(geo.attributes)) {
    if (!a.normalized && !a.isInterleavedBufferAttribute && a.array instanceof Float32Array) { g.setAttribute(name, a); continue; }
    const n = a.itemSize, f = new Float32Array(a.count * n);
    for (let i = 0; i < a.count; i++) for (let k = 0; k < n; k++) f[i * n + k] = a[get[k]](i);
    g.setAttribute(name, new T.BufferAttribute(f, n));
  }
  for (const gr of geo.groups) g.addGroup(gr.start, gr.count, gr.materialIndex);
  F32.set(geo, g); return g;
}

// 삼각형을 기울기로 나눔: [평평한 것(원래 UV, 색인), 가파른 것(면 방향 x/z 투영 UV, 비색인)]
function splitSteep(geo, ny0, tile) {
  const g = f32(geo), P = g.attributes.position.array, N = g.attributes.normal && g.attributes.normal.array, I = g.index && g.index.array;
  const nT = (I ? I.length : P.length / 3) / 3, vi = (f, j) => I ? I[f * 3 + j] : f * 3 + j, flat = [], steep = [];
  for (let f = 0; f < nT; f++) {
    const a = vi(f, 0) * 3, b = vi(f, 1) * 3, c = vi(f, 2) * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    (Math.abs(ny) < ny0 * Math.hypot(nx, ny, nz) ? steep : flat).push(f, Math.abs(nx) > Math.abs(nz) ? 1 : 0);
  }
  const fg = new T.BufferGeometry();
  for (const k of ['position', 'normal', 'uv']) if (g.attributes[k]) fg.setAttribute(k, g.attributes[k]);
  const fi = new Uint32Array(flat.length / 2 * 3); for (let k = 0; k < flat.length; k += 2) for (let j = 0; j < 3; j++) fi[k / 2 * 3 + j] = vi(flat[k], j);
  fg.setIndex(new T.BufferAttribute(fi, 1));
  const n = steep.length / 2, pos = new Float32Array(n * 9), nor = new Float32Array(n * 9), uv = new Float32Array(n * 6);
  for (let k = 0; k < n; k++) for (let j = 0; j < 3; j++) {
    const v = vi(steep[k * 2], j), o = (k * 3 + j) * 3, x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
    pos[o] = x; pos[o + 1] = y; pos[o + 2] = z;
    if (N) { nor[o] = N[v * 3]; nor[o + 1] = N[v * 3 + 1]; nor[o + 2] = N[v * 3 + 2]; }
    uv[(k * 3 + j) * 2] = (steep[k * 2 + 1] ? z : x) / tile; uv[(k * 3 + j) * 2 + 1] = y / tile;
  }
  const sg = new T.BufferGeometry(); sg.setAttribute('position', new T.BufferAttribute(pos, 3)); sg.setAttribute('uv', new T.BufferAttribute(uv, 2));
  if (N) sg.setAttribute('normal', new T.BufferAttribute(nor, 3)); else sg.computeVertexNormals();
  return [fg, sg];
}

const nextTask = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = () => r(); c.port2.postMessage(0); });

// 안개 양(0~1)만 그리는 재질: shared.js 의 높이 안개와 같은 식. 잎·빌보드는 그림 알파로 구멍을 뚫음
function fogMask(m) {
  const cut = m.alphaTest > 0 && m.map, fm = new T.MeshBasicMaterial({ map: cut ? m.map : null, alphaTest: cut ? m.alphaTest : 0, side: m.side });
  fm.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, FOG);
    sh.vertexShader = sh.vertexShader.replace('#include <fog_pars_vertex>', 'varying vec3 vFogW;')
      .replace('#include <fog_vertex>', 'vFogW = transpose(mat3(viewMatrix)) * mvPosition.xyz + cameraPosition;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <fog_pars_fragment>', 'uniform float uFogDensity, uFogFalloff, uFogBase; varying vec3 vFogW;')
      .replace('#include <fog_fragment>', `{ vec3 rd = vFogW - cameraPosition; float dist = length(rd); rd /= max(dist, 1e-4);
  float k = uFogFalloff * rd.y * dist, integ = abs(k) < 1e-3 ? dist : (1.0 - exp(-k)) / (uFogFalloff * rd.y);
  gl_FragColor = vec4(1.0 - exp(-max(uFogDensity * exp(-uFogFalloff * (cameraPosition.y - uFogBase)) * integ, 0.0)), 0.0, 0.0, 1.0); }`);
  };
  fm.customProgramCacheKey = () => 'fogmask' + (cut ? 1 : 0);
  return fm;
}

// 경로추적 결과(선형 HDR)에 안개를 섞고 톤매핑. 안개 색은 화소 방향마다(해 쪽 산란 포함) 실시간과 같게
function fogComposite(fogTex, cam) {
  return new T.ShaderMaterial({
    uniforms: { map: { value: null }, tFog: { value: fogTex }, uFogColor: FOG.uFogColor, uSunDir: FOG.uSunDir, uSunCol: FOG.uSunCol,
      uInvProj: { value: cam.projectionMatrixInverse }, uCamWorld: { value: cam.matrixWorld } },
    vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform sampler2D map, tFog; uniform vec3 uFogColor, uSunDir, uSunCol; uniform mat4 uInvProj, uCamWorld; varying vec2 vUv;
void main() {
  vec4 c = texture2D(map, vUv); float ff = texture2D(tFog, vUv).r;
  vec4 v = uInvProj * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); vec3 rd = normalize(mat3(uCamWorld) * (v.xyz / v.w));
  c.rgb = mix(c.rgb, uFogColor + uSunCol * pow(max(dot(rd, uSunDir), 0.0), 8.0) * 0.45, ff);
  #if defined( TONE_MAPPING )
  c.rgb = toneMapping(c.rgb);
  #endif
  gl_FragColor = linearToOutputTexel(vec4(c.rgb, 1.0));
}`,
    depthTest: false, depthWrite: false,
  });
}

// 사진 렌더: 따로 꾸린 정적 장면(구운 지형, 굴절 물, 가까운 나무는 실제 모델·먼 나무는 빌보드)을 경로추적
export async function renderPhoto(eng, { samples = 64, bounces = 4, treeTris = 1.2e6, smallTris = 1.5e6, type = 'image/jpeg' } = {}) {
  const t0 = performance.now();
  const { WebGLPathTracer } = await import(T.PATHTRACER);
  const ps = new T.Scene(), sky = eng.sky, cam = eng.camera, cp = cam.position, made = [];
  ps.background = sky.bg; ps.environment = sky.env;
  ps.backgroundIntensity = eng.scene.backgroundIntensity; ps.environmentIntensity = eng.scene.environmentIntensity;
  ps.backgroundRotation.copy(eng.scene.backgroundRotation); ps.environmentRotation.copy(eng.scene.environmentRotation);
  const sun = new T.DirectionalLight(eng.sun.color, eng.sun.intensity); sun.position.copy(eng.sun.position); sun.target.position.copy(eng.sun.target.position);
  ps.add(sun, sun.target);
  let tris = 0;
  const add = (geo, mat, matrix) => {
    const m = new T.Mesh(f32(geo), mat); m.matrixAutoUpdate = false; if (matrix) m.matrix.copy(matrix); ps.add(m);
    tris += (geo.index ? geo.index.count : geo.attributes.position.count) / 3; return m;
  };
  if (eng.terrain) {
    const t = eng.terrain, map = await t.bake(), L0 = t.layers[0], nor = t.maps[1].clone();
    nor.repeat.set(t.size / (L0.tile || 4), t.size / (L0.tile || 4)); nor.needsUpdate = true; made.push(nor);
    const tm = new T.MeshStandardMaterial({ map, normalMap: nor, roughness: 0.9 }); made.push(tm);
    // 가파른 면(절벽·둘레 벽)은 위에서 구운 그림이 늘어나 점토처럼 보임 -> 바위 층 그림을 면 방향으로 붙임(경로추적기는 삼면 투영을 못 함)
    const tile = (t.layers[1] && t.layers[1].tile) || 6, rk = new T.MeshStandardMaterial({ map: t.maps[3], normalMap: t.maps[4], roughnessMap: t.maps[5], roughness: 1 }); made.push(rk);
    const [flat, steep] = splitSteep(t.geometry, 0.62, tile), [hill, wall] = splitSteep(t.skirt.geometry, 0.62, tile); made.push(flat, steep, hill, wall);
    const sm = new T.MeshStandardMaterial({ color: new T.Color().setRGB(...map.userData.mean), roughness: 1 }); made.push(sm);
    add(flat, tm); add(steep, rk); add(wall, rk); add(hill, sm);
    if (t.water != null) {
      const wn = eng.waterNormal.clone(); wn.repeat.set(220, 220); wn.needsUpdate = true; made.push(wn);
      const wm = new T.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.02, metalness: 0, transmission: 1, ior: 1.333, thickness: 1,
        attenuationColor: new T.Color().setRGB(...eng.waterColor.toArray().map(c => Math.min(1, c * 6 + 0.05))), attenuationDistance: 4,
        normalMap: wn, normalScale: new T.Vector2(0.18, 0.18) }); made.push(wm);
      const wg = new T.PlaneGeometry(6000, 6000).rotateX(-Math.PI / 2); made.push(wg);
      add(wg, wm, new T.Matrix4().makeTranslation(0, t.water, 0));
    }
  } else if (eng.floor) {
    const fm = new T.MeshStandardMaterial({ color: 0x9a9da3, roughness: 0.65 }); made.push(fm);
    add(eng.floor.geometry, fm, eng.floor.matrixWorld);
  }
  for (const o of eng.objects) { o.updateMatrixWorld(true); o.traverse(c => { if (c.isMesh && c.visible) add(c.geometry, c.material, c.matrixWorld); }); }
  if (eng.veg) {
    const tmp = new T.Matrix4(), byD = [], sph = new T.Sphere();
    // 화면 밖(여유 포함)의 풀·덤불·작은 소품은 빼고 그 몸을 화면 안 풀에 씀(경로추적에서 잎 투명 층이 가장 비쌀)
    const fr = new T.Frustum().setFromProjectionMatrix(new T.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
    for (const g of eng.veg.groups) g.items.forEach((it, i) => byD.push([(it[0] - cp.x) ** 2 + (it[1] - cp.y) ** 2 + (it[2] - cp.z) ** 2, g, i]));
    byD.sort((a, b) => a[0] - b[0]);
    let tTree = 0, tSmall = 0;
    for (const [d, g, i] of byD) {
      const small = g.kind === 'grass' || g.kind === 'fern' || g.kind === 'shrub', far = g.kind === 'shrub' ? 90 : 45;   // 덤불은 멀리서도 보임
      if ((small || g.kind === 'prop' || g.kind === 'plant') && !fr.intersectsSphere(sph.set(sph.center.fromArray(g.items[i]), small ? 2.5 : 4))) continue;
      const full = g.kind === 'tree' ? (tTree + g.tris <= treeTris && d < 70 * 70) : small ? (tSmall + g.tris <= smallTris && d < far * far) : true;
      if (full) {
        for (const pt of g.parts) add(pt.geo, pt.mat, pt.rel ? tmp.multiplyMatrices(g.mats[i], pt.rel) : g.mats[i]);
        if (g.kind === 'tree') tTree += g.tris; else if (small) tSmall += g.tris;
      } else if (g.kind === 'tree' && g.bb) add(g.bb.geometry, g.bb.material, g.mats[i]);
    }
  }
  ps.updateMatrixWorld(true);
  eng.pause(true);
  const pt = new WebGLPathTracer(eng.renderer);
  pt.renderDelay = 0; pt.fadeDuration = 0; pt.minSamples = 1; pt.bounces = bounces; pt.transmissiveBounces = 24;   // 잎·빌보드의 투명 부분을 건너뛸 때마다 1씩 씀(모자라면 검은 네모)
  pt.filterGlossyFactor = 0.5;
  // 안개: 같은 사진 장면을 래스터로 한 번 그려 화소마다 안개 양을 구하고(MSAA 로 가장자리 평균) 화면에 낼 때 섞음
  if (FOG.uFogDensity.value > 0 && eng.terrain) {
    const r = eng.renderer, sz = r.getDrawingBufferSize(new T.Vector2()), rt = new T.WebGLRenderTarget(sz.x, sz.y, { type: T.HalfFloatType, samples: 4 }); made.push(rt);
    const masks = new Map(), swap = [], bg = ps.background, prev = r.getRenderTarget(), cc = r.getClearColor(new T.Color()), ca = r.getClearAlpha();
    ps.traverse(o => { if (!o.isMesh) return; if (!masks.has(o.material)) masks.set(o.material, fogMask(o.material)); swap.push([o, o.material]); o.material = masks.get(o.material); });
    ps.background = null; r.setRenderTarget(rt); r.setClearColor(0x000000, 0); r.clear(); r.render(ps, cam);
    r.setRenderTarget(prev); r.setClearColor(cc, ca); ps.background = bg;
    for (const [o, m] of swap) o.material = m;
    masks.forEach(m => made.push(m));
    const comp = fogComposite(rt.texture, cam); made.push(comp);
    pt.renderToCanvasCallback = (target, renderer, quad) => {
      const m0 = quad.material, ac = renderer.autoClear; comp.uniforms.map.value = target.texture; quad.material = comp; renderer.autoClear = false;
      quad.render(renderer); renderer.autoClear = ac; quad.material = m0;
    };
  }
  pt.tiles.set(eng.hi ? 3 : 4, eng.hi ? 3 : 4);   // 한 번에 화면 일부만 그려 GPU 시간 초과(문맥 잃음) 막음
  // 경로추적기는 모든 그림을 한 묶음(같은 크기)으로 올림: 그림이 많은 마을 장면은 한 장 크기를 줄여 GPU 메모리(8GB)를 넘지 않게
  const texs = new Set(); ps.traverse(o => { if (o.isMesh) for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'alphaMap', 'transmissionMap', 'clearcoatMap']) if (o.material[k]) texs.add(o.material[k].source || o.material[k]); });
  const tsz = texs.size <= 48 ? 1024 : 512; pt.textureSize.set(tsz, tsz);
  let blob;
  if (pt._generator) pt._generator.bvhOptions = { maxDepth: 64 };
  try {
    pt.setScene(ps, cam);
    const t1 = performance.now(), gl = eng.renderer.getContext(), px = new Uint8Array(4);
    let k = 0;
    while (pt.samples < samples) {
      pt.renderSample();
      if (eng.lost) throw new Error('WebGL 문맥을 잃음(GPU 시간 초과)');
      if (++k % 3 === 0) { gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); eng.onPhotoProgress && eng.onPhotoProgress(pt.samples / samples); await nextTask(); }
    }
    pt.renderSample();
    blob = await new Promise(r => eng.renderer.domElement.toBlob(r, type, 0.93));
    const t2 = performance.now();
    eng.stats.photo = { samples: Math.round(pt.samples), setupMs: Math.round(t1 - t0), renderMs: Math.round(t2 - t1), totalMs: Math.round(t2 - t0), tris: Math.round(tris), textures: texs.size, texSize: tsz,
      size: [eng.renderer.domElement.width, eng.renderer.domElement.height] };
  } finally {
    try { pt.dispose(); } catch (e) { console.warn('pathtracer dispose', e.message); }
    made.forEach(m => m.dispose && m.dispose()); eng.pause(false);
  }
  return blob;
}
