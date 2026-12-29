// 도미니온 엔진: 장면(scene.json 꾸러미)과 물체 하나(스튜디오)를 같은 렌더러로 보여 주고 고친다. three r170, 모두 MIT/CC0.
// mountEngine(el, {files: Map(상대경로->Blob) | base: 꾸러미 주소, quality: 'auto'|'high'|'low'})
//   -> {addObject, renderPhoto({samples}), exportGLB(), setTime(시), setFog(0~1), dispose(), ...}
import * as T from './three.js';
import { FOG, WIND, fogPatch, patch, prepModel } from './shared.js';
import { buildTerrain } from './terrain.js';
import { buildVegetation } from './vegetation.js';
import { attachEditor, exportGLB, renderPhoto } from './editor.js';

const STUDIO_HDRI = 'assets/hdri/photo_studio_01_2k.hdr', STUDIO_AZ = -4.75;
const LOOK = { day: [0.5, 4.2], clear: [0.5, 4.6], snow: [0.55, 4.2], sunset: [0.38, 3.2], overcast: [0.85, 0.45], night: [0.03, 0.15], studio: [0.75, 2.6] };   // [하늘 중앙값 목표, 해 세기]
const rad = T.MathUtils.degToRad, deg = T.MathUtils.radToDeg, fh = T.DataUtils.fromHalfFloat;

export async function mountEngine(el, opts = {}) {
  const t0 = performance.now();
  const q = !opts.quality || opts.quality === 'auto' ? (matchMedia('(pointer: coarse)').matches ? 'low' : 'high') : opts.quality;
  const hi = q !== 'low', stats = { quality: q };

  // ---- 파일 찾기: files(Map) 먼저, 없으면 assets/ 는 앱 기준, 나머지는 꾸러미 주소 기준 ----
  const files = opts.files instanceof Map ? opts.files : null;
  let base = opts.base || null, sceneFile = 'scene.json';
  if (base && /\.json(\?|$)/.test(base)) { const u = new URL(base, location.href); sceneFile = decodeURIComponent(u.pathname.split('/').pop()); base = new URL('.', u).href; }
  else if (base) base = new URL(base.replace(/\/?$/, '/'), location.href).href;
  const appBase = opts.assetBase || new URL('../', import.meta.url).href, blobs = new Map();
  // 폰(낮은 품질): assets/lite.json 대응표로 가벼운 판(모델 그림 512·잎 1/4, 땅 그림 1K, HDRI 1K)을 읽음. 표가 없거나 빠진 파일은 원래 것.
  const lite = !hi && opts.lite !== false ? await fetch(new URL('assets/lite.json', appBase)).then(r => r.ok ? r.json() : null, () => null) : null;
  stats.lite = !!lite;
  function urlOf(p) {
    if (!p) return null;
    if (/^(https?:|blob:|data:)/.test(p)) return p;
    const k = p.replace(/^\.?\//, '');
    if (files && files.has(k)) { if (!blobs.has(k)) blobs.set(k, URL.createObjectURL(files.get(k))); return blobs.get(k); }
    if (k.startsWith('assets/')) return new URL((lite && lite[k]) || k, appBase).href;
    return base ? new URL(k, base).href : null;
  }

  // ---- 렌더러 ----
  const renderer = new T.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
  const dpr = hi ? Math.min(devicePixelRatio || 1, 1.5) : 1;
  renderer.setPixelRatio(dpr);
  renderer.toneMapping = opts.toneMapping === 'agx' ? T.AgXToneMapping : T.ACESFilmicToneMapping;   // 기본 ACES, AgX 선택 가능
  renderer.toneMappingExposure = opts.exposure || 1;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFShadowMap;
  renderer.info.autoReset = false;
  const cv = renderer.domElement; cv.style.cssText = 'display:block;width:100%;height:100%;touch-action:none;outline:none';
  el.appendChild(cv);
  cv.addEventListener('webglcontextlost', ev => { ev.preventDefault(); api.lost = true; stats.lost = (stats.lost || 0) + 1; console.warn('WebGL 문맥 잃음'); });
  cv.addEventListener('webglcontextrestored', () => { api.lost = false; });
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, 0.25, 12000);
  const controls = new T.OrbitControls(camera, cv); controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.495;
  const pmrem = new T.PMREMGenerator(renderer);
  const gltfLoader = new T.GLTFLoader().setMeshoptDecoder(T.MeshoptDecoder), gcache = new Map();
  const loadGLB = p => { const u = urlOf(p); if (!u) return Promise.reject(new Error('파일 없음: ' + p)); if (!gcache.has(u)) gcache.set(u, gltfLoader.loadAsync(u)); return gcache.get(u); };
  const aniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const texs = new Map();   // 같은 그림을 두 층이 쓰면 한 번만 받음
  const tex = (p, o = {}) => { const k = urlOf(p) + '|' + !!o.srgb + '|' + (o.max || 0); if (!texs.has(k)) texs.set(k, loadTex(p, o)); return texs.get(k); };
  async function loadTex(p, { srgb = false, max = 0 } = {}) {
    const r = await fetch(urlOf(p)); if (!r.ok) throw new Error(p + ' ' + r.status);
    const o = { imageOrientation: 'flipY', colorSpaceConversion: 'none', premultiplyAlpha: 'none' };
    if (max) Object.assign(o, { resizeWidth: max, resizeHeight: max, resizeQuality: 'high' });
    const t = new T.Texture(await createImageBitmap(await r.blob(), o));
    t.flipY = false; t.wrapS = t.wrapT = T.RepeatWrapping; t.anisotropy = aniso; t.colorSpace = srgb ? T.SRGBColorSpace : T.NoColorSpace;
    t.needsUpdate = true; return t;
  }

  // ---- 하늘(HDRI): 해 자리를 잘라 낸 조명용 + 하늘 그림, 밝기 맞춤, 해 쪽으로 돌림 ----
  const rgbe = new T.RGBELoader(), skies = new Map(), sky = {};
  function loadSky(p) {
    if (!skies.has(p)) skies.set(p, rgbe.loadAsync(urlOf(p)).then(src => {
      const { width: w, height: h, data } = src.image, L = [], hz = [0, 0, 0]; let hn = 0;
      for (let y = 2; y < h / 2 - 2; y += 4) for (let x = 0; x < w; x += 8) { const i = (y * w + x) * 4; L.push(0.2126 * fh(data[i]) + 0.7152 * fh(data[i + 1]) + 0.0722 * fh(data[i + 2])); }
      L.sort((a, b) => a - b);
      for (let y = Math.floor(h * 0.44); y < Math.floor(h * 0.49); y += 2) for (let x = 0; x < w; x += 4) { const i = (y * w + x) * 4; for (let c = 0; c < 3; c++) hz[c] += fh(data[i + c]); hn++; }
      const med = Math.max(L[L.length >> 1], 1e-4);
      const mk = cap => {
        const c = T.DataUtils.toHalfFloat(cap), d = data.slice();
        for (let i = 0; i < d.length; i += 4) { if (d[i] > c) d[i] = c; if (d[i + 1] > c) d[i + 1] = c; if (d[i + 2] > c) d[i + 2] = c; }
        const t = new T.DataTexture(d, w, h, T.RGBAFormat, T.HalfFloatType);
        t.mapping = T.EquirectangularReflectionMapping; t.colorSpace = T.LinearSRGBColorSpace; t.minFilter = t.magFilter = T.LinearFilter;
        t.generateMipmaps = false; t.flipY = src.flipY; t.needsUpdate = true; return t;
      };
      const env = mk(med * 6), bg = mk(Math.min(med * 400, 60000)), pm = pmrem.fromEquirectangular(env).texture;
      src.dispose();
      return { env, bg, pm, med, horizon: hz.map(v => v / hn) };
    }));
    return skies.get(p);
  }
  const sun = new T.DirectionalLight(0xffffff, 3); scene.add(sun, sun.target);
  sun.castShadow = true; sun.shadow.mapSize.setScalar(hi ? 4096 : 1024); sun.shadow.bias = -0.0003; sun.shadow.normalBias = hi ? 0.04 : 0.08; sun.shadow.radius = hi ? 3 : 1.5;
  const sunDir = new T.Vector3(0, 1, 0); let sunAz = 0;
  function orient() { const r = rad((sky.hdriAz || 0) - sunAz); scene.backgroundRotation.set(0, r, 0); scene.environmentRotation.set(0, r, 0); }
  function fogSun() {
    const c = FOG.uFogColor.value, l = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    FOG.uSunCol.value.copy(sun.color).multiplyScalar(l * (sky.name === 'sunset' ? 1.6 : 0.5));
    if (water && water.material.uniforms && water.material.uniforms.sunColor) water.material.uniforms.sunColor.value.copy(sun.color).multiplyScalar(sun.intensity * 0.35);
  }
  function placeSun(az, el, color, inten) {
    sunAz = az; const e = rad(Math.max(el, 4)), a = rad(az);
    sunDir.set(Math.cos(e) * Math.cos(a), Math.sin(e), Math.cos(e) * Math.sin(a));
    if (color) sun.color.setRGB(...color); if (inten != null) sun.intensity = inten;
    FOG.uSunDir.value.copy(sunDir); orient(); fogSun();
  }
  async function setSky(file, hdriAz, name) {
    const s = await loadSky(file); Object.assign(sky, s, { file, hdriAz, name });
    const k = (LOOK[name] || LOOK.day)[0] / s.med;
    scene.background = s.bg; scene.environment = s.pm; scene.backgroundIntensity = scene.environmentIntensity = k;
    FOG.uFogColor.value.setRGB(s.horizon[0] * k, s.horizon[1] * k, s.horizon[2] * k);
    orient(); fogSun();
  }

  // ---- 장면 읽기 ----
  let sc = null;
  if (files || base) {
    const u = urlOf(sceneFile);
    if (u) { const r = await fetch(u); if (r.ok) sc = await r.json(); else console.warn('scene.json 없음', r.status); }
  }
  const studio = !sc, objects = [];
  let terrain = null, veg = null, water = null, waterNormal = null, floor = null, waterColor = new T.Color(0.02, 0.075, 0.085);
  let fovH = 60, baseAz = 0, baseHour = 15, dayName = 'day', studioR = 3;

  function placeModel(root, ob, src) {
    prepModel(root);
    const box = new T.Box3().setFromObject(root), sz = box.getSize(new T.Vector3()), c = box.getCenter(new T.Vector3());
    root.position.set(-c.x, -box.min.y, -c.z);
    const g = new T.Group(); g.add(root);
    const s = ob.scale != null ? ob.scale : ob.size ? Math.max(...[].concat(ob.size)) / Math.max(sz.x, sz.y, sz.z, 1e-6) : 1;
    g.scale.setScalar(s); g.position.fromArray(ob.position || [0, 0, 0]); g.rotation.y = rad(ob.rotation_y || 0);
    g.userData.obj = { id: ob.id || 'object', src: typeof src === 'string' ? src : '' };
    scene.add(g); objects.push(g); return g;
  }

  if (sc) {
    fovH = (sc.camera && sc.camera.fov_h) || 60;
    camera.position.fromArray(sc.camera.position); controls.target.fromArray(sc.camera.target);
    baseAz = sc.sun.azimuth; baseHour = sc.time ?? 15; stats.time = baseHour;
    dayName = ['overcast', 'clear'].includes(sc.sky.name) ? sc.sky.name : sc.sky.name === 'snow' ? 'snow' : 'day';
    const f = sc.fog || {}; FOG.uFogDensity.value = 0.0045 * (f.amount ?? 0.25) ** 2; FOG.uFogFalloff.value = f.falloff ?? 0.03; FOG.uFogBase.value = f.base ?? 0;
    stats.fog = f.amount ?? 0.25;
    const night = sc.sky.name === 'night';
    if (night) placeSun(baseAz + 180, 38, [0.55, 0.65, 1.0], LOOK.night[1]);
    else placeSun(baseAz, sc.sun.elevation, sc.sun.color, (LOOK[sc.sky.name] || LOOK.day)[1]);
    if (sc.water) waterColor.setRGB(...(sc.water.color || [0.02, 0.075, 0.085]));
    const eng0 = { scene, renderer, hi, urlOf, tex, loadGLB };
    const [, tr, vg, wn] = await Promise.all([
      setSky(sc.sky.hdri, sc.sky.hdri_sun_azimuth, sc.sky.name),
      buildTerrain(sc, eng0),
      buildVegetation(sc, eng0),
      sc.water ? tex(sc.water.normal) : null,
      ...(sc.objects || []).map(o => loadGLB(o.src).then(gl => placeModel(gl.scene.clone(true), o, o.src), e => console.warn('물체 건너뜀', o.src, e.message))),
    ]);
    terrain = tr; veg = vg; waterNormal = wn;
    if (sc.water) {
      const lv = sc.water.level;
      if (hi) {
        water = new T.Water(new T.PlaneGeometry(16000, 16000), { textureWidth: 1024, textureHeight: 1024, waterNormals: wn, sunDirection: sunDir,
          sunColor: sun.color.clone(), waterColor, distortionScale: 1.0, fog: false, alpha: 1 });
        water.rotation.x = -Math.PI / 2; water.material.uniforms.size.value = 8;
        patch(water.material, 'wfresnel', sh => {
          sh.fragmentShader = sh.fragmentShader.replace('float rf0 = 0.3;', 'float rf0 = 0.04;')
            .replace('gl_FragColor = vec4( outgoingLight, alpha );', 'gl_FragColor = vec4( outgoingLight, alpha * mix(0.86, 1.0, reflectance) );');
        });
        water.material.transparent = true; fogPatch(water.material);
        const obr = water.onBeforeRender; let mf = -1;
        water.onBeforeRender = function (...a) { if (mf === frameNo) return; mf = frameNo; obr.apply(this, a); };   // 거울은 한 화면에 한 번만
      } else {
        wn.repeat.set(1000, 1000);
        const m = fogPatch(new T.MeshStandardMaterial({ color: waterColor, roughness: 0.07, metalness: 0, transparent: true, opacity: 0.86, normalMap: wn, normalScale: new T.Vector2(0.3, 0.3) }));
        water = new T.Mesh(new T.PlaneGeometry(16000, 16000).rotateX(-Math.PI / 2), m);
      }
      water.position.y = lv; water.renderOrder = 1; scene.add(water); fogSun();
    }
  } else {
    await setSky(STUDIO_HDRI, STUDIO_AZ, 'studio');
    scene.backgroundBlurriness = 0.4; scene.backgroundIntensity *= 0.55;
    floor = new T.Mesh(new T.CircleGeometry(40, 64).rotateX(-Math.PI / 2), new T.ShadowMaterial({ opacity: 0.38 })); floor.receiveShadow = true; scene.add(floor);
    placeSun(-35, 58, [1, 0.97, 0.92], LOOK.studio[1]);
    camera.position.set(2.6, 1.7, 3.4); controls.target.set(0, 0.6, 0); fovH = 50;
    FOG.uFogDensity.value = 0; stats.fog = 0;
  }
  stats.loadMs = Math.round(performance.now() - t0);

  // ---- 후처리: (MSAA) -> GTAO -> 블룸 -> 톤매핑(AgX) -> SMAA ----
  const rt = new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType, samples: hi ? 4 : 0, depthTexture: hi ? new T.DepthTexture(1, 1) : null });
  const composer = new T.EffectComposer(renderer, rt); composer.setPixelRatio(dpr);
  composer.addPass(new T.RenderPass(scene, camera));
  let gtao = null;
  if (hi) {
    gtao = new T.GTAOPass(scene, camera, 1, 1); gtao.setGBuffer(rt.depthTexture); gtao.blendIntensity = 0.8;   // 본 화면 깊이를 그대로 씀(잎 구멍 반영, 장면 두 번 안 그림)
    gtao.updateGtaoMaterial({ radius: studio ? 0.35 : 1.4, distanceExponent: 1.6, thickness: studio ? 0.4 : 2, scale: 1, samples: 12, distanceFallOff: 1 });
    composer.addPass(gtao);
  }
  const bloom = new T.UnrealBloomPass(new T.Vector2(1, 1), 0.12, 0.3, 3.0); composer.addPass(bloom);
  composer.addPass(new T.OutputPass());
  const smaa = new T.SMAAPass(1, 1); composer.addPass(smaa);

  function resize() {
    const w = Math.max(1, el.clientWidth), h = Math.max(1, el.clientHeight), a = w / h;
    renderer.setSize(w, h); composer.setSize(w, h);
    camera.aspect = a; camera.fov = T.MathUtils.clamp(a >= 1 ? deg(2 * Math.atan(Math.tan(rad(fovH) / 2) / a)) : fovH, 25, 75); camera.updateProjectionMatrix();
  }
  resize();
  const ro = new ResizeObserver(resize); ro.observe(el);

  // ---- 그림자 상자: 카메라가 보는 곳에 맞추고 텍셀 단위로 붙여 떨림 없앰 ----
  const lm = new T.Matrix4(), lmi = new T.Matrix4(), cen = new T.Vector3(), ZERO = new T.Vector3(), UP = new T.Vector3(0, 1, 0);
  function fitShadow() {
    const d = camera.position.distanceTo(controls.target);
    const R = studio ? studioR : T.MathUtils.clamp(d * 0.9, 25, hi ? 160 : 90), sc_ = sun.shadow.camera;
    if (Math.abs(sc_.right - R) > R * 0.04) { sc_.left = -R; sc_.right = R; sc_.top = R; sc_.bottom = -R; sc_.near = 1; sc_.far = 2000; sc_.updateProjectionMatrix(); }
    cen.copy(controls.target); if (!studio) cen.lerp(camera.position, 0.25);
    lm.lookAt(ZERO, sunDir, UP); lmi.copy(lm).transpose();
    const tx = 2 * R / sun.shadow.mapSize.x; cen.applyMatrix4(lmi); cen.x = Math.round(cen.x / tx) * tx; cen.y = Math.round(cen.y / tx) * tx; cen.applyMatrix4(lm);
    sun.target.position.copy(cen); sun.position.copy(cen).addScaledVector(sunDir, 800); sun.target.updateMatrixWorld();
  }

  // ---- 돌리기 ----
  let frameNo = 0, paused = false, last = performance.now(), fpsN = 0, fpsT = last, lodT = 0, first = true, raf = 0;
  const groundY = () => terrain ? Math.max(terrain.heightAt(camera.position.x, camera.position.z), terrain.water ?? -1e9) + 1.2 : -1e9;
  function step(now) {
    const dt = Math.min((now - last) / 1000, 0.1); last = now;
    WIND.uTime.value += dt;
    if (water) { if (water.material.uniforms && water.material.uniforms.time) water.material.uniforms.time.value += dt * 0.7; else { waterNormal.offset.x += dt * 0.0006; waterNormal.offset.y += dt * 0.0004; } }
    controls.update();
    const gy = groundY(); if (camera.position.y < gy) camera.position.y = gy;
    if (veg && now - lodT > 250) { veg.tick(camera); lodT = now; }
    fitShadow(); frameNo++; renderer.info.reset();
    if (gtao) { const d = composer.readBuffer.depthTexture; gtao.gtaoMaterial.uniforms.tDepth.value = d; gtao.pdMaterial.uniforms.tDepth.value = d; }
    composer.render();
  }
  function loop(now) {
    raf = requestAnimationFrame(loop);
    if (paused) return;
    step(now);
    if (first) { first = false; stats.firstFrameMs = Math.round(performance.now() - t0); stats.firstFrameAt = Math.round(performance.now()); opts.onReady && opts.onReady(api); }
    fpsN++; if (now - fpsT > 1000) { stats.fps = Math.round(fpsN * 1000 / (now - fpsT)); fpsN = 0; fpsT = now; stats.tris = renderer.info.render.triangles; stats.calls = renderer.info.render.calls; }
  }

  // ---- 공개 함수 ----
  const ray = new T.Raycaster();
  function frameObject(g) {
    const b = new T.Box3().setFromObject(g), s = b.getSphere(new T.Sphere()), dir = camera.position.clone().sub(controls.target).normalize();
    studioR = Math.max(1, s.radius * 2.2); controls.target.copy(s.center); camera.position.copy(s.center).addScaledVector(dir, s.radius * 2.8);
    camera.near = Math.max(0.01, s.radius * 0.02); camera.updateProjectionMatrix();
    if (floor) floor.position.y = b.min.y;
  }
  async function addObject(src, o = {}) {
    const u = src instanceof Blob ? URL.createObjectURL(src) : urlOf(src) || src;
    const gl = await gltfLoader.loadAsync(u); if (src instanceof Blob) URL.revokeObjectURL(u);
    let pos = o.position;
    if (!pos && terrain) {
      ray.setFromCamera(new T.Vector2(0, -0.15), camera);
      const hit = ray.intersectObject(terrain.mesh, false)[0], p = hit ? hit.point : controls.target.clone();
      pos = [p.x, terrain.heightAt(p.x, p.z), p.z];
    }
    const g = placeModel(gl.scene, { id: o.id || o.name || 'object-' + (objects.length + 1), size: o.size || (studio ? null : 2), scale: o.scale, position: pos || [0, 0, 0], rotation_y: o.rotation_y || 0 }, src);
    if (studio) frameObject(g);
    api.editor && api.editor.select(g);
    return g;
  }
  function setTime(hour) {
    if (studio) return Promise.resolve();
    hour = ((hour % 24) + 24) % 24; stats.time = hour;
    const el = 62 * Math.sin(Math.PI * (18 - hour) / 12), az = baseAz + (hour - baseHour) * 15, S = sc.sky;
    if (el > 10) { placeSun(az, el, [1, 0.95, 0.86], LOOK[dayName][1]); return setSky(S.day_hdri || S.hdri, S.day_hdri_sun_azimuth ?? S.hdri_sun_azimuth, dayName); }
    if (el > -4) { const k = (el + 4) / 14; placeSun(az, el, [1, 0.5 + 0.35 * k, 0.2 + 0.45 * k], LOOK.sunset[1] * (0.6 + 0.4 * k)); return setSky(S.sunset_hdri, S.sunset_hdri_sun_azimuth, 'sunset'); }
    placeSun(az + 180, 38, [0.55, 0.65, 1.0], LOOK.night[1]); return setSky(S.night_hdri, S.night_hdri_sun_azimuth ?? 101.78, 'night');
  }
  function setFog(v) { v = T.MathUtils.clamp(+v || 0, 0, 1); stats.fog = v; FOG.uFogDensity.value = studio ? 0 : 0.0045 * v * v; }
  async function bench(n = 60) {
    paused = true; const gl = renderer.getContext(), px = new Uint8Array(4), t = performance.now();
    for (let i = 0; i < n; i++) step(t + i * 16.7);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    const ms = (performance.now() - t) / n; paused = false;
    stats.frameMs = +ms.toFixed(2); stats.maxFps = Math.round(1000 / ms); stats.tris = renderer.info.render.triangles; stats.calls = renderer.info.render.calls;
    return stats.frameMs;
  }
  function dispose() {
    cancelAnimationFrame(raf); ro.disconnect(); api.editor && api.editor.dispose(); controls.dispose();
    composer.dispose && composer.dispose(); rt.dispose(); pmrem.dispose();
    scene.traverse(o => { if (o.geometry) o.geometry.dispose(); });
    renderer.dispose(); cv.remove(); blobs.forEach(u => URL.revokeObjectURL(u));
  }
  const api = {
    scene, camera, renderer, controls, objects, stats, quality: q, hi, sun, sunDir, sky, studio,
    get terrain() { return terrain; }, get veg() { return veg; }, get floor() { return floor; }, waterColor, get waterNormal() { return waterNormal; },
    title: sc ? sc.title : '', pause: v => { paused = !!v; last = performance.now(); }, FOG, composer, passes: { gtao, bloom, smaa }, get water() { return water; },
    addObject, setTime, setFog, bench, dispose,
    renderPhoto: o => renderPhoto(api, o), exportGLB: () => exportGLB(api),
    setToneMapping: m => { renderer.toneMapping = m === 'agx' ? T.AgXToneMapping : m === 'neutral' ? T.NeutralToneMapping : T.ACESFilmicToneMapping; },
  };
  api.editor = attachEditor(api);
  if (veg) veg.tick(camera);
  try { await renderer.compileAsync(scene, camera); } catch (e) { console.warn(e); }
  stats.compileMs = Math.round(performance.now() - t0 - stats.loadMs);
  raf = requestAnimationFrame(loop);
  return api;
}
