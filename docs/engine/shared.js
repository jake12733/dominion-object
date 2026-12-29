// 재질 셰이더 덧대기(onBeforeCompile 사슬)와 모두가 함께 쓰는 값: 높이 안개(+해 쪽 산란), 바람
import * as T from './three.js';

export const FOG = {
  uFogDensity: { value: 0 }, uFogFalloff: { value: 0.03 }, uFogBase: { value: 0 },
  uFogColor: { value: new T.Color(0.7, 0.75, 0.8) }, uSunDir: { value: new T.Vector3(0, 1, 0) }, uSunCol: { value: new T.Color(1, 1, 1) },
};
export const WIND = { uTime: { value: 0 }, uWind: { value: 1 } };

// 같은 재질에 여러 덧대기를 겹쳐 붙임. 덧대기 이름이 셰이더 캐시 열쇠가 된다(다른 셰이더가 섞이지 않게)
export function patch(mat, key, fn) {
  const keys = (mat.userData.patches ||= []);
  if (keys.includes(key)) return mat;
  keys.push(key);
  const prev = mat.onBeforeCompile;
  mat.onBeforeCompile = function (sh, r) { if (prev) prev.call(this, sh, r); fn(sh, this); };
  mat.customProgramCacheKey = () => keys.join('|');
  mat.needsUpdate = true;
  return mat;
}

const FOG_PARS_F = `uniform float uFogDensity, uFogFalloff, uFogBase; uniform vec3 uFogColor, uSunDir, uSunCol; varying vec3 vFogW;`;
const FOG_F = `{
  vec3 rd = vFogW - cameraPosition; float dist = length(rd); rd /= max(dist, 1e-4);
  float k = uFogFalloff * rd.y * dist;
  float integ = abs(k) < 1e-3 ? dist : (1.0 - exp(-k)) / (uFogFalloff * rd.y);
  float tau = uFogDensity * exp(-uFogFalloff * (cameraPosition.y - uFogBase)) * integ;
  float ff = 1.0 - exp(-max(tau, 0.0));
  vec3 fc = uFogColor + uSunCol * pow(max(dot(rd, uSunDir), 0.0), 8.0) * 0.45;
  gl_FragColor.rgb = mix(gl_FragColor.rgb, fc, ff);
}`;

export function fogPatch(mat) {
  return patch(mat, 'fog', sh => {
    Object.assign(sh.uniforms, FOG);
    sh.vertexShader = sh.vertexShader.replace('#include <fog_pars_vertex>', 'varying vec3 vFogW;')
      .replace('#include <fog_vertex>', 'vFogW = transpose(mat3(viewMatrix)) * mvPosition.xyz + cameraPosition;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <fog_pars_fragment>', FOG_PARS_F).replace('#include <fog_fragment>', FOG_F);
  });
}

// 바람: 위로 갈수록 크게 흔들림. 인스턴스 자리마다 위상이 달라 숲이 물결치듯 움직임
export function windPatch(mat, height, amp) {
  return patch(mat, 'wind', sh => {
    Object.assign(sh.uniforms, WIND, { uWindH: { value: height }, uWindA: { value: amp } });
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nuniform float uTime, uWind, uWindH, uWindA;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
  vec3 ip = vec3(0.0);
  #ifdef USE_INSTANCING
  ip = instanceMatrix[3].xyz;
  #endif
  float hf = clamp(position.y / uWindH, 0.0, 1.0); hf *= hf;
  float ph = uTime * 1.3 + dot(ip.xz, vec2(0.11, 0.07));
  transformed.xz += (vec2(sin(ph), cos(ph * 0.83 + 1.3)) + 0.35 * vec2(sin(ph * 3.7 + position.x * 3.0), cos(ph * 3.1 + position.z * 3.0))) * uWindA * uWind * hf;`);
  });
}

export function prepModel(root, { shadow = true, receive = true, fog = true } = {}) {
  root.traverse(o => {
    if (!o.isMesh) return;
    o.castShadow = shadow; o.receiveShadow = receive;
    for (const m of [].concat(o.material)) if (fog) fogPatch(m);
  });
  return root;
}
