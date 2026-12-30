#!/usr/bin/env node
// Dominion Object 명령줄 도구 (Node 18+, 설치할 것 없음). 다른 프로그램·AI 가 3D 를 만들 때 쓰는 API 입구.
//   set DOBJ_KEY=<RunPod API 키>   (선택) set DOBJ_ENDPOINT=<엔드포인트 ID>
//   node tools/dobj.mjs "금 장식 보물 상자" -o chest.glb            글 -> 그림 1장 -> 3D
//   node tools/dobj.mjs --image front.jpg --views back.jpg,side.jpg -q high -o shoe.glb   사진(여러 장) -> 3D
//   node tools/dobj.mjs --scene "해질녘 바닷가 등대 마을" -o 등대마을   배경 (폴더에 scene.json·지형·물체 GLB 저장)
//   옵션: -q fast|high  --faces 10000  --seed 123
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';

const a = process.argv.slice(2), opt = { q: 'fast', o: '' }, rest = [];
for (let i = 0; i < a.length; i++) {
  const k = a[i];
  if (k === '-q' || k === '--quality') opt.q = a[++i];
  else if (k === '-o' || k === '--out') opt.o = a[++i];
  else if (k.startsWith('--')) opt[k.slice(2)] = a[++i];
  else rest.push(k);
}
const KEY = process.env.DOBJ_KEY, EP = process.env.DOBJ_ENDPOINT || '2k3b6hqss8kba8';
if (!KEY || (!rest.length && !opt.image && !opt.scene)) {
  console.error('사용법: DOBJ_KEY 를 정하고  node tools/dobj.mjs "만들 것" -o out.glb   (자세한 것은 파일 맨 위 설명)');
  process.exit(1);
}
const rp = async (p, body) => {
  for (let k = 0; ; k++) {
    try {
      const r = await fetch(`https://api.runpod.ai/v2/${EP}${p}`, { method: body ? 'POST' : 'GET', headers: { authorization: KEY, 'content-type': 'application/json' }, body: body && JSON.stringify(body) });
      if (r.status === 401) throw Object.assign(new Error('API 키가 맞지 않습니다'), { fatal: true });
      if (r.ok) return r.json();
      if (k >= 4) throw new Error(`서버 응답 ${r.status}`);
    } catch (e) { if (e.fatal || k >= 4) throw e; }
    await new Promise((ok) => setTimeout(ok, 1500 * (k + 1)));
  }
};
// 작업을 넣고 /stream 으로 조각을 받는다. stage 는 화면에, 나머지는 모아 돌려준다
async function job(input) {
  const { id } = await rp('/run', { input }); const out = []; let n = 1; // 결과가 나오면(info) 조각을 여럿이 한꺼번에 받음
  for (;;) {
    const rs = await Promise.all(Array.from({ length: n }, () => rp('/stream/' + id))), got = rs.flatMap((s) => s.stream || []), end = rs.map((s) => s.status).find((x) => ['COMPLETED', 'FAILED', 'CANCELLED', 'TIMED_OUT'].includes(x));
    for (const { output: o } of got) {
      if (!o) continue;
      if (o.type === 'info') n = Math.min(8, o.parts || 8);
      if (o.type === 'stage') process.stderr.write(`\r${o.name}${o.p != null ? ' ' + Math.round(o.p * 100) + '%' : ''}          `);
      else if (o.type === 'error') throw new Error(o.message);
      else out.push(o);
    }
    if (end && (end !== 'COMPLETED' || n === 1 || !got.length)) { process.stderr.write('\n'); if (end !== 'COMPLETED') throw new Error(end); return out; }
    if (!got.length) await new Promise((ok) => setTimeout(ok, n > 1 ? 300 : 800));
  }
}
const b64 = (f) => readFileSync(f).toString('base64');
const t0 = Date.now();
if (opt.scene) {
  const out = await job({ mode: 'scene', prompt: opt.scene, quality: opt.q, seed: opt.seed && +opt.seed }), dir = opt.o || 'scene';
  const info = out.find((o) => o.type === 'info'); if (!info) throw new Error('배경을 다 받지 못했습니다');
  for (const name of info.files) {
    const p = out.filter((o) => o.type === 'file' && o.name === name).sort((x, y) => x.i - y.i);
    mkdirSync(dirname(join(dir, name)), { recursive: true }); writeFileSync(join(dir, name), Buffer.from(p.map((o) => o.data).join(''), 'base64'));
  }
  console.log(`배경 저장: ${dir} 폴더 (${info.files.length}개 파일, ${((Date.now() - t0) / 1000).toFixed(0)}초)`);
} else {
  let image = opt.image && b64(opt.image);
  if (!image) {
    const r = await job({ mode: 'images', prompt: rest.join(' '), count: 1, seed: opt.seed && +opt.seed });
    image = r.find((o) => o.type === 'image')?.jpg; if (!image) throw new Error('그림을 못 받았습니다');
    console.log('영어 설명:', r.find((o) => o.type === 'prompt')?.text);
  }
  const r = await job({ mode: 'model', image, views: (opt.views ? opt.views.split(',') : []).map(b64), quality: opt.q, faces: opt.faces && +opt.faces, seed: opt.seed && +opt.seed });
  const info = r.find((o) => o.type === 'info'), parts = r.filter((o) => o.type === 'glb').sort((x, y) => x.i - y.i);
  if (!info || parts.length !== info.parts) throw new Error('모델을 다 받지 못했습니다');
  const name = opt.o || 'model.glb';
  writeFileSync(name, Buffer.from(parts.map((p) => p.data).join(''), 'base64'));
  console.log(`저장: ${name} (${(info.bytes / 1048576).toFixed(1)}MB, 서버 ${info.secs}초, 전체 ${((Date.now() - t0) / 1000).toFixed(0)}초)`);
}
