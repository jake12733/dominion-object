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
// 작업을 넣고 /stream 으로 조각을 받는다. stage 는 화면에, 나머지는 모아 돌려준다. 끝나갈 때(색)부터는 여덟 손이 받음: 줄 것이 없으면 RunPod 이 대답을 10초쯤 붙잡고 있어서, 손끼리 기다리지 않게
async function job(input) {
  const { id } = await rp('/run', { input }), out = [], all = []; let end = '', bad = null;
  const hand = async () => {
    for (;;) {
      const s = await rp('/stream/' + id), got = s.stream || []; if (['COMPLETED', 'FAILED', 'CANCELLED', 'TIMED_OUT'].includes(s.status)) end = s.status;
      for (const { output: o } of got) {
        if (!o) continue;
        if (o.type === 'info' || /색|텍스처/.test(o.name)) while (all.length < 8) more();
        if (o.type === 'stage') process.stderr.write(`\r${o.name}${o.p != null ? ' ' + Math.round(o.p * 100) + '%' : ''}          `);
        else if (o.type === 'error') throw new Error(o.message);
        else out.push(o);
      }
      if (end && !got.length) return;
      if (!got.length) await new Promise((ok) => setTimeout(ok, all.length > 1 ? 300 : 800));
    }
  }, more = () => all.push(hand().catch((e) => { bad ||= e; end ||= 'FAILED'; }));
  more(); for (let i = 0; i < all.length; i++) await all[i];
  process.stderr.write('\n'); if (bad || end !== 'COMPLETED') throw bad || new Error(end); return out;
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
  const info = r.find((o) => o.type === 'info'), parts = Object.values(Object.fromEntries(r.filter((o) => o.type === 'glb').map((o) => [o.i, o])));
  if (!info || parts.length !== info.parts) throw new Error('모델을 다 받지 못했습니다');
  const name = opt.o || 'model.glb';
  writeFileSync(name, Buffer.from(parts.map((p) => p.data).join(''), 'base64'));
  console.log(`저장: ${name} (${(info.bytes / 1048576).toFixed(1)}MB, 서버 ${info.secs}초, 전체 ${((Date.now() - t0) / 1000).toFixed(0)}초)`);
}
