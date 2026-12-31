// 앱 화면과 라이브러리를 저장해 두고(오프라인에서도 열림), GPU 서버 요청은 그대로 보낸다
const V = 'dobj-v5';
const SHELL = ['./', 'index.html', 'manifest.webmanifest', 'marble.js', 'icon.svg', 'icon-192.png', 'icon-512.png'];
self.addEventListener('install', (e) => { e.waitUntil(caches.open(V).then((c) => c.addAll(SHELL))); self.skipWaiting(); });
self.addEventListener('activate', (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== V).map((k) => caches.delete(k))))); self.clients.claim(); });
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || /\brunpod\.(ai|net)$/.test(u.hostname)) return;   // net: 워커에서 바로 받는 길. 결과를 저장해 두면 만들 때마다 몇 MB 씩 쌓임
  const lib = /cdn\.jsdelivr\.net|esm\.sh|fonts\.(googleapis|gstatic)\.com/.test(u.hostname);
  // 앱 화면은 새 판을 먼저 받아 보고(안 되면 저장본), 라이브러리는 저장본 먼저
  e.respondWith(lib
    ? caches.match(e.request).then((r) => r || fetch(e.request).then((res) => { const c = res.clone(); caches.open(V).then((s) => s.put(e.request, c)); return res; }))
    : fetch(e.request).then((res) => { const c = res.clone(); caches.open(V).then((s) => s.put(e.request, c)); return res; }).catch(() => caches.match(e.request)));
});
