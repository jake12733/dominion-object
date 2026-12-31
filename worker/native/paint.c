/* Dominion Object: 사진 맞춰 입히기(handler.py 의 _pv_*, photo_paint)와 텍스처 굽기(custom_nodes/dobj_fix.py 의 raster)에서 칸마다 도는 무거운 부분.
   만들기: python -m ziglang cc -target x86_64-linux-gnu.2.28 -mcpu=x86_64_v3 -O3 -shared -o bin/paint.so native/paint.c
   줄(y0~y1)로 나눠 여러 갈래에서 동시에 부른다 (ctypes 는 부르는 동안 GIL 을 놓음). 그림은 모두 float, 칸 가운데가 정수 자리 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef struct { const float *Z, *trust, *pic, *warp; const uint8_t *face; int32_t R, S, W; float A[9], d, f, cx, cy, prio, gain[3]; } View;

static inline float step3(float x, float a, float b) { float t = (x - a) / (b - a); t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3 - 2 * t); }
static inline float mn(float a, float b) { return a < b ? a : b; }
static inline float mx(float a, float b) { return a > b ? a : b; }

/* 그림 I (h x w x c) 를 (u, v) 에서 부드럽게 읽음 */
static inline void look(const float *I, int h, int w, int c, float u, float v, float *o) {
  if (!(u > 0)) u = 0; if (u > w - 1.001f) u = w - 1.001f; if (!(v > 0)) v = 0; if (v > h - 1.001f) v = h - 1.001f;
  int x = (int)u, y = (int)v; float fx = u - x, fy = v - y; const float *p = I + ((size_t)y * w + x) * c, *q = p + (size_t)w * c;
  for (int i = 0; i < c; i++) o[i] = (p[i] * (1 - fx) + p[i + c] * fx) * (1 - fy) + (q[i] * (1 - fx) + q[i + c] * fx) * fy;
}
API void sample(const float *I, int h, int w, int c, const float *u, const float *v, int64_t n, float *o) { for (int64_t i = 0; i < n; i++) look(I, h, w, c, u[i], v[i], o + i * c); }

/* 모델 그림(R 칸)의 자리 -> 사진의 자리 (어긋남 표 warp, W 칸) */
static inline void bend(const float *warp, int W, int R, float *u, float *v) {
  if (!warp) return;
  float k = (float)R / W, o[2]; look(warp, W, W, 2, (*u + .5f) / k - .5f, (*v + .5f) / k - .5f, o); *u += o[0] * k; *v += o[1] * k;
}
/* 사진 I (S 칸) 를 모델 그림 자리에 맞춰 다시 놓음: R x R x c */
API void unbend(const float *I, int S, int c, const float *warp, int W, int R, int y0, int y1, float *o) {
  float up = (float)S / R;
  for (int y = y0; y < y1; y++) for (int x = 0; x < R; x++) { float u = x, v = y; bend(warp, W, R, &u, &v); look(I, S, S, c, (u + .5f) * up - .5f, (v + .5f) * up - .5f, o + ((size_t)y * R + x) * c); }
}
/* k x k 칸 평균으로 줄임 */
API void shrink(const float *I, int S, int k, int c, int y0, int y1, float *o) {
  int R = S / k; float s = 1.f / (k * k);
  for (int y = y0; y < y1; y++) { float *r = o + (size_t)y * R * c; for (int i = 0; i < R * c; i++) r[i] = 0;
    for (int j = 0; j < k; j++) { const float *p = I + (size_t)(y * k + j) * S * c; for (int x = 0; x < R; x++) for (int i = 0; i < k; i++) for (int a = 0; a < c; a++) r[x * c + a] += p[(x * k + i) * c + a]; }
    for (int i = 0; i < R * c; i++) r[i] *= s; }
}

typedef struct { float ax, ay, bx, by, cx, cy, d; int x0, x1, y0, y1; } Tri;
static inline int tri(const float *p, const float *q, const float *r, int W, int y0, int y1, Tri *t) {
  float lx = mn(mn(p[0], q[0]), r[0]) - .5f, hx = mx(mx(p[0], q[0]), r[0]) - .5f, ly = mn(mn(p[1], q[1]), r[1]) - .5f, hy = mx(mx(p[1], q[1]), r[1]) - .5f;
  if (hy < y0 - 1 || ly > y1 || hx < -1 || lx > W) return 0;
  t->x0 = lx > 0 ? (int)lx : 0; t->x1 = hx < W - 1 ? (int)ceilf(hx) : W - 1; t->y0 = ly > y0 ? (int)ly : y0; t->y1 = hy < y1 - 1 ? (int)ceilf(hy) : y1 - 1;
  t->ax = p[0]; t->ay = p[1]; t->bx = q[0] - p[0]; t->by = q[1] - p[1]; t->cx = r[0] - p[0]; t->cy = r[1] - p[1]; t->d = t->bx * t->cy - t->by * t->cx; if (fabsf(t->d) < 1e-9f) return 0; t->d = 1 / t->d; return 1;
}
static inline int hit(const Tri *t, int x, int y, float *a, float *b, float *c) {
  float px = x + .5f - t->ax, py = y + .5f - t->ay; *b = (px * t->cy - py * t->cx) * t->d; *c = (t->bx * py - t->by * px) * t->d; *a = 1 - *b - *c; return *a >= -1e-4f && *b >= -1e-4f && *c >= -1e-4f;
}

/* 그물을 카메라로 그림. xy: 꼭짓점의 화면 자리, z: 깊이. Z 는 무한대, T 는 -1 로 채워서 넘김 */
API void draw(const float *xy, const float *z, const float *uv, const int32_t *F, int nf, const float *tex, int H, int W, int R, int y0, int y1, float *G, float *Z, int32_t *T) {
  Tri t; float a, b, c;
  for (int i = 0; i < nf; i++) { const int32_t *f = F + 3 * i; if (!tri(xy + 2 * f[0], xy + 2 * f[1], xy + 2 * f[2], R, y0, y1, &t)) continue;
    for (int y = t.y0; y <= t.y1; y++) for (int x = t.x0; x <= t.x1; x++) if (hit(&t, x, y, &a, &b, &c)) { float q = z[f[0]] * a + z[f[1]] * b + z[f[2]] * c; size_t j = (size_t)y * R + x; if (q < Z[j]) { Z[j] = q; T[j] = i; } } }
  for (int y = y0; y < y1; y++) for (int x = 0; x < R; x++) { size_t j = (size_t)y * R + x; if (T[j] < 0) { G[3 * j] = G[3 * j + 1] = G[3 * j + 2] = 0; continue; }
    const int32_t *f = F + 3 * T[j]; tri(xy + 2 * f[0], xy + 2 * f[1], xy + 2 * f[2], R, y0, y1, &t); hit(&t, x, y, &a, &b, &c); const float *p = uv + 2 * f[0], *q = uv + 2 * f[1], *r = uv + 2 * f[2];
    look(tex, H, W, 3, (p[0] * a + q[0] * b + r[0] * c) * W - .5f, (p[1] * a + q[1] * b + r[1] * c) * H - .5f, G + 3 * j); }
}

/* 펼친 그림(W x W)의 칸마다 어느 삼각형의 어디인가 (겹치면 앞 번호). T 는 -1 로 채워서 넘김, B: 세 꼭짓점의 몫 */
API void raster(const float *UV, const int32_t *F, int nf, int W, int y0, int y1, int32_t *T, float *B) {
  Tri t; float a, b, c;
  for (int i = 0; i < nf; i++) { const int32_t *f = F + 3 * i; float q[3][2]; for (int k = 0; k < 3; k++) { q[k][0] = UV[2 * f[k]] * W; q[k][1] = UV[2 * f[k] + 1] * W; } if (!tri(q[0], q[1], q[2], W, y0, y1, &t)) continue;
    for (int y = t.y0; y <= t.y1; y++) for (int x = t.x0; x <= t.x1; x++) { size_t j = (size_t)y * W + x; if (T[j] < 0 && hit(&t, x, y, &a, &b, &c) && mn(a, mn(b, c)) >= -1e-6f) { T[j] = i; B[3 * j] = a; B[3 * j + 1] = b; B[3 * j + 2] = c; } } }
}

/* 펼친 조각 하나의 테두리가 스스로 엇갈리나 (ComfyUI 의 _uv_boundary_self_intersects 와 같은 셈). q: 꼭짓점 자리, f: 면 n 개, e: 면마다 이웃 면 (테두리는 음수) */
API int crossed(const double *q, const int64_t *f, const int64_t *e, int64_t n) {
#pragma STDC FP_CONTRACT OFF
  const double E = 1e-9, U = 1.0 - 1e-9; int m = 0, hit = 0; double *x = malloc(sizeof(double) * 12 * (n + 1)), *y = x + 3 * n, *dx = y + 3 * n, *dy = dx + 3 * n; if (!x) return -1;
  for (int64_t i = 0; i < 3 * n; i++) if (e[i] < 0) { const double *a = q + 2 * f[i], *b = q + 2 * f[i % 3 == 2 ? i - 2 : i + 1]; x[m] = a[0]; y[m] = a[1]; dx[m] = b[0] - a[0]; dy[m++] = b[1] - a[1]; }
  for (int i = 0; i < m && !hit; i++) { double X = x[i], Y = y[i], P = dx[i], Q = dy[i];
    for (int j = 0; j < m; j++) { double d = P * dy[j] - Q * dx[j], rx = x[j] - X, ry = y[j] - Y, t = (rx * dy[j] - ry * dx[j]) / d, u = (rx * Q - ry * P) / d; hit |= (fabs(d) >= E) & (t > E) & (t < U) & (u > E) & (u < U); } }
  free(x); return hit;
}

/* 사진들이 이 점(자리 p, 법선 n; 물건 기준)을 얼마나 잘 봤나. 돌려줌: 믿을 만한 정도. at: 모델 그림에서의 자리, sc: 고를 때 점수 */
static inline float seen(const View *v, const float *p, const float *n, float *at, float *sc) {
  const float *A = v->A; float x = p[0] * A[0] + p[1] * A[3] + p[2] * A[6], y = p[0] * A[1] + p[1] * A[4] + p[2] * A[7], w = p[0] * A[2] + p[1] * A[5] + p[2] * A[8], nx = n[0] * A[0] + n[1] * A[3] + n[2] * A[6], ny = n[0] * A[1] + n[1] * A[4] + n[2] * A[7], nz = n[0] * A[2] + n[1] * A[5] + n[2] * A[8];
  float z = v->d - w, r = v->f / z; at[0] = x * r + v->cx; at[1] = v->cy - y * r; float cs = (-nx * x - ny * y + nz * z) / (sqrtf((nx * nx + ny * ny + nz * nz) * (x * x + y * y + z * z)) + 1e-9f); int R = v->R, i = (int)lrintf(at[0]), j = (int)lrintf(at[1]);
  i = i < 0 ? 0 : i > R - 1 ? R - 1 : i; j = j < 0 ? 0 : j > R - 1 ? R - 1 : j; size_t k = (size_t)j * R + i; float g = z <= v->Z[k] + .012f ? step3(cs, .2f, .5f) * v->trust[k] : 0; *sc = g * mx(0, mn(1, cs)) * v->prio; return g;
}
API void weigh(const View *v, const float *P, const float *N, int n, float *at, float *g, float *sc) { for (int i = 0; i < n; i++) g[i] = seen(v, P + 3 * i, N + 3 * i, at + 2 * i, sc + i); }

/* 펼친 그림을 채움. P: 자리(가운데 0, 긴 변 1), X: 꼭짓점의 색 보정(로그), wm: 사진이 덮은 정도(그물이 없는 칸은 -1 로 둠). 돌려줌: 사진이 반 넘게 덮은 칸 수 */
API int64_t bake(const float *UV, const int32_t *F, int nf, const float *P, const float *N, const float *X, const float *tex, int H, int W, const View *V, int nv, int y0, int y1, float *out, float *wm) {
  Tri t; float b[3]; int64_t good = 0; const float E = 24;
  for (int i = 0; i < nf; i++) { const int32_t *f = F + 3 * i; float q[3][2]; for (int k = 0; k < 3; k++) { q[k][0] = UV[2 * f[k]] * W; q[k][1] = UV[2 * f[k] + 1] * H; } if (!tri(q[0], q[1], q[2], W, y0, y1, &t)) continue;
    for (int y = t.y0; y <= t.y1; y++) for (int x = t.x0; x <= t.x1; x++) { if (!hit(&t, x, y, b, b + 1, b + 2)) continue;
      float p[3] = {0}, n[3] = {0}, l[3] = {0}, at[8][2], sc[8], top = 1e-6f, g = 0, sum = 1e-6f, ph[3] = {0}, c[3]; size_t j = (size_t)y * W + x; float *o = out + 3 * j; const float *s = tex + 3 * j;
      for (int k = 0; k < 3; k++) for (int a = 0; a < 3; a++) { p[a] += P[3 * f[k] + a] * b[k]; n[a] += N[3 * f[k] + a] * b[k]; l[a] += X[3 * f[k] + a] * b[k]; }
      for (int k = 0; k < nv; k++) { sc[k] = 0; if (V[k].face[i]) { float w = seen(V + k, p, n, at[k], sc + k); g = mx(g, w); top = mx(top, sc[k]); } }
      for (int k = 0; k < nv; k++) { float w = sc[k] / top; w *= w; w *= w; sc[k] = w * w; sum += sc[k]; } /* 겹치는 곳은 가장 똑바로 본 사진 위주로 (반반 섞으면 겹쳐 보임) */
      for (int a = 0; a < 3; a++) o[a] = (s[a] + E) * expf(l[a]) - E;
      if (g > .003f) { for (int k = 0; k < nv; k++) { const View *v = V + k; float w = sc[k] / sum; if (w < .01f) continue; float u = at[k][0], h = at[k][1], up = (float)v->S / v->R; bend(v->warp, v->W, v->R, &u, &h); look(v->pic, v->S, v->S, 3, (u + .5f) * up - .5f, (h + .5f) * up - .5f, c); for (int a = 0; a < 3; a++) ph[a] += ((c[a] + E) * v->gain[a] - E) * w; }
        for (int a = 0; a < 3; a++) o[a] += (ph[a] - o[a]) * g; }
      wm[j] = g; good += g > .5f; } }
  return good;
}

/* 조각 바깥 여백 reach 칸을 가장 가까운 칸 색으로 채움 */
API void bleed(float *I, float *wm, int H, int W, int reach) {
  int32_t *q = malloc(sizeof(int32_t) * H * W), *e = q, *b = q; if (!q) return;
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { int j = y * W + x; if (wm[j] >= 0 && ((x && wm[j - 1] < 0) || (x < W - 1 && wm[j + 1] < 0) || (y && wm[j - W] < 0) || (y < H - 1 && wm[j + W] < 0))) *e++ = j; }
  for (int r = 0; r < reach; r++) { int32_t *s = e; for (; b < s; b++) { int j = *b, x = j % W, y = j / W, d[4] = {x ? j - 1 : j, x < W - 1 ? j + 1 : j, y ? j - W : j, y < H - 1 ? j + W : j};
      for (int k = 0; k < 4; k++) { int i = d[k]; if (wm[i] >= 0) continue; wm[i] = wm[j]; for (int a = 0; a < 3; a++) I[3 * i + a] = I[3 * j + a]; *e++ = i; } } }
  free(q);
}
/* m <= th 인 칸까지의 거리 (두 번 훑는 근사) */
API void inside(const float *m, int R, float th, float *d) {
  for (int i = 0; i < R * R; i++) d[i] = m[i] > th ? 1e4f : 0;
  for (int y = 0; y < R; y++) for (int x = 0; x < R; x++) { float *p = d + (size_t)y * R + x, v = *p; if (x) v = mn(v, p[-1] + 1); if (y) { v = mn(v, p[-R] + 1); if (x) v = mn(v, p[-R - 1] + 1.4142f); if (x < R - 1) v = mn(v, p[-R + 1] + 1.4142f); } *p = v; }
  for (int y = R - 1; y >= 0; y--) for (int x = R - 1; x >= 0; x--) { float *p = d + (size_t)y * R + x, v = *p; if (x < R - 1) v = mn(v, p[1] + 1); if (y < R - 1) { v = mn(v, p[R] + 1); if (x < R - 1) v = mn(v, p[R + 1] + 1.4142f); if (x) v = mn(v, p[R - 1] + 1.4142f); } *p = v; }
}
/* 가우시안 흐리기 (scipy gaussian_filter 와 같은 값: 가장자리는 거울, cut * s 칸까지). I, o: n x n x c */
static inline int mir(int i, int n) { i = i < 0 ? -1 - i : i; i %= 2 * n; return i < n ? i : 2 * n - 1 - i; }
API void blur(const float *I, int n, int c, float s, float cut, float *o) {
  int r = (int)(cut * s + .5f), W = n * c; float *w = malloc(sizeof(float) * (r + 1 + W + (n + 2 * r) * c)), *t = w + r + 1, *p = t + W, sum = 0;
  for (int k = 0; k <= r; k++) { w[k] = expf(-.5f * k * k / (s * s)); sum += k ? 2 * w[k] : w[k]; }
  for (int k = 0; k <= r; k++) w[k] /= sum;
  for (int y = 0; y < n; y++) { const float *m = I + (size_t)y * W; float *q = o + (size_t)y * W; for (int i = 0; i < W; i++) t[i] = m[i] * w[0];
    for (int k = 1; k <= r; k++) { const float *a = I + (size_t)mir(y - k, n) * W, *b = I + (size_t)mir(y + k, n) * W; float g = w[k]; for (int i = 0; i < W; i++) t[i] += g * (a[i] + b[i]); }
    for (int x = -r; x < n + r; x++) for (int a = 0; a < c; a++) p[(x + r) * c + a] = t[mir(x, n) * c + a];
    m = p + r * c; for (int i = 0; i < W; i++) q[i] = m[i] * w[0];
    for (int k = 1; k <= r; k++) { const float *a = m - k * c, *b = m + k * c; float g = w[k]; for (int i = 0; i < W; i++) q[i] += g * (a[i] + b[i]); } }
  free(w);
}
/* 점들을 카메라(수 13개: 축 9, 거리, 초점, 가운데 2)로 찍음 (칸마다 가장 가까운 점): N x N x 4 (색 3, 있음 1). z, t: N x N 작업장 */
static void splat(const float *P, const float *C, int n, const float *A, int N, float *z, int32_t *t, float *o) {
  float D = A[9], f = A[10], cx = A[11], cy = A[12]; for (int i = 0; i < N * N; i++) { z[i] = -1e9f; t[i] = -1; }
  for (int i = 0; i < n; i++) { const float *p = P + 3 * i; float x = p[0] * A[0] + p[1] * A[1] + p[2] * A[2], y = p[0] * A[3] + p[1] * A[4] + p[2] * A[5], w = p[0] * A[6] + p[1] * A[7] + p[2] * A[8], k = f / (D - w), u = (cx + x * k) * N, v = (cy - y * k) * N; if (!(u >= 0 && u < N && v >= 0 && v < N)) continue; int j = (int)v * N + (int)u; if (w > z[j]) { z[j] = w; t[j] = i; } }
  for (int i = 0; i < N * N; i++) { for (int a = 0; a < 3; a++) o[4 * i + a] = t[i] < 0 ? 0 : C[3 * t[i] + a]; o[4 * i + 3] = t[i] >= 0; }
}
/* 카메라 nc 개로 찍어 s 만큼 흐린 그림이 사진 T(같이 흐린 색 3, 윤곽 1)와 얼마나 다른가. o: 카메라마다 윤곽 차이 N*N, 색 차이 N*N*3 (밝기·색조 차이는 한 값으로 맞춘 뒤) */
API void gaps(const float *P, const float *C, int n, const float *cam, int nc, int N, float s, const float *T, float *o) {
  int m = N * N; float *z = malloc(sizeof(float) * m * 10), *a = z + 2 * m, *b = a + 4 * m;
  for (int k = 0; k < nc; k++, o += 4 * m) { double t[3] = {0}, q[3] = {0}; splat(P, C, n, cam + 13 * k, N, z, (int32_t *)z + m, a); blur(a, N, 4, s, 2.5f, b);
    for (int i = 0; i < m; i++) { float w = mn(b[4 * i + 3], T[4 * i + 3]); for (int j = 0; j < 3; j++) { t[j] += T[4 * i + j] * w; q[j] += b[4 * i + j] * w; } }
    for (int j = 0; j < 3; j++) t[j] /= q[j] > 1 ? q[j] : 1;
    for (int i = 0; i < m; i++) { float w = mn(b[4 * i + 3], T[4 * i + 3]); w = sqrtf(mx(w, 0)) / 112; o[i] = (b[4 * i + 3] - T[4 * i + 3]) * 1.5f; for (int j = 0; j < 3; j++) o[m + 3 * i + j] = (b[4 * i + j] * (float)t[j] - T[4 * i + j]) * w; } }
  free(z);
}
/* 세로축 yaw, 기울기 pitch(ang 에 둘씩)로 돌린 작은 그림 k0~k1: 보통 사진 거리, 긴 변이 .9 N 이 되게 가운데에(_og_fit 과 같은 자리). 2 x 2 로 잘게 찍어 평균. o: N x N x 4 (색 3, 있음 1) */
API void turns(const float *P, const float *C, int n, const float *ang, int N, int k0, int k1, float *o) {
  int S = 2 * N; float *q = malloc(sizeof(float) * (3 * n + 2 * S * S)), *z = q + 3 * n; int32_t *t = (int32_t *)z + S * S;
  for (int k = k0; k < k1; k++) { float c = cosf(ang[2 * k]), s = sinf(ang[2 * k]), a = cosf(ang[2 * k + 1]), b = sinf(ang[2 * k + 1]), lx = 1e9f, hx = -1e9f, ly = 1e9f, hy = -1e9f, *g = o + (size_t)k * N * N * 4;
    for (int i = 0; i < n; i++) { const float *p = P + 3 * i; float x = p[0] * c + p[2] * s, w = p[2] * c - p[0] * s, y = p[1] * a - w * b; w = p[1] * b + w * a; float f = 2 / (2 - w); x *= f; y *= f; q[3 * i] = x; q[3 * i + 1] = y; q[3 * i + 2] = w; lx = mn(lx, x); hx = mx(hx, x); ly = mn(ly, y); hy = mx(hy, y); }
    float wx = mx(hx - lx, 1e-6f), wy = mx(hy - ly, 1e-6f), r = .9f * N / mx(wx, wy); int cw = (int)mx(1, rintf(wx * r)), ch = (int)mx(1, rintf(wy * r)); float ox = (N - cw) / 2 * 2, oy = (N - ch) / 2 * 2, kx = 2 * cw / wx, ky = 2 * ch / wy;
    for (int i = 0; i < S * S; i++) { z[i] = -1e9f; t[i] = -1; }
    for (int i = 0; i < n; i++) { int u = (int)(ox + mn((q[3 * i] - lx) * kx, 2 * cw - .001f)), v = (int)(oy + mn((hy - q[3 * i + 1]) * ky, 2 * ch - .001f)), j = v * S + u; if (q[3 * i + 2] > z[j]) { z[j] = q[3 * i + 2]; t[j] = i; } }
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { float l[3] = {0}, *e = g + 4 * (y * N + x); int m = 0; for (int i = 0; i < 4; i++) { int j = t[(2 * y + i / 2) * S + 2 * x + i % 2]; if (j < 0) continue; m++; for (int h = 0; h < 3; h++) l[h] += C[3 * j + h]; }
      e[3] = m > 1; for (int h = 0; h < 3; h++) e[h] = m > 1 ? l[h] / m : 0; } }
  free(q);
}
/* 부드러운 어긋남 풀기: 칸마다 [a m; m b] w + lam * (이웃과의 차이) = k 를 켤레기울기로. on: 물체 칸, k: n x n x 2 (바뀜), x: 답 */
API void relax(const float *a, const float *b, const float *m, const uint8_t *on, float lam, int n, int its, float *k, float *x) {
  int s = n * n; float *p = malloc(sizeof(float) * s * 5), *q = p + 2 * s, *d = p + 4 * s; double r0 = 0, stop;
  for (int i = 0; i < s; i++) { int X = i % n, Y = i / n, c = on[i] ? (X && on[i - 1]) + (X < n - 1 && on[i + 1]) + (Y && on[i - n]) + (Y < n - 1 && on[i + n]) : 0; d[i] = lam * c + 1e-3f; x[2 * i] = x[2 * i + 1] = 0; p[2 * i] = k[2 * i] / (a[i] + d[i]); p[2 * i + 1] = k[2 * i + 1] / (b[i] + d[i]); r0 += k[2 * i] * p[2 * i] + k[2 * i + 1] * p[2 * i + 1]; }
  stop = 1e-5 * r0;
  for (int t = 0; t < its && r0 > 1e-20; t++) { double e = 0, r1 = 0;
    for (int i = 0; i < s; i++) { int X = i % n, Y = i / n; float u = p[2 * i], v = p[2 * i + 1], g = d[i] * u, h = d[i] * v; if (on[i]) { if (X && on[i - 1]) { g -= lam * p[2 * i - 2]; h -= lam * p[2 * i - 1]; } if (X < n - 1 && on[i + 1]) { g -= lam * p[2 * i + 2]; h -= lam * p[2 * i + 3]; } if (Y && on[i - n]) { g -= lam * p[2 * (i - n)]; h -= lam * p[2 * (i - n) + 1]; } if (Y < n - 1 && on[i + n]) { g -= lam * p[2 * (i + n)]; h -= lam * p[2 * (i + n) + 1]; } }
      q[2 * i] = g + a[i] * u + m[i] * v; q[2 * i + 1] = h + m[i] * u + b[i] * v; e += u * q[2 * i] + v * q[2 * i + 1]; }
    float al = r0 / (e > 1e-12 ? e : 1e-12); for (int i = 0; i < 2 * s; i++) { x[i] += al * p[i]; k[i] -= al * q[i]; } for (int i = 0; i < s; i++) { float g = k[2 * i] / (a[i] + d[i]), h = k[2 * i + 1] / (b[i] + d[i]); r1 += k[2 * i] * g + k[2 * i + 1] * h; q[2 * i] = g; q[2 * i + 1] = h; }
    if (r1 <= stop) break; float be = r1 / r0; for (int i = 0; i < 2 * s; i++) p[i] = q[i] + be * p[i]; r0 = r1; }
  free(p);
}
