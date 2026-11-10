// Jacobi-preconditioned conjugate gradients for the killed network, matrix-free.
//
// Operator: (A x)_u = p_u x_u - alpha p_u sum_{v ~ u} p_v x_v on active pixels (p_u > 0).
// Preconditioner: z = r / p. Every scalar (alpha, beta, r.z) stays on the GPU, so a command
// buffer can hold many iterations without a host round trip.
//
// Convergence is detected on the GPU: once r.r <= tol2 the reduce kernel records the iteration in
// S.done and every later dispatch returns immediately, so a command buffer may hold more
// iterations than needed at the cost of empty launches only.
//
// One iteration is five dispatches:
//   matvec     q = A d,                     partial sums of d.q
//   reduce(0)  alpha = rz / (d.q)
//   update     x += alpha d, r -= alpha q,  partial sums of r.z and r.r   (z = r / p)
//   reduce(1)  beta = rz' / rz, rz = rz', history[it] = r.r
//   direction  d = r / p + beta d

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint rows;
    uint cols;
    uint n;
    float alpha;
    float tol2;   // stop when r.r <= tol2
};

struct Scalars {
    float rz;     // r.z of the current residual
    float step;   // CG alpha of the current iteration
    float beta;
    float rr;     // r.r of the current residual
    uint done;    // iteration at which r.r <= tol2 (0 = not yet); every kernel then returns early
};

// Sum over a threadgroup; the result is valid in thread 0.
inline float tg_sum(float v, threadgroup float *shared, uint lid, uint lane, uint sid, uint nsimd) {
    v = simd_sum(v);
    if (lane == 0) shared[sid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (lid < nsimd) ? shared[lid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0) t = simd_sum(t);
    return t;
}

inline float inv_p(float p) { return p > 0.0f ? 1.0f / p : 0.0f; }

// r = b on active pixels, x = 0, d = r / p; partials of (r.z, r.r).
kernel void cg_init(device const float *p [[buffer(0)]],
                    device float *x [[buffer(1)]],
                    device float *r [[buffer(2)]],
                    device float *d [[buffer(3)]],
                    device float2 *partials [[buffer(4)]],
                    constant Params &P [[buffer(5)]],
                    uint gid [[thread_position_in_grid]],
                    uint lid [[thread_position_in_threadgroup]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sid [[simdgroup_index_in_threadgroup]],
                    uint nsimd [[simdgroups_per_threadgroup]]) {
    threadgroup float s0[32], s1[32];
    float rz = 0.0f, rr = 0.0f;
    if (gid < P.n) {
        float pu = p[gid];
        float ru = pu > 0.0f ? r[gid] : 0.0f;
        float zu = ru * inv_p(pu);
        x[gid] = 0.0f;
        r[gid] = ru;
        d[gid] = zu;
        rz = ru * zu;
        rr = ru * ru;
    }
    float a = tg_sum(rz, s0, lid, lane, sid, nsimd);
    float b = tg_sum(rr, s1, lid, lane, sid, nsimd);
    if (lid == 0) partials[tg] = float2(a, b);
}

// q = A d over a 2D grid; partials of d.q, one per threadgroup.
kernel void cg_matvec(device const float *p [[buffer(0)]],
                      device const float *d [[buffer(1)]],
                      device float *q [[buffer(2)]],
                      device float2 *partials [[buffer(3)]],
                      constant Params &P [[buffer(4)]],
                      device const Scalars &S [[buffer(5)]],
                      uint2 pos [[thread_position_in_grid]],
                      uint2 tgp [[threadgroup_position_in_grid]],
                      uint2 ntg [[threadgroups_per_grid]],
                      uint lid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sid [[simdgroup_index_in_threadgroup]],
                      uint nsimd [[simdgroups_per_threadgroup]]) {
    if (S.done) return;
    threadgroup float s0[32];
    float acc = 0.0f;
    uint j = pos.x, i = pos.y;
    if (i < P.rows && j < P.cols) {
        uint u = i * P.cols + j;
        float pu = p[u];
        float out = 0.0f;
        if (pu > 0.0f) {
            float s = 0.0f;
            bool up = i > 0, dn = i + 1 < P.rows, lf = j > 0, rt = j + 1 < P.cols;
            if (up) {
                uint v = u - P.cols;
                if (lf) s += p[v - 1] * d[v - 1];
                s += p[v] * d[v];
                if (rt) s += p[v + 1] * d[v + 1];
            }
            if (lf) s += p[u - 1] * d[u - 1];
            if (rt) s += p[u + 1] * d[u + 1];
            if (dn) {
                uint v = u + P.cols;
                if (lf) s += p[v - 1] * d[v - 1];
                s += p[v] * d[v];
                if (rt) s += p[v + 1] * d[v + 1];
            }
            float du = d[u];
            out = pu * (du - P.alpha * s);
            acc = du * out;
        }
        q[u] = out;
    }
    float t = tg_sum(acc, s0, lid, lane, sid, nsimd);
    if (lid == 0) partials[tgp.y * ntg.x + tgp.x] = float2(t, 0.0f);
}

// x += alpha d, r -= alpha q; partials of (r.z, r.r).
kernel void cg_update(device const float *p [[buffer(0)]],
                      device float *x [[buffer(1)]],
                      device float *r [[buffer(2)]],
                      device const float *d [[buffer(3)]],
                      device const float *q [[buffer(4)]],
                      device float2 *partials [[buffer(5)]],
                      constant Params &P [[buffer(6)]],
                      device const Scalars &S [[buffer(7)]],
                      uint gid [[thread_position_in_grid]],
                      uint lid [[thread_position_in_threadgroup]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sid [[simdgroup_index_in_threadgroup]],
                      uint nsimd [[simdgroups_per_threadgroup]]) {
    if (S.done) return;
    threadgroup float s0[32], s1[32];
    float rz = 0.0f, rr = 0.0f;
    if (gid < P.n) {
        float a = S.step;
        x[gid] += a * d[gid];
        float ru = r[gid] - a * q[gid];
        r[gid] = ru;
        rz = ru * ru * inv_p(p[gid]);
        rr = ru * ru;
    }
    float a = tg_sum(rz, s0, lid, lane, sid, nsimd);
    float b = tg_sum(rr, s1, lid, lane, sid, nsimd);
    if (lid == 0) partials[tg] = float2(a, b);
}

// d = r / p + beta d.
kernel void cg_direction(device const float *p [[buffer(0)]],
                         device const float *r [[buffer(1)]],
                         device float *d [[buffer(2)]],
                         constant Params &P [[buffer(3)]],
                         device const Scalars &S [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    if (S.done) return;
    if (gid < P.n) d[gid] = r[gid] * inv_p(p[gid]) + S.beta * d[gid];
}

// Sum `count` partials in one threadgroup (Kahan per thread), then update the scalars.
// mode 0: after matvec, step = rz / (d.q).
// mode 1: after update, beta = rz' / rz, rz = rz', rr, history[it] = rr.
// mode 2: after init, rz, rr, history[it] = rr.
kernel void cg_reduce(device const float2 *partials [[buffer(0)]],
                      device Scalars &S [[buffer(1)]],
                      device float *history [[buffer(2)]],
                      constant uint &count [[buffer(3)]],
                      constant uint &mode [[buffer(4)]],
                      constant uint &it [[buffer(5)]],
                      constant Params &P [[buffer(6)]],
                      uint lid [[thread_position_in_threadgroup]],
                      uint ntid [[threads_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sid [[simdgroup_index_in_threadgroup]],
                      uint nsimd [[simdgroups_per_threadgroup]]) {
    if (mode != 2 && S.done) return;
    threadgroup float s0[32], s1[32];
    float a = 0.0f, ca = 0.0f, b = 0.0f, cb = 0.0f;
    for (uint k = lid; k < count; k += ntid) {
        float2 v = partials[k];
        float ya = v.x - ca, ta = a + ya; ca = (ta - a) - ya; a = ta;
        float yb = v.y - cb, tb = b + yb; cb = (tb - b) - yb; b = tb;
    }
    float sa = tg_sum(a, s0, lid, lane, sid, nsimd);
    float sb = tg_sum(b, s1, lid, lane, sid, nsimd);
    if (lid == 0) {
        if (mode == 0) {
            S.step = (sa > 0.0f && isfinite(sa)) ? S.rz / sa : 0.0f;
        } else if (mode == 1) {
            S.beta = (S.rz > 0.0f) ? sa / S.rz : 0.0f;
            S.rz = sa;
            S.rr = sb;
            history[it] = sb;
            if (sb <= P.tol2) S.done = it;
        } else {
            S.rz = sa;
            S.rr = sb;
            S.step = 0.0f;
            S.beta = 0.0f;
            S.done = 0;
            history[it] = sb;
        }
    }
}
