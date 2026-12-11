// Coalesced warp-dot batched matmul CUDA kernels.
#include <tessera/1/core>

#ifndef BM_WARPS
#define BM_WARPS 4u
#endif
#ifndef BM_COLS
#define BM_COLS 4u
#endif
#ifndef BM_MIN_BLK
#define BM_MIN_BLK 4u
#endif
#ifndef BM_X_BF16
#define BM_X_BF16 0
#endif
#ifndef BM_W_BF16
#define BM_W_BF16 0
#endif
#ifndef BM_Y_BF16
#define BM_Y_BF16 0
#endif
#ifndef BM_EVICT
#define BM_EVICT 0
#endif
#ifndef BM_HW16
#define BM_HW16 0
#endif
#ifndef BM_U4
#define BM_U4 0
#endif

#if defined(TESSERA_CUDA)

using namespace tessera;

namespace {

constexpr u32 BM_STEP = 128u;
constexpr u32 BM_SUBW = BM_HW16 ? 16u : 32u;

TESSERA_FN float bm_bf_lo(u32 u) { return __uint_as_float(u << 16u); }
TESSERA_FN float bm_bf_hi(u32 u) { return __uint_as_float(u & 0xffff0000u); }

TESSERA_FN float bm_dot2(u32 a, u32 b, float acc) {
    return fmaf(bm_bf_hi(a), bm_bf_hi(b), fmaf(bm_bf_lo(a), bm_bf_lo(b), acc));
}

TESSERA_FN float bm_dot8(uint4 a, uint4 b, float acc) {
    acc = bm_dot2(a.x, b.x, acc);
    acc = bm_dot2(a.y, b.y, acc);
    acc = bm_dot2(a.z, b.z, acc);
    return bm_dot2(a.w, b.w, acc);
}

TESSERA_FN uint4 bm_ld_nc_v4(const void* p) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

TESSERA_FN uint4 bm_ld_w_v4(const void* p) {
#if BM_EVICT
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    return bm_ld_nc_v4(p);
#endif
}

template <bool BF16>
TESSERA_FN float bm_ld1(const void* p, u64 off) {
    if constexpr (BF16) return prim::from_bf16(static_cast<const u16*>(p)[off]);
    else return static_cast<const float*>(p)[off];
}

template <bool BF16>
TESSERA_FN void bm_st1(void* p, u64 off, float v) {
    if constexpr (BF16) static_cast<u16*>(p)[off] = prim::to_bf16(v);
    else static_cast<float*>(p)[off] = v;
}

template <bool BF16>
TESSERA_FN float4 bm_ld4(const void* p, u64 off) {
    if constexpr (!BF16) {
        return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    } else {
        uint2 u = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off);
        return make_float4(bm_bf_lo(u.x), bm_bf_hi(u.x), bm_bf_lo(u.y), bm_bf_hi(u.y));
    }
}

TESSERA_FN float bm_dot4(float4 a, float4 b, float acc) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
}

template <u32 SUBW, bool Y_BF16>
TESSERA_FN void bm_store_red(
    void* __restrict__ out, u64 obase, u32 row, u32 col, u32 m, u32 n, u32 tid, u32 lane,
    float s) {
    u32 mask = (SUBW == 16u) ? (0xffffu << (tid & 16u)) : 0xffffffffu;
#pragma unroll
    for (u32 d = SUBW >> 1u; d > 0u; d >>= 1u) s += __shfl_xor_sync(mask, s, int(d));
    if (lane == 0u && col < n && row < m) bm_st1<Y_BF16>(out, obase + u64(row) * u64(n) + u64(col), s);
}

template <u32 MT, u32 NC, bool X_BF16, bool W_BF16>
TESSERA_FN void bm_step4(
    const void* __restrict__ x, const u64 (&xrow)[MT], const void* __restrict__ w,
    const u64 (&wrow)[NC], u32 off, float (&acc)[NC][MT]) {
    float4 xv[MT];
#pragma unroll
    for (u32 r = 0u; r < MT; r++) xv[r] = bm_ld4<X_BF16>(x, xrow[r] + off);
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        float4 wv = bm_ld4<W_BF16>(w, wrow[c] + off);
#pragma unroll
        for (u32 r = 0u; r < MT; r++) acc[c][r] = bm_dot4(xv[r], wv, acc[c][r]);
    }
}

template <u32 MT, u32 NC, bool X_BF16, bool W_BF16>
TESSERA_FN void bm_loop4(
    const void* __restrict__ x, const u64 (&xrow)[MT], const void* __restrict__ w,
    const u64 (&wrow)[NC], u32 k, u32 lane, float (&acc)[NC][MT]) {
    u32 off = lane << 2u;
    for (; off + BM_STEP < k; off += BM_STEP * 2u) {
        bm_step4<MT, NC, X_BF16, W_BF16>(x, xrow, w, wrow, off, acc);
        bm_step4<MT, NC, X_BF16, W_BF16>(x, xrow, w, wrow, off + BM_STEP, acc);
    }
    if (off < k) bm_step4<MT, NC, X_BF16, W_BF16>(x, xrow, w, wrow, off, acc);
}

template <u32 MT, u32 NC>
TESSERA_FN void bm_step8(
    const u16* __restrict__ x, const u64 (&xrow)[MT], const u16* __restrict__ w,
    const u64 (&wrow)[NC], u32 off, float (&acc)[NC][MT]) {
    uint4 xv[MT];
#pragma unroll
    for (u32 r = 0u; r < MT; r++) xv[r] = bm_ld_nc_v4(x + xrow[r] + off);
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        uint4 wv = bm_ld_w_v4(w + wrow[c] + off);
#pragma unroll
        for (u32 r = 0u; r < MT; r++) acc[c][r] = bm_dot8(xv[r], wv, acc[c][r]);
    }
}

template <u32 MT, u32 NC, u32 SUBW, bool Y_BF16>
TESSERA_FN void bm_stream_one(
    const u16* __restrict__ x, const u64 (&xrow)[MT], const u16* __restrict__ w, u64 wbase,
    void* __restrict__ out, u32 b, u32 m, u32 n, u32 k, u32 col0, u32 r0, u32 tid, u32 lane) {
    u32 loff = lane << 3u;
    uint4 x0[MT];
#pragma unroll
    for (u32 r = 0u; r < MT; r++) x0[r] = bm_ld_nc_v4(x + xrow[r] + loff);
    u64 obase = u64(b) * u64(m) * u64(n);
#pragma unroll
    for (u32 c = 0u; c < NC; c++) {
        u32 col = (col0 + c < n) ? (col0 + c) : (n - 1u);
        uint4 w0 = bm_ld_w_v4(w + wbase + u64(col) * u64(k) + loff);
#pragma unroll
        for (u32 r = 0u; r < MT; r++) {
            float s = bm_dot8(x0[r], w0, 0.0f);
            bm_store_red<SUBW, Y_BF16>(out, obase, r0 + r, col0 + c, m, n, tid, lane, s);
        }
    }
}

template <u32 MT, u32 NC>
TESSERA_FN void bm_dot_body(
    const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ out,
    u32 m, u32 n, u32 k, u32 x_div, u32 batches) {
    constexpr bool XB = BM_X_BF16 != 0;
    constexpr bool WB = BM_W_BF16 != 0;
    constexpr bool YB = BM_Y_BF16 != 0;
    constexpr u32 SUBW = BM_SUBW;
    constexpr u32 GROUPS_PER_CTA = BM_WARPS * (32u / SUBW);

    u32 rtiles = (m + MT - 1u) / MT;
    u32 b = blockIdx.x / rtiles, ty = blockIdx.x - b * rtiles;
    if (b >= batches) return;
    u32 tid = threadIdx.x, grp = tid / SUBW, lane = tid & (SUBW - 1u);
    u32 col0 = (blockIdx.y * GROUPS_PER_CTA + grp) * NC, r0 = ty * MT;
    if (col0 >= n || r0 >= m) return;

    u64 wbase = u64(b) * u64(n) * u64(k);
    u64 xrow[MT];
#pragma unroll
    for (u32 r = 0u; r < MT; r++) {
        u64 row = u64(b) * u64(m) + u64(min(r0 + r, m - 1u));
        xrow[r] = (row / u64(x_div)) * u64(k);
    }

#if BM_HW16
    if constexpr (XB && WB) {
        bool v8 = ((k & 7u) == 0u) && ((reinterpret_cast<u64>(x) & 15ull) == 0ull) &&
                  ((reinterpret_cast<u64>(w) & 15ull) == 0ull);
        if (v8 && k == SUBW * 8u) {
            bm_stream_one<MT, NC, SUBW, YB>(
                static_cast<const u16*>(x), xrow, static_cast<const u16*>(w), wbase, out, b, m, n,
                k, col0, r0, tid, lane);
            return;
        }
    }
#elif BM_U4
    if constexpr (XB && WB) {
        bool v8 = ((k & 7u) == 0u) && ((reinterpret_cast<u64>(x) & 15ull) == 0ull) &&
                  ((reinterpret_cast<u64>(w) & 15ull) == 0ull);
        if (v8) {
            u64 wrow[NC];
            wrow[0] = wbase + u64(col0) * u64(k);
#pragma unroll
            for (u32 c = 1u; c < NC; c++)
                wrow[c] = (col0 + c < n) ? (wrow[0] + u64(c) * u64(k)) : wrow[0];
            float acc[NC][MT];
#pragma unroll
            for (u32 c = 0u; c < NC; c++)
#pragma unroll
                for (u32 r = 0u; r < MT; r++) acc[c][r] = 0.0f;
            constexpr u32 STEP8 = SUBW * 8u;
            const u16* xp = static_cast<const u16*>(x);
            const u16* wp = static_cast<const u16*>(w);
            u32 off = lane << 3u;
            for (; off + STEP8 < k; off += STEP8 * 2u) {
                bm_step8<MT, NC>(xp, xrow, wp, wrow, off, acc);
                bm_step8<MT, NC>(xp, xrow, wp, wrow, off + STEP8, acc);
            }
            if (off < k) bm_step8<MT, NC>(xp, xrow, wp, wrow, off, acc);
            u64 obase = u64(b) * u64(m) * u64(n);
#pragma unroll
            for (u32 c = 0u; c < NC; c++)
#pragma unroll
                for (u32 r = 0u; r < MT; r++)
                    bm_store_red<SUBW, YB>(out, obase, r0 + r, col0 + c, m, n, tid, lane, acc[c][r]);
            return;
        }
    }
#endif

    u64 wrow[NC];
    wrow[0] = wbase + u64(col0) * u64(k);
#pragma unroll
    for (u32 c = 1u; c < NC; c++) wrow[c] = (col0 + c < n) ? (wrow[0] + u64(c) * u64(k)) : wrow[0];
    float acc[NC][MT];
#pragma unroll
    for (u32 c = 0u; c < NC; c++)
#pragma unroll
        for (u32 r = 0u; r < MT; r++) acc[c][r] = 0.0f;

    u64 x_al_mask = XB ? 7ull : 15ull;
    u64 w_al_mask = WB ? 7ull : 15ull;
    bool vec = !BM_HW16 && ((k & 3u) == 0u) && ((reinterpret_cast<u64>(x) & x_al_mask) == 0ull) &&
               ((reinterpret_cast<u64>(w) & w_al_mask) == 0ull);
    if (vec) {
        bm_loop4<MT, NC, XB, WB>(x, xrow, w, wrow, k, lane, acc);
    } else {
        for (u32 off = lane; off < k; off += SUBW) {
            float xv[MT];
#pragma unroll
            for (u32 r = 0u; r < MT; r++) xv[r] = bm_ld1<XB>(x, xrow[r] + off);
#pragma unroll
            for (u32 c = 0u; c < NC; c++) {
                float wv = bm_ld1<WB>(w, wrow[c] + off);
#pragma unroll
                for (u32 r = 0u; r < MT; r++) acc[c][r] = fmaf(xv[r], wv, acc[c][r]);
            }
        }
    }

    u64 obase = u64(b) * u64(m) * u64(n);
#pragma unroll
    for (u32 c = 0u; c < NC; c++)
#pragma unroll
        for (u32 r = 0u; r < MT; r++)
            bm_store_red<SUBW, YB>(out, obase, r0 + r, col0 + c, m, n, tid, lane, acc[c][r]);
}

}  // namespace

#define BM_DOT_ENTRY(NAME, MT)                                                                   \
    extern "C" __global__ __launch_bounds__(BM_WARPS * 32u, BM_MIN_BLK) void NAME(               \
        const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ out, u32 m,   \
        u32 n, u32 k, u32 x_div, u32 batches) {                                                  \
        bm_dot_body<MT, BM_COLS>(x, w, out, m, n, k, x_div, batches);                            \
    }

BM_DOT_ENTRY(cuda_batched_dot_m1, 1u)
BM_DOT_ENTRY(cuda_batched_dot_m2, 2u)
BM_DOT_ENTRY(cuda_batched_dot_m4, 4u)

#endif
