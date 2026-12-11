// Fused tree-masked DSA Lightning Indexer and standalone tree-causal mask kernels.

#include "tree_common.cuh"
#include <tessera/1/mma>

#if defined(TESSERA_CUDA)

namespace {

constexpr u32 TREE_IDX_MAX_Q = 8192u;
constexpr u32 TREE_IDX_MAX_W = 128u;
constexpr u32 TREE_TC_WORDS = 4096u;

struct alignas(16) tree_idx_tc_smem {
    u32 q[TREE_TC_WORDS];
    u32 k[TREE_TC_WORDS];
    float w[TREE_IDX_MAX_W];
};

struct alignas(16) tree_idx_mx8_smem {
    u8 q[64][128];
    u8 k[4][16][128];
    u32 q_sc[64][4];
    float w[64];
};

static_assert(sizeof(tree_idx_tc_smem) == 33280u, "tree_idx_tc_smem size mismatch");
static_assert(sizeof(tree_idx_mx8_smem) == 17664u, "tree_idx_mx8_smem size mismatch");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
TESSERA_FN u32 tc_pack_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

TESSERA_FN u32 tc_e4m3x2_bf16x2(u16 raw) {
    u32 h = mma::e4m3x2_to_f16x2(raw);
    return tc_pack_bf16x2(mma::f16_to_f32(h & 0xFFFFu), mma::f16_to_f32(h >> 16u));
}

TESSERA_FN u32 tc_col(u32 row, u32 col, bool swiz) {
    return swiz ? (col ^ ((row & 7u) << 2u)) : col;
}

TESSERA_FN void tc_mma_bf16(float d[4], const u32 a[4], const u32 b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

struct tree_idx_tile {
    u32 row, j_begin, j_end, tid, warp, lane, slot, base, max_vis;
    u64 anc_mask, out_row;
    float neg;
};

TESSERA_FN bool tree_idx_init(
    const u32* slots, const u32* tree_meta, void* out_ptr, u32 rows, u32 out_keys,
    u32 live_keys, u32 tile_keys, u32 y_bf16, tree_idx_tile& t) {
    t.row = blockIdx.y;
    t.j_begin = blockIdx.x * tile_keys;
    t.j_end = t.j_begin + tile_keys;
    if (t.j_end > out_keys) t.j_end = out_keys;
    if (t.row >= rows || t.j_begin >= t.j_end) return false;

    t.tid = threadIdx.x;
    t.warp = t.tid >> 5u;
    t.lane = t.tid & 31u;
    t.slot = slots[t.row];
    t.base = 0u;
    t.anc_mask = 0ull;
    tree_meta_load(tree_meta, t.row, t.base, t.anc_mask);

    t.max_vis = t.base + 64u;
    if (t.max_vis < t.base || t.max_vis > live_keys) t.max_vis = live_keys;
    t.out_row = u64(t.row) * u64(out_keys);
    t.neg = tree_neg_inf();

    if (t.j_begin >= t.max_vis) {
        for (u32 j = t.j_begin + t.tid; j < t.j_end; j += TREE_IDX_THREADS) {
            tree_store_f32_or_bf16(out_ptr, t.out_row + u64(j), t.neg, y_bf16);
        }
        return false;
    }
    return true;
}

TESSERA_FN void tree_idx_accum_head(
    float acc[4], const float s0[4], const float s1[4], float w0, float w1) {
    acc[0] += fmaxf(s0[0], 0.f) * w0 + fmaxf(s0[2], 0.f) * w1;
    acc[1] += fmaxf(s0[1], 0.f) * w0 + fmaxf(s0[3], 0.f) * w1;
    acc[2] += fmaxf(s1[0], 0.f) * w0 + fmaxf(s1[2], 0.f) * w1;
    acc[3] += fmaxf(s1[1], 0.f) * w0 + fmaxf(s1[3], 0.f) * w1;
}

TESSERA_FN void tree_idx_store_tile(
    float acc[4], u32 vis_mask, u32 j0, const tree_idx_tile& tile, void* out_ptr, u32 y_bf16) {
#pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4u);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8u);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 16u);
    }
    u32 g = tile.lane >> 2u;
    u32 t = tile.lane & 3u;
    if (g == 0u) {
        u32 ks[4] = {t << 1u, (t << 1u) + 1u, 8u + (t << 1u), 8u + (t << 1u) + 1u};
#pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            u32 j = j0 + ks[i];
            if (j < tile.j_end) {
                float val = ((vis_mask >> ks[i]) & 1u) ? acc[i] : tile.neg;
                tree_store_f32_or_bf16(out_ptr, tile.out_row + u64(j), val, y_bf16);
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
TESSERA_FN float4 tree_mx8_load4(const void* p, u64 off, u32 bf16) {
    if (bf16 == 0u) return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + off);
    uint2 pk = *reinterpret_cast<const uint2*>(static_cast<const u16*>(p) + off);
    return make_float4(
        __uint_as_float(pk.x << 16u), __uint_as_float(pk.x & 0xFFFF0000u),
        __uint_as_float(pk.y << 16u), __uint_as_float(pk.y & 0xFFFF0000u));
}

TESSERA_FN u32 tree_mx8_pack4(float4 v, float inv) {
    return u32(mma::f2_e4m3x2(v.x * inv, v.y * inv)) |
           (u32(mma::f2_e4m3x2(v.z * inv, v.w * inv)) << 16u);
}

TESSERA_FN void tree_mx8_ldm4(u32 d[4], const void* s) {
    u32 a = u32(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

TESSERA_FN void tree_mx8_stage_q(
    tree_idx_mx8_smem& sm, const void* q_ptr, const void* w_ptr, u32 row, u32 heads, u32 tid,
    u32 q_bf16, u32 w_bf16) {
    if (tid < heads) {
        sm.w[tid] = tree_load_f32_or_bf16(w_ptr, u64(row) * u64(heads) + tid, w_bf16);
    }
    u32 lane4 = tid & 3u;
    u64 q_row = u64(row) * u64(heads) * 128ull;
    for (u32 blk = tid >> 2u; blk < (heads << 2u); blk += 32u) {
        u32 head = blk >> 2u;
        u32 seg = blk & 3u;
        u64 off = q_row + u64(head) * 128ull + u64(seg << 5u) + u64(lane4 << 2u);
        float4 lo = tree_mx8_load4(q_ptr, off, q_bf16);
        float4 hi = tree_mx8_load4(q_ptr, off + 16ull, q_bf16);
        float peak = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w)));
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1u, 4));
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2u, 4));
        float inv = 0.0f;
        u32 sc = mma::mx_scale(peak, inv) * 0x01010101u;
        u32 c0 = (seg << 1u) ^ (head & 7u);
        u32 c1 = ((seg << 1u) | 1u) ^ (head & 7u);
        *reinterpret_cast<u32*>(&sm.q[head][(c0 << 4u) + (lane4 << 2u)]) = tree_mx8_pack4(lo, inv);
        *reinterpret_cast<u32*>(&sm.q[head][(c1 << 4u) + (lane4 << 2u)]) = tree_mx8_pack4(hi, inv);
        if (lane4 == 0u) sm.q_sc[head][seg] = sc;
    }
    __syncthreads();
}
#endif

template <u32 KV_FMT>
TESSERA_FN void tree_indexer_body(
    const void* q_ptr, const void* k_ptr, const void* k_host, const void* w_ptr,
    const u32* slots, const u32* tree_meta, void* out_ptr, u32 rows, u32 out_keys,
    u32 live_keys, u32 context, u32 heads, u32 dim, u32 tile_keys, const u32* page_table,
    u32 page_shift, u32 q_bf16, u32 w_bf16, u32 y_bf16) {
    tree_idx_tile t;
    if (!tree_idx_init(slots, tree_meta, out_ptr, rows, out_keys, live_keys, tile_keys, y_bf16, t))
        return;

    __shared__ float s_q[TREE_IDX_MAX_Q];
    __shared__ float s_w[TREE_IDX_MAX_W];

    u64 q_total = u64(heads) * u64(dim);
    if (q_total > u64(TREE_IDX_MAX_Q) || heads > TREE_IDX_MAX_W) return;
    u64 q_row_base = u64(t.row) * q_total;
    u64 w_row_base = u64(t.row) * u64(heads);

    for (u64 idx = u64(t.tid); idx < q_total; idx += u64(TREE_IDX_THREADS)) {
        s_q[idx] = tree_load_f32_or_bf16(q_ptr, q_row_base + idx, q_bf16);
    }
    for (u32 h = t.tid; h < heads; h += TREE_IDX_THREADS) {
        s_w[h] = tree_load_f32_or_bf16(w_ptr, w_row_base + u64(h), w_bf16);
    }
    __syncthreads();

    for (u32 j = t.j_begin + t.warp; j < t.j_end; j += 4u) {
        if (!tree_key_visible(j, 0u, live_keys, t.base, t.anc_mask)) {
            if (t.lane == 0u) tree_store_f32_or_bf16(out_ptr, t.out_row + u64(j), t.neg, y_bf16);
            continue;
        }
        bool is_host = false;
        u64 k_row = tree_kv_row_tier(page_table, t.slot, j, context, page_shift, is_host);
        const void* k_src = tree_tier_ptr(k_ptr, k_host, is_host);
        u64 k_base = k_row * u64(dim);
        float score = 0.0f;
        if (dim <= 128u) {
            float kv[4];
#pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                u32 d = t.lane + i * 32u;
                kv[i] = (d < dim) ? tree_load_kv<KV_FMT>(k_src, k_base + u64(d)) : 0.0f;
            }
            for (u32 h = 0u; h < heads; h++) {
                const float* qh = s_q + u64(h) * u64(dim);
                float dot = 0.0f;
#pragma unroll
                for (u32 i = 0u; i < 4u; i++) {
                    u32 d = t.lane + i * 32u;
                    if (d < dim) dot = fmaf(qh[d], kv[i], dot);
                }
                score = fmaf(fmaxf(tree_warp_sum(dot), 0.0f), s_w[h], score);
            }
        } else {
            for (u32 h = 0u; h < heads; h++) {
                const float* qh = s_q + u64(h) * u64(dim);
                float dot = 0.0f;
                for (u32 d = t.lane; d < dim; d += 32u) {
                    dot = fmaf(qh[d], tree_load_kv<KV_FMT>(k_src, k_base + u64(d)), dot);
                }
                score = fmaf(fmaxf(tree_warp_sum(dot), 0.0f), s_w[h], score);
            }
        }
        if (t.lane == 0u) tree_store_f32_or_bf16(out_ptr, t.out_row + u64(j), score, y_bf16);
    }
}

template <u32 KV_FMT>
TESSERA_FN void tree_indexer_tc_body(
    const void* q_ptr, const void* k_ptr, const void* k_host, const void* w_ptr,
    const u32* slots, const u32* tree_meta, void* out_ptr, u32 rows, u32 out_keys,
    u32 live_keys, u32 context, u32 heads, u32 dim, u32 tile_keys, const u32* page_table,
    u32 page_shift, u32 q_bf16, u32 w_bf16, u32 y_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tree_idx_tile tile;
    if (!tree_idx_init(slots, tree_meta, out_ptr, rows, out_keys, live_keys, tile_keys, y_bf16, tile))
        return;

    __shared__ tree_idx_tc_smem sm;
    bool swiz = (dim & 63u) == 0u;
    u32 stride = swiz ? (dim >> 1u) : ((dim >> 1u) + 2u);
    u32 qw = dim >> 2u;
    if (heads * stride > TREE_TC_WORDS || 64u * stride > TREE_TC_WORDS || heads > TREE_IDX_MAX_W) {
        return;
    }

    u64 q_row_base = u64(tile.row) * u64(heads) * u64(dim);
    u64 w_row_base = u64(tile.row) * u64(heads);
    for (u32 h = tile.tid; h < heads; h += TREE_IDX_THREADS) {
        sm.w[h] = tree_load_f32_or_bf16(w_ptr, w_row_base + u64(h), w_bf16);
    }
    u32 total_q4 = heads * qw;
    for (u32 idx = tile.tid; idx < total_q4; idx += TREE_IDX_THREADS) {
        u32 h = idx / qw;
        u32 q4 = idx % qw;
        u64 off = q_row_base + u64(h) * u64(dim) + (u64(q4) << 2u);
        uint2 pk;
        if (q_bf16 != 0u) {
            pk = *reinterpret_cast<const uint2*>(static_cast<const u16*>(q_ptr) + off);
        } else {
            float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(q_ptr) + off);
            pk = make_uint2(tc_pack_bf16x2(v.x, v.y), tc_pack_bf16x2(v.z, v.w));
        }
        *reinterpret_cast<uint2*>(sm.q + h * stride + tc_col(h, q4 << 1u, swiz)) = pk;
    }
    __syncthreads();

    u32 g = tile.lane >> 2u;
    u32 t = tile.lane & 3u;
    u32 d_steps = dim >> 4u;
    u32* sk = sm.k + tile.warp * 16u * stride;

    for (u32 j0 = tile.j_begin + (tile.warp << 4u); j0 < tile.j_end; j0 += 64u) {
        if (j0 >= tile.max_vis) {
            if (tile.lane < 16u && j0 + tile.lane < tile.j_end) {
                tree_store_f32_or_bf16(out_ptr, tile.out_row + u64(j0 + tile.lane), tile.neg, y_bf16);
            }
            continue;
        }
        u32 vis_mask = 0u;
        for (u32 kr = 0u; kr < 16u; kr++) {
            u32 j = j0 + kr;
            if (j < tile.j_end && tree_key_visible(j, 0u, live_keys, tile.base, tile.anc_mask)) {
                vis_mask |= (1u << kr);
                bool is_host = false;
                u64 k_row = tree_kv_row_tier(page_table, tile.slot, j, context, page_shift, is_host);
                const void* k_src = tree_tier_ptr(k_ptr, k_host, is_host);
                u64 k_base = k_row * u64(dim);
                for (u32 q4 = tile.lane; q4 < qw; q4 += 32u) {
                    u64 off = k_base + (u64(q4) << 2u);
                    uint2 pk;
                    if constexpr (KV_FMT == 0u) {
                        u32 r = *reinterpret_cast<const u32*>(static_cast<const u8*>(k_src) + off);
                        pk = make_uint2(tc_e4m3x2_bf16x2(u16(r)), tc_e4m3x2_bf16x2(u16(r >> 16u)));
                    } else {
                        pk = *reinterpret_cast<const uint2*>(static_cast<const u16*>(k_src) + off);
                    }
                    *reinterpret_cast<uint2*>(sk + kr * stride + tc_col(kr, q4 << 1u, swiz)) = pk;
                }
            } else {
                for (u32 q4 = tile.lane; q4 < qw; q4 += 32u) {
                    *reinterpret_cast<uint2*>(sk + kr * stride + tc_col(kr, q4 << 1u, swiz)) =
                        make_uint2(0u, 0u);
                }
            }
        }
        if (vis_mask == 0u) {
            if (tile.lane < 16u && j0 + tile.lane < tile.j_end) {
                tree_store_f32_or_bf16(out_ptr, tile.out_row + u64(j0 + tile.lane), tile.neg, y_bf16);
            }
            continue;
        }
        __syncwarp();
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (u32 h0 = 0u; h0 < heads; h0 += 16u) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            for (u32 ds = 0u; ds < d_steps; ds++) {
                u32 k0 = ds << 3u;
                u32 c0 = tc_col(g, k0 + t, swiz);
                u32 c1 = tc_col(g, k0 + t + 4u, swiz);
                u32 a[4] = {
                    sm.q[(h0 + g) * stride + c0],
                    sm.q[(h0 + g + 8u) * stride + c0],
                    sm.q[(h0 + g) * stride + c1],
                    sm.q[(h0 + g + 8u) * stride + c1],
                };
                u32 b0[2] = {sk[g * stride + c0], sk[g * stride + c1]};
                u32 b1[2] = {sk[(g + 8u) * stride + c0], sk[(g + 8u) * stride + c1]};
                tc_mma_bf16(s0, a, b0);
                tc_mma_bf16(s1, a, b1);
            }
            tree_idx_accum_head(acc, s0, s1, sm.w[h0 + g], sm.w[h0 + g + 8u]);
        }
        tree_idx_store_tile(acc, vis_mask, j0, tile, out_ptr, y_bf16);
    }
#else
    tree_indexer_body<KV_FMT>(
        q_ptr, k_ptr, k_host, w_ptr, slots, tree_meta, out_ptr, rows, out_keys, live_keys,
        context, heads, dim, tile_keys, page_table, page_shift, q_bf16, w_bf16, y_bf16);
#endif
}

template <u32 KV_FMT>
TESSERA_FN void tree_indexer_mx8_body(
    const void* q_ptr, const void* k_ptr, const void* k_host, const void* w_ptr,
    const u32* slots, const u32* tree_meta, void* out_ptr, u32 rows, u32 out_keys,
    u32 live_keys, u32 context, u32 heads, u32 dim, u32 tile_keys, const u32* page_table,
    u32 page_shift, u32 q_bf16, u32 w_bf16, u32 y_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    tree_idx_tile tile;
    if (!tree_idx_init(
            slots, tree_meta, out_ptr, rows, out_keys, live_keys, tile_keys, y_bf16, tile)) {
        return;
    }
    if (dim != 128u || heads > 64u) return;

    __shared__ tree_idx_mx8_smem sm;
    tree_mx8_stage_q(sm, q_ptr, w_ptr, tile.row, heads, tile.tid, q_bf16, w_bf16);

    u32 g = tile.lane >> 2u;
    u32 q_off = tile.lane & 15u;
    u32 q_ch = tile.lane >> 4u;
    u32 k_row_ld = ((tile.lane >> 4u) << 3u) + (tile.lane & 7u);
    u32 k_ch = (tile.lane >> 3u) & 1u;
    u32 l7 = tile.lane & 7u;

    for (u32 j0 = tile.j_begin + (tile.warp << 4u); j0 < tile.j_end; j0 += 64u) {
        u32 j_self = j0 + tile.lane;
        if (j0 >= tile.max_vis) {
            if (tile.lane < 16u && j_self < tile.j_end) {
                tree_store_f32_or_bf16(out_ptr, tile.out_row + u64(j_self), tile.neg, y_bf16);
            }
            continue;
        }
        bool vis_self = (tile.lane < 16u) && (j_self < tile.j_end) &&
                        tree_key_visible(j_self, 0u, live_keys, tile.base, tile.anc_mask);
        u32 vis_mask = __ballot_sync(0xFFFFFFFFu, vis_self) & 0xFFFFu;
        if (vis_mask == 0u) {
            if (tile.lane < 16u && j_self < tile.j_end) {
                tree_store_f32_or_bf16(out_ptr, tile.out_row + u64(j_self), tile.neg, y_bf16);
            }
            continue;
        }
        u64 row_addr = 0ull;
        if (vis_self) {
            bool is_host = false;
            u64 k_row = tree_kv_row_tier(page_table, tile.slot, j_self, context, page_shift, is_host);
            row_addr =
                reinterpret_cast<u64>(tree_tier_ptr(k_ptr, k_host, is_host)) + k_row * 128ull;
        }
#pragma unroll
        for (u32 it = 0u; it < 4u; it++) {
            u32 idx = tile.lane + (it << 5u);
            u32 kr = idx >> 3u;
            u32 ch = idx & 7u;
            u64 addr = __shfl_sync(0xFFFFFFFFu, row_addr, kr);
            uint4 pk = (addr != 0ull)
                           ? *reinterpret_cast<const uint4*>(addr + u64(ch) * 16ull)
                           : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.k[tile.warp][kr][(ch ^ (kr & 7u)) << 4u]) = pk;
        }
        __syncwarp();
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (u32 h0 = 0u; h0 < heads; h0 += 16u) {
            float s0[4] = {0.f, 0.f, 0.f, 0.f};
            float s1[4] = {0.f, 0.f, 0.f, 0.f};
            u32 qr = h0 + q_off;
            u32 qr7 = qr & 7u;
#pragma unroll
            for (u32 ds = 0u; ds < 4u; ds++) {
                u32 qa[4], kb[4];
                u32 q_sw = (((ds << 1u) | q_ch) ^ qr7) << 4u;
                u32 k_sw = (((ds << 1u) | k_ch) ^ l7) << 4u;
                tree_mx8_ldm4(qa, &sm.q[qr][q_sw]);
                tree_mx8_ldm4(kb, &sm.k[tile.warp][k_row_ld][k_sw]);
                u32 b0[2] = {kb[0], kb[1]};
                u32 b1[2] = {kb[2], kb[3]};
                u32 sa = sm.q_sc[h0 + g + ((tile.lane & 1u) << 3u)][ds];
                mma::mma_mx8(s0, qa, b0, sa, 0x7F7F7F7Fu);
                mma::mma_mx8(s1, qa, b1, sa, 0x7F7F7F7Fu);
            }
            tree_idx_accum_head(acc, s0, s1, sm.w[h0 + g], sm.w[h0 + g + 8u]);
        }
        tree_idx_store_tile(acc, vis_mask, j0, tile, out_ptr, y_bf16);
    }
#else
    tree_indexer_tc_body<KV_FMT>(
        q_ptr, k_ptr, k_host, w_ptr, slots, tree_meta, out_ptr, rows, out_keys, live_keys,
        context, heads, dim, tile_keys, page_table, page_shift, q_bf16, w_bf16, y_bf16);
#endif
}

}  // namespace

#define DEFINE_TREE_IDX(NAME, BODY, FMT)                                                  \
    extern "C" __global__ __launch_bounds__(TREE_IDX_THREADS, TREE_IDX_MIN_BLOCKS) void   \
    NAME(const void* q, const void* k, const void* k_host, const void* w,                 \
         const u32* slots, const u32* tree_meta, void* out, u32 rows, u32 out_keys,       \
         u32 live_keys, u32 context, u32 heads, u32 dim, u32 tile_keys,                   \
         const u32* page_table, u32 page_shift, u32 q_bf16, u32 w_bf16, u32 y_bf16) {     \
        BODY<FMT>(                                                                        \
            q, k, k_host, w, slots, tree_meta, out, rows, out_keys, live_keys, context,   \
            heads, dim, tile_keys, page_table, page_shift, q_bf16, w_bf16, y_bf16);       \
    }

DEFINE_TREE_IDX(tree_indexer_fp8, tree_indexer_body, 0u)
DEFINE_TREE_IDX(tree_indexer_bf16, tree_indexer_body, 1u)
DEFINE_TREE_IDX(tree_indexer_f32, tree_indexer_body, 2u)
DEFINE_TREE_IDX(tree_indexer_tc_fp8, tree_indexer_tc_body, 0u)
DEFINE_TREE_IDX(tree_indexer_tc_bf16, tree_indexer_tc_body, 1u)
DEFINE_TREE_IDX(tree_indexer_mx8_fp8, tree_indexer_mx8_body, 0u)

extern "C" __global__ __launch_bounds__(TREE_CAUSAL_THREADS, TREE_CAUSAL_MIN_BLOCKS) void
tree_causal_mask(const void* x_ptr, const u32* tree_meta, void* out_ptr, u64 len,
                 u32 width, u32 x_bf16, u32 y_bf16) {
    u64 idx = u64(blockIdx.x) * u64(blockDim.x) + u64(threadIdx.x);
    u64 step = u64(gridDim.x) * u64(blockDim.x);
    float neg = tree_neg_inf();
    for (u64 i = idx; i < len; i += step) {
        u32 row = u32(i / u64(width));
        u32 col = u32(i - u64(row) * u64(width));
        u32 base = 0u;
        u64 anc_mask = 0ull;
        tree_meta_load(tree_meta, row, base, anc_mask);
        float v = tree_key_visible(col, 0u, width, base, anc_mask)
                      ? tree_load_f32_or_bf16(x_ptr, i, x_bf16)
                      : neg;
        tree_store_f32_or_bf16(out_ptr, i, v, y_bf16);
    }
}

#endif
