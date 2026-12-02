// REFERENCE FIX — written by the assistant, not by WarpTrace.
//
// The live WarpTrace run (MSDEFORM-LIVE-001) produced a qualified diagnosis but
// deliberately did NOT emit a patch: the consensus gate requires at least one
// weight-3 measurement and this host cannot measure a CUDA kernel. This file is
// a human-authored reference, included so the diagnosed defects have a concrete
// corrected form. It has not been compiled or verified; see README.md.
//
// Fixes relative to csrc/ms_deform_attn.cu:
//   1. value is addressed as [S][num_heads][head_dim], not d-major/transposed.
//   2. output is addressed as [num_queries][num_heads][head_dim].
//   3. spatial_shapes pairs are (H, W) and are used as such.
//   4. sampling uses align_corners=False (x = loc * W - 0.5) with floorf, not a
//      cast toward zero, and contributes zero outside the level.
//   5. attention weight is applied once, not squared.
//   6. level offsets accumulate in a register instead of being recomputed.
//   7. one block per query, coalesced over head_dim; no __powf, no device sync.
#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ float load_value(
    const float* __restrict__ value,
    int level_offset,
    int h,
    int d,
    int ix,
    int iy,
    int width,
    int height,
    int num_heads,
    int head_dim) {
    if (ix < 0 || ix >= width || iy < 0 || iy >= height) {
        return 0.0f;
    }
    const int spatial = level_offset + iy * width + ix;
    return value[(static_cast<size_t>(spatial) * num_heads + h) * head_dim + d];
}

}  // namespace

__global__ void ms_deform_attn_forward_kernel(
    const float* __restrict__ value,
    const int* __restrict__ spatial_shapes,
    const float* __restrict__ sampling_loc,
    const float* __restrict__ attn_weight,
    float* __restrict__ output,
    int num_queries,
    int num_heads,
    int head_dim,
    int num_levels,
    int num_points) {
    extern __shared__ int s_shapes[];  // 2 * num_levels: H_0, W_0, H_1, W_1, ...
    for (int i = threadIdx.x; i < 2 * num_levels; i += blockDim.x) {
        s_shapes[i] = spatial_shapes[i];
    }
    __syncthreads();

    const int q = blockIdx.x;
    const int per_query = num_heads * head_dim;

    // Threads cover one query's (head, dim) plane; adjacent threads read adjacent
    // value elements and write adjacent output elements.
    for (int hd = threadIdx.x; hd < per_query; hd += blockDim.x) {
        const int h = hd / head_dim;
        const int d = hd % head_dim;
        float acc = 0.0f;
        int level_offset = 0;

        for (int l = 0; l < num_levels; ++l) {
            const int height = s_shapes[2 * l];
            const int width = s_shapes[2 * l + 1];

            for (int p = 0; p < num_points; ++p) {
                const int base = ((q * num_heads + h) * num_levels + l) * num_points + p;
                const float loc_x = sampling_loc[2 * base];
                const float loc_y = sampling_loc[2 * base + 1];
                const float weight = attn_weight[base];

                // align_corners=False for a normalised coordinate in [0, 1].
                const float x = loc_x * width - 0.5f;
                const float y = loc_y * height - 0.5f;
                const int x0 = static_cast<int>(floorf(x));
                const int y0 = static_cast<int>(floorf(y));
                const float dx = x - static_cast<float>(x0);
                const float dy = y - static_cast<float>(y0);

                const float v00 = load_value(value, level_offset, h, d, x0, y0, width, height, num_heads, head_dim);
                const float v01 = load_value(value, level_offset, h, d, x0 + 1, y0, width, height, num_heads, head_dim);
                const float v10 = load_value(value, level_offset, h, d, x0, y0 + 1, width, height, num_heads, head_dim);
                const float v11 = load_value(value, level_offset, h, d, x0 + 1, y0 + 1, width, height, num_heads, head_dim);

                const float interpolated =
                    (1.0f - dx) * (1.0f - dy) * v00 +
                    dx * (1.0f - dy) * v01 +
                    (1.0f - dx) * dy * v10 +
                    dx * dy * v11;

                // Weight applied exactly once, after interpolation.
                acc += weight * interpolated;
            }

            level_offset += height * width;
        }

        output[(static_cast<size_t>(q) * num_heads + h) * head_dim + d] = acc;
    }
}

extern "C" void solve(const float* value, const int* spatial_shapes, const float* sampling_loc,
                      const float* attn_weight, float* output, int num_queries, int num_heads,
                      int head_dim, int num_levels, int num_points) {
    if (num_queries <= 0 || num_heads <= 0 || head_dim <= 0 ||
        num_levels <= 0 || num_points <= 0) {
        return;
    }

    const int per_query = num_heads * head_dim;
    const int threads = per_query < 1024 ? per_query : 1024;
    const size_t shared_bytes = static_cast<size_t>(2 * num_levels) * sizeof(int);

    ms_deform_attn_forward_kernel<<<num_queries, threads, shared_bytes>>>(
        value, spatial_shapes, sampling_loc, attn_weight, output,
        num_queries, num_heads, head_dim, num_levels, num_points);
}
