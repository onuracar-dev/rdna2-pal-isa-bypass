// Native RDNA 2 (gfx1031) HIP INT8 DP4A GEMM kernel (MT=32, NT=64, KT=64, 128 threads, 4x4 reg tile)
// Uses __builtin_amdgcn_sdot4 -> native hardware v_dot4c_i32_i8!
// Double-buffered LDS (12 KB -> 5 WGs/CU) + software-pipelined int4 (128-bit) global prefetch.
extern "C" __global__ __launch_bounds__(128, 4)
void gemm_i8_i32_dp4a_gfx1031(
    const int* __restrict__ A,   // [M, K4] int8x4
    const int* __restrict__ B,   // [N, K4] int8x4
    int* __restrict__ C,         // [M, N]  int32
    unsigned int M,
    unsigned int N,
    unsigned int K4)
{
    __shared__ int shA[2][16][32];  // 4 KB (0 bank conflicts for 4-wide read)
    __shared__ int shB[2][16][64];  // 8 KB (0 bank conflicts for 4-wide read)

    const unsigned int tid = threadIdx.x;   // 0..127
    const unsigned int tx  = tid & 15u;     // 0..15 -> n = tx*4 + 0..3 (64 cols)
    const unsigned int ty  = tid >> 4u;     // 0..7  -> m = ty*4 + 0..3 (32 rows)

    const unsigned int mg0 = blockIdx.y * 32u;
    const unsigned int ng0 = blockIdx.x * 64u;

    const unsigned int lrow = tid >> 2u;         // 0..31
    const unsigned int lk4  = (tid & 3u) * 4u;   // 0, 4, 8, 12
    const unsigned int k4_steps = K4 >> 4u;      // KT4 = 16 (64 INT8s per step)

    int acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0;

    typedef int int4_t __attribute__((ext_vector_type(4)));
    const int4_t* A4 = reinterpret_cast<const int4_t*>(A);
    const int4_t* B4 = reinterpret_cast<const int4_t*>(B);
    const unsigned int K16 = K4 >> 2u;

    const unsigned int a_row_off  = (mg0 + lrow) * K16 + (tid & 3u);
    const unsigned int b0_row_off = (ng0 + lrow) * K16 + (tid & 3u);
    const unsigned int b1_row_off = (ng0 + lrow + 32u) * K16 + (tid & 3u);

    if (k4_steps > 0u) {
        int4_t va  = A4[a_row_off];
        int4_t vb0 = B4[b0_row_off];
        int4_t vb1 = B4[b1_row_off];
        shA[0][lk4 + 0u][lrow] = va.x;  shA[0][lk4 + 1u][lrow] = va.y;
        shA[0][lk4 + 2u][lrow] = va.z;  shA[0][lk4 + 3u][lrow] = va.w;
        shB[0][lk4 + 0u][lrow]       = vb0.x; shB[0][lk4 + 1u][lrow]       = vb0.y;
        shB[0][lk4 + 2u][lrow]       = vb0.z; shB[0][lk4 + 3u][lrow]       = vb0.w;
        shB[0][lk4 + 0u][lrow + 32u] = vb1.x; shB[0][lk4 + 1u][lrow + 32u] = vb1.y;
        shB[0][lk4 + 2u][lrow + 32u] = vb1.z; shB[0][lk4 + 3u][lrow + 32u] = vb1.w;
        __syncthreads();
    }

    for (unsigned int kt = 0u; kt < k4_steps; ++kt) {
        const unsigned int buf  = kt & 1u;
        const unsigned int nbuf = buf ^ 1u;
        const bool has_next = (kt + 1u) < k4_steps;

        int4_t na = {0, 0, 0, 0}, nb0 = {0, 0, 0, 0}, nb1 = {0, 0, 0, 0};
        if (has_next) {
            const unsigned int nk = (kt + 1u) * 4u;
            na  = A4[a_row_off  + nk];
            nb0 = B4[b0_row_off + nk];
            nb1 = B4[b1_row_off + nk];
        }

        #pragma unroll
        for (unsigned int kk = 0u; kk < 16u; ++kk) {
            int4_t ra = *reinterpret_cast<const int4_t*>(&shA[buf][kk][ty * 4u]);
            int4_t rb = *reinterpret_cast<const int4_t*>(&shB[buf][kk][tx * 4u]);
            acc[0][0] = __builtin_amdgcn_sdot4(ra.x, rb.x, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_sdot4(ra.x, rb.y, acc[0][1], false);
            acc[0][2] = __builtin_amdgcn_sdot4(ra.x, rb.z, acc[0][2], false);
            acc[0][3] = __builtin_amdgcn_sdot4(ra.x, rb.w, acc[0][3], false);
            acc[1][0] = __builtin_amdgcn_sdot4(ra.y, rb.x, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_sdot4(ra.y, rb.y, acc[1][1], false);
            acc[1][2] = __builtin_amdgcn_sdot4(ra.y, rb.z, acc[1][2], false);
            acc[1][3] = __builtin_amdgcn_sdot4(ra.y, rb.w, acc[1][3], false);
            acc[2][0] = __builtin_amdgcn_sdot4(ra.z, rb.x, acc[2][0], false);
            acc[2][1] = __builtin_amdgcn_sdot4(ra.z, rb.y, acc[2][1], false);
            acc[2][2] = __builtin_amdgcn_sdot4(ra.z, rb.z, acc[2][2], false);
            acc[2][3] = __builtin_amdgcn_sdot4(ra.z, rb.w, acc[2][3], false);
            acc[3][0] = __builtin_amdgcn_sdot4(ra.w, rb.x, acc[3][0], false);
            acc[3][1] = __builtin_amdgcn_sdot4(ra.w, rb.y, acc[3][1], false);
            acc[3][2] = __builtin_amdgcn_sdot4(ra.w, rb.z, acc[3][2], false);
            acc[3][3] = __builtin_amdgcn_sdot4(ra.w, rb.w, acc[3][3], false);
        }

        if (has_next) {
            shA[nbuf][lk4 + 0u][lrow] = na.x;  shA[nbuf][lk4 + 1u][lrow] = na.y;
            shA[nbuf][lk4 + 2u][lrow] = na.z;  shA[nbuf][lk4 + 3u][lrow] = na.w;
            shB[nbuf][lk4 + 0u][lrow]       = nb0.x; shB[nbuf][lk4 + 1u][lrow]       = nb0.y;
            shB[nbuf][lk4 + 2u][lrow]       = nb0.z; shB[nbuf][lk4 + 3u][lrow]       = nb0.w;
            shB[nbuf][lk4 + 0u][lrow + 32u] = nb1.x; shB[nbuf][lk4 + 1u][lrow + 32u] = nb1.y;
            shB[nbuf][lk4 + 2u][lrow + 32u] = nb1.z; shB[nbuf][lk4 + 3u][lrow + 32u] = nb1.w;
            __syncthreads();
        }
    }

    int4_t* C4 = reinterpret_cast<int4_t*>(C);
    const unsigned int N4 = N >> 2u;
    #pragma unroll
    for (unsigned int i = 0u; i < 4u; ++i) {
        const unsigned int row = mg0 + ty * 4u + i;
        int4_t out4 = { acc[i][0], acc[i][1], acc[i][2], acc[i][3] };
        C4[row * N4 + (ng0 >> 2u) + tx] = out4;
    }
}
