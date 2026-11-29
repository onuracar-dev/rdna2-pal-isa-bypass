
.text
.globl _amdgpu_cs_main
.p2align 8
.type _amdgpu_cs_main,@function
_amdgpu_cs_main:
    // ---- 1. Capture PAL ABI inputs BEFORE clobbering any SGPRs ----
    s_mov_b32 s30, s2          // Set 0 low 32-bit VA
    s_mov_b32 s32, s3             // wg_x (N tile index)
    s_mov_b32 s33, s4             // wg_y (M tile index)
    s_getpc_b64 s[34:35]                 // s35 = high 32-bit GPU VA
    s_mov_b32 s31, s35                   // s[30:31] = 64-bit Set 0 SRD table pointer!

    // Load 4 SSBO descriptors (each 16 B) from Set 0:
    //   s[8:11]  = A (binding 0, +0x00)
    //   s[12:15] = B (binding 1, +0x10)
    //   s[16:19] = C (binding 2, +0x20)
    //   s[20:23] = Params (binding 3, +0x30)
    s_load_dwordx4 s[8:11],  s[30:31], 0x00
    s_load_dwordx4 s[12:15], s[30:31], 0x10
    s_load_dwordx4 s[16:19], s[30:31], 0x20
    s_load_dwordx4 s[20:23], s[30:31], 0x30
    s_waitcnt lgkmcnt(0)

    // Load Params {M, N, K4, pad} from binding 3 into s[24:27]
    s_buffer_load_dwordx4 s[24:27], s[20:23], 0x0
    s_waitcnt lgkmcnt(0)
    // s24 = M, s25 = N, s26 = K4 (int32s per row = K/4)

    // ---- 2. Compute thread coordinates & addresses (v0 = tid 0..127) ----
    v_and_b32 v58, 15, v0                // tx = tid & 15 (0..15)
    v_lshrrev_b32 v59, 4, v0             // ty = tid >> 4 (0..7)
    v_lshrrev_b32 v60, 2, v0             // lrow = tid >> 2 (0..31)
    v_and_b32 v61, 3, v0                 // lk16 = tid & 3 (0..3 -> byte off 0,16,32,48)

    // Global byte stride per row of A/B: s28 = K4 * 4 (bytes per row)
    s_lshl_b32 s28, s26, 2
    // mg0 = wg_y * 32, ng0 = wg_x * 64
    s_lshl_b32 s36, s33, 5               // mg0
    s_lshl_b32 s37, s32, 6               // ng0

    // a_byte_off (v44) = (mg0 + lrow) * (K4*4) + lk16 * 16
    v_add_nc_u32 v62, s36, v60
    v_lshlrev_b32 v63, 4, v61
    v_mul_lo_u32 v44, v62, s28
    v_add_nc_u32 v44, v44, v63

    // b0_byte_off (v45) = (ng0 + lrow) * (K4*4) + lk16 * 16
    v_add_nc_u32 v62, s37, v60
    v_mul_lo_u32 v45, v62, s28
    v_add_nc_u32 v45, v45, v63

    // b1_byte_off (v46) = b0_byte_off + 32 * (K4*4)
    s_lshl_b32 s29, s28, 5               // 32 * K_bytes
    v_add_nc_u32 v46, v45, s29

    // LDS write bases (within 6144 B buffer):
    //   shA_w (v47)  = lk16 * 512 + lrow * 4          (offset +0, +128, +256, +384)
    //   shB0_w (v48) = 2048 + lk16 * 1024 + lrow * 4  (offset +0, +256, +512, +768)
    //   shB1_w (v49) = shB0_w + 128                   (lrow + 32 -> +128 B)
    v_lshlrev_b32 v47, 9, v61
    v_lshl_add_u32 v47, v60, 2, v47
    v_lshlrev_b32 v48, 10, v61
    v_lshl_add_u32 v48, v60, 2, v48
    v_add_nc_u32 v48, 2048, v48
    v_add_nc_u32 v49, 128, v48

    // LDS read bases (within 6144 B buffer):
    //   shA_r (v50) = ty * 16
    //   shB_r (v51) = 2048 + tx * 16
    v_lshlrev_b32 v50, 4, v59
    v_lshlrev_b32 v51, 4, v58
    v_add_nc_u32 v51, 2048, v51

    // Output C byte offset (v52) = ((mg0 + ty*4) * N + (ng0 + tx*4)) * 4; row stride v53 = N * 4
    s_lshl_b32 s38, s25, 2               // N * 4 bytes
    v_mov_b32 v53, s38
    v_lshl_add_u32 v62, v59, 2, s36      // mg0 + ty*4
    v_mul_lo_u32 v52, v62, s38           // row * N * 4
    v_lshl_add_u32 v62, v58, 2, s37      // ng0 + tx*4
    v_lshl_add_u32 v52, v62, 2, v52      // + col * 4

    // Zero all 16 INT32 accumulators v[0:15]!
    v_mov_b32 v0,  0
    v_mov_b32 v1,  0
    v_mov_b32 v2,  0
    v_mov_b32 v3,  0
    v_mov_b32 v4,  0
    v_mov_b32 v5,  0
    v_mov_b32 v6,  0
    v_mov_b32 v7,  0
    v_mov_b32 v8,  0
    v_mov_b32 v9,  0
    v_mov_b32 v10, 0
    v_mov_b32 v11, 0
    v_mov_b32 v12, 0
    v_mov_b32 v13, 0
    v_mov_b32 v14, 0
    v_mov_b32 v15, 0

    // k4_steps = K4 >> 4 (64 INT8 elements per loop iteration)
    s_lshr_b32 s39, s26, 4
    s_cmp_eq_u32 s39, 0
    s_cbranch_scc1 .L_store

    // ---- 3. Prologue: Global load kt = 0 -> LDS buf 0 (offset 0) ----
    buffer_load_dwordx4 v[32:35], v44, s[8:11],  0 offen
    buffer_load_dwordx4 v[36:39], v45, s[12:15], 0 offen
    buffer_load_dwordx4 v[40:43], v46, s[12:15], 0 offen
    v_mov_b32 v54, 0                     // buf_off = 0
    v_mov_b32 v55, 6144                  // nbuf_off = 6144
    s_mov_b32 s40, 0                     // kt = 0
    s_waitcnt vmcnt(0)

    ds_write_b32 v47, v32 offset:0
    ds_write_b32 v47, v33 offset:128
    ds_write_b32 v47, v34 offset:256
    ds_write_b32 v47, v35 offset:384
    ds_write_b32 v48, v36 offset:0
    ds_write_b32 v48, v37 offset:256
    ds_write_b32 v48, v38 offset:512
    ds_write_b32 v48, v39 offset:768
    ds_write_b32 v49, v40 offset:0
    ds_write_b32 v49, v41 offset:256
    ds_write_b32 v49, v42 offset:512
    ds_write_b32 v49, v43 offset:768
    s_waitcnt lgkmcnt(0)
    s_barrier

    // ---- 4. Main Software-Pipelined DP4A Loop ----
.L_kloop:
    s_add_u32 s40, s40, 1                // kt + 1
    s_cmp_lt_u32 s40, s39                // has_next?
    s_cbranch_scc0 .L_no_prefetch

    // Advance global byte offsets by 64 bytes (16 int32s) & issue async 128-bit prefetches!
    v_add_nc_u32 v44, 64, v44
    v_add_nc_u32 v45, 64, v45
    v_add_nc_u32 v46, 64, v46
    buffer_load_dwordx4 v[32:35], v44, s[8:11],  0 offen
    buffer_load_dwordx4 v[36:39], v45, s[12:15], 0 offen
    buffer_load_dwordx4 v[40:43], v46, s[12:15], 0 offen

.L_no_prefetch:
    // Execute 256 hand-scheduled v_dot4_i32_i8 overlapped with async global prefetch + ds_read_b128!
    v_add_nc_u32 v56, v50, v54
    v_add_nc_u32 v57, v51, v54
    ds_read_b128 v[16:19], v56 offset:0
    ds_read_b128 v[20:23], v57 offset:0
    ds_read_b128 v[24:27], v56 offset:128
    ds_read_b128 v[28:31], v57 offset:256
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    ds_read_b128 v[16:19], v56 offset:256
    ds_read_b128 v[20:23], v57 offset:512
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31
    ds_read_b128 v[24:27], v56 offset:384
    ds_read_b128 v[28:31], v57 offset:768
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    ds_read_b128 v[16:19], v56 offset:512
    ds_read_b128 v[20:23], v57 offset:1024
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31
    ds_read_b128 v[24:27], v56 offset:640
    ds_read_b128 v[28:31], v57 offset:1280
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    ds_read_b128 v[16:19], v56 offset:768
    ds_read_b128 v[20:23], v57 offset:1536
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31
    ds_read_b128 v[24:27], v56 offset:896
    ds_read_b128 v[28:31], v57 offset:1792
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    ds_read_b128 v[16:19], v56 offset:1024
    ds_read_b128 v[20:23], v57 offset:2048
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31
    ds_read_b128 v[24:27], v56 offset:1152
    ds_read_b128 v[28:31], v57 offset:2304
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    ds_read_b128 v[16:19], v56 offset:1280
    ds_read_b128 v[20:23], v57 offset:2560
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31
    ds_read_b128 v[24:27], v56 offset:1408
    ds_read_b128 v[28:31], v57 offset:2816
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    ds_read_b128 v[16:19], v56 offset:1536
    ds_read_b128 v[20:23], v57 offset:3072
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31
    ds_read_b128 v[24:27], v56 offset:1664
    ds_read_b128 v[28:31], v57 offset:3328
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    ds_read_b128 v[16:19], v56 offset:1792
    ds_read_b128 v[20:23], v57 offset:3584
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31
    ds_read_b128 v[24:27], v56 offset:1920
    ds_read_b128 v[28:31], v57 offset:3840
    s_waitcnt lgkmcnt(2)
    v_dot4c_i32_i8 v0, v16, v20
    v_dot4c_i32_i8 v1, v16, v21
    v_dot4c_i32_i8 v2, v16, v22
    v_dot4c_i32_i8 v3, v16, v23
    v_dot4c_i32_i8 v4, v17, v20
    v_dot4c_i32_i8 v5, v17, v21
    v_dot4c_i32_i8 v6, v17, v22
    v_dot4c_i32_i8 v7, v17, v23
    v_dot4c_i32_i8 v8, v18, v20
    v_dot4c_i32_i8 v9, v18, v21
    v_dot4c_i32_i8 v10, v18, v22
    v_dot4c_i32_i8 v11, v18, v23
    v_dot4c_i32_i8 v12, v19, v20
    v_dot4c_i32_i8 v13, v19, v21
    v_dot4c_i32_i8 v14, v19, v22
    v_dot4c_i32_i8 v15, v19, v23
    s_waitcnt lgkmcnt(0)
    v_dot4c_i32_i8 v0, v24, v28
    v_dot4c_i32_i8 v1, v24, v29
    v_dot4c_i32_i8 v2, v24, v30
    v_dot4c_i32_i8 v3, v24, v31
    v_dot4c_i32_i8 v4, v25, v28
    v_dot4c_i32_i8 v5, v25, v29
    v_dot4c_i32_i8 v6, v25, v30
    v_dot4c_i32_i8 v7, v25, v31
    v_dot4c_i32_i8 v8, v26, v28
    v_dot4c_i32_i8 v9, v26, v29
    v_dot4c_i32_i8 v10, v26, v30
    v_dot4c_i32_i8 v11, v26, v31
    v_dot4c_i32_i8 v12, v27, v28
    v_dot4c_i32_i8 v13, v27, v29
    v_dot4c_i32_i8 v14, v27, v30
    v_dot4c_i32_i8 v15, v27, v31

    // Commit prefetched kt+1 into nbuf if has_next
    s_cmp_lt_u32 s40, s39
    s_cbranch_scc0 .L_store

    v_add_nc_u32 v56, v47, v55
    v_add_nc_u32 v57, v48, v55
    v_add_nc_u32 v58, v49, v55
    s_waitcnt vmcnt(0)
    ds_write_b32 v56, v32 offset:0
    ds_write_b32 v56, v33 offset:128
    ds_write_b32 v56, v34 offset:256
    ds_write_b32 v56, v35 offset:384
    ds_write_b32 v57, v36 offset:0
    ds_write_b32 v57, v37 offset:256
    ds_write_b32 v57, v38 offset:512
    ds_write_b32 v57, v39 offset:768
    ds_write_b32 v58, v40 offset:0
    ds_write_b32 v58, v41 offset:256
    ds_write_b32 v58, v42 offset:512
    ds_write_b32 v58, v43 offset:768
    // Swap buf_off <-> nbuf_off
    v_xor_b32 v54, 6144, v54
    v_xor_b32 v55, 6144, v55
    s_waitcnt lgkmcnt(0)
    s_barrier
    s_branch .L_kloop

    // ---- 5. Store 4x4 INT32 output tile via 4 coalesced 128-bit buffer_store_dwordx4! ----
.L_store:
    buffer_store_dwordx4 v[0:3],   v52, s[16:19], 0 offen
    v_add_nc_u32 v52, v52, v53
    buffer_store_dwordx4 v[4:7],   v52, s[16:19], 0 offen
    v_add_nc_u32 v52, v52, v53
    buffer_store_dwordx4 v[8:11],  v52, s[16:19], 0 offen
    v_add_nc_u32 v52, v52, v53
    buffer_store_dwordx4 v[12:15], v52, s[16:19], 0 offen
    s_endpgm
.L_end:
.size _amdgpu_cs_main, .L_end - _amdgpu_cs_main
