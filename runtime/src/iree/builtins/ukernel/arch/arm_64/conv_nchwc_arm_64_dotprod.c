// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/builtins/ukernel/arch/arm_64/common_arm_64.h"
#include "iree/builtins/ukernel/arch/arm_64/conv_nchwc_arm_64_internal.h"

// NEON+DotProd tile kernel for data-tiled NCHWc convolution (s8 x s8 -> s32).
//
// Operand layouts:
//   input  [N, IC/c0, H, W, c0]
//   filter [OC/k0, IC/c0, FH, FW, k0, c0]
//   output [N, OC/k0, OH, OW, k0]
//
// Computes an output tile of [OW_TILE=6, k0=16] in 24 accumulators.
//
// The filter inner block is [k0, c0] (see conv_nchwc_internal.h) and c0 = 4
// is the SDOT reduction width, so every 16 bytes of it hold 4 output channels
// x 4 input channels: one SDOT operand, loaded with a plain vector load.
//
// Each output column reads one 4-byte input quad per (ic_outer, fh, fw) step.
// Full tiles with stride_w == 1 load the 6 contiguous quads with one 16-byte
// and one 8-byte load, and pick each column's quad with SDOT by element. The
// right-edge tail and stride_w != 1 broadcast each column's quad instead,
// which is much cheaper than assembling partial vectors lane by lane.
//
// Tile sizes: OW_TILE=6, k0=16, c0=4.
#define OW_TILE 6
#define K0 16
#define C0 4
// Output channels per accumulator and per SDOT filter operand.
#define OC_GROUP 4
#define NUM_OC_GROUPS (K0 / OC_GROUP)

IREE_UK_ATTRIBUTE_ALWAYS_INLINE static inline void
iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(
    iree_uk_int32_t* IREE_UK_RESTRICT out_ptr,
    const iree_uk_int8_t* IREE_UK_RESTRICT in_ptr,
    const iree_uk_int8_t* IREE_UK_RESTRICT f_ptr,
    const iree_uk_conv_nchwc_params_t* params, iree_uk_index_t ow_count,
    bool contiguous_full_tile) {
  const iree_uk_index_t IC_outer = params->IC_outer;
  const iree_uk_index_t FH = params->FH;
  const iree_uk_index_t FW = params->FW;
  const iree_uk_index_t in_col_stride = (iree_uk_index_t)params->stride_w * C0;

  const iree_uk_index_t in_stride_h = params->input_stride_h;
  const iree_uk_index_t in_stride_ic_outer = params->input_stride_ic_outer;
  const iree_uk_index_t f_stride_fw = (iree_uk_index_t)K0 * C0;
  const iree_uk_index_t f_stride_fh = params->filter_stride_fh;
  const iree_uk_index_t f_stride_ic_outer = params->filter_stride_ic_outer;

  // acc[i][g] lane j holds output[ow + i, OC_GROUP * g + j].
  int32x4_t acc[OW_TILE][NUM_OC_GROUPS];
  IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
    IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
      if ((params->flags & IREE_UK_FLAG_CONV_NCHWC_ACCUMULATE) &&
          i < ow_count) {
        acc[i][g] = vld1q_s32(out_ptr + i * K0 + g * OC_GROUP);
      } else {
        acc[i][g] = vdupq_n_s32(0);
      }
    }
  }

  for (iree_uk_index_t ic_o = 0; ic_o < IC_outer; ++ic_o) {
    const iree_uk_int8_t* in_ic = in_ptr + ic_o * in_stride_ic_outer;
    const iree_uk_int8_t* f_ic = f_ptr + ic_o * f_stride_ic_outer;

    for (iree_uk_index_t fh = 0; fh < FH; ++fh) {
      const iree_uk_int8_t* in_h = in_ic + fh * in_stride_h;
      const iree_uk_int8_t* f_h = f_ic + fh * f_stride_fh;

      for (iree_uk_index_t fw = 0; fw < FW; ++fw) {
        const iree_uk_int8_t* in_fw = in_h + fw * C0;
        const iree_uk_int8_t* f_fw = f_h + fw * f_stride_fw;

        int8x16_t filter[NUM_OC_GROUPS];
        IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
          filter[g] = vld1q_s8(f_fw + g * OC_GROUP * C0);
        }

        if (contiguous_full_tile) {
          // Input quads of columns 0-3 and 4-5.
          int8x16_t in_0123 = vld1q_s8(in_fw);
          int8x8_t in_45 = vld1_s8(in_fw + 4 * C0);
          IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
            acc[0][g] = vdotq_laneq_s32(acc[0][g], filter[g], in_0123, 0);
            acc[1][g] = vdotq_laneq_s32(acc[1][g], filter[g], in_0123, 1);
            acc[2][g] = vdotq_laneq_s32(acc[2][g], filter[g], in_0123, 2);
            acc[3][g] = vdotq_laneq_s32(acc[3][g], filter[g], in_0123, 3);
            acc[4][g] = vdotq_lane_s32(acc[4][g], filter[g], in_45, 0);
            acc[5][g] = vdotq_lane_s32(acc[5][g], filter[g], in_45, 1);
          }
        } else {
          IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
            if (i < ow_count) {
              int8x16_t in_quad = vreinterpretq_s8_s32(vld1q_dup_s32(
                  (const iree_uk_int32_t*)(in_fw + i * in_col_stride)));
              IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
                acc[i][g] = vdotq_s32(acc[i][g], filter[g], in_quad);
              }
            }
          }
        }
      }
    }
  }

  IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
    if (i < ow_count) {
      IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
        vst1q_s32(out_ptr + i * K0 + g * OC_GROUP, acc[i][g]);
      }
    }
  }
}

// Hand-scheduled path of the tile for FW == 3 and stride_w == 1, generated by
// expts/a55-int8-fast/gen_i8v2.py as one inline-asm body per output width.
//
// The C tile above leaves the schedule to the compiler, which loads the SDOT
// operands right before their first use. An in-order core (Cortex-A55) then
// stalls on every operand and runs about one SDOT every two cycles. The asm
// bodies load every operand long before its use and assemble the 128-bit
// operands from 64-bit loads (ldr d + ldr x + ins), which pair with an SDOT
// by element on the A55 while a 128-bit load does not.
//
// Operands: out = output panel [w, k0]; row = input at (ic_outer 0, fh 0) of
// the first column; f = filter panel, contiguous [IC_outer, FH, 3, k0, c0];
// n = IC_outer * FH (>= 1); sh = input_stride_h; d = input_stride_ic_outer -
// (FH - 1) * input_stride_h; fh = FH; acc != 0 accumulates onto the panel.
// Reads exactly w + 2 input columns per row and n * 192 filter bytes.
#include "iree/builtins/ukernel/arch/arm_64/conv_nchwc_arm_64_dotprod_fw3.inl"

#define IREE_UK_CONV_NCHWC_S8_FW3_FUNC(W)                                      \
  IREE_UK_ATTRIBUTE_ALWAYS_INLINE static inline void                           \
  iree_uk_conv_nchwc_s8_fw3_w##W(                                              \
      iree_uk_int32_t* out, const iree_uk_int8_t* row,                         \
      const iree_uk_int8_t* f, long n, long sh, long d, long fh, long acc) {   \
    __asm__ volatile(IREE_UK_CONV_NCHWC_S8_FW3_ASM_W##W                        \
                     : [row] "+&r"(row), [f] "+&r"(f), [n] "+&r"(n)            \
                     : [out] "r"(out), [sh] "r"(sh), [d] "r"(d), [fh] "r"(fh), \
                       [acc] "r"(acc)                                          \
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",   \
                       "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",  \
                       "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", \
                       "v25", "v26", "v27", "v28", "v29", "v30", "v31", "x8",  \
                       "x9", "x10", "x11", "x12", "x13", "x14", "x15", "cc",   \
                       "memory");                                              \
  }
IREE_UK_CONV_NCHWC_S8_FW3_FUNC(1)
IREE_UK_CONV_NCHWC_S8_FW3_FUNC(2)
IREE_UK_CONV_NCHWC_S8_FW3_FUNC(3)
IREE_UK_CONV_NCHWC_S8_FW3_FUNC(4)
IREE_UK_CONV_NCHWC_S8_FW3_FUNC(5)
IREE_UK_CONV_NCHWC_S8_FW3_FUNC(6)
// 7 columns use all 32 registers (28 accumulators, 2 input, 2 filter), so its
// operands are loaded closer to their uses: about 20% more cycles per SDOT
// than the 6-wide body. Used by the 7x16x4 tile below.
IREE_UK_CONV_NCHWC_S8_FW3_FUNC(7)
#undef IREE_UK_CONV_NCHWC_S8_FW3_FUNC

// The same for stride_w == 2, for output widths 1..5: a row window of
// 2 * (w - 1) + 3 input columns in up to 3 registers (+ 3 for the next pass)
// leaves room for 20 accumulators.
#define IREE_UK_CONV_NCHWC_S8_FW3S2_FUNC(W)                                    \
  IREE_UK_ATTRIBUTE_ALWAYS_INLINE static inline void                           \
  iree_uk_conv_nchwc_s8_fw3s2_w##W(                                            \
      iree_uk_int32_t* out, const iree_uk_int8_t* row,                         \
      const iree_uk_int8_t* f, long n, long sh, long d, long fh, long acc) {   \
    __asm__ volatile(IREE_UK_CONV_NCHWC_S8_FW3S2_ASM_W##W                      \
                     : [row] "+&r"(row), [f] "+&r"(f), [n] "+&r"(n)            \
                     : [out] "r"(out), [sh] "r"(sh), [d] "r"(d), [fh] "r"(fh), \
                       [acc] "r"(acc)                                          \
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",   \
                       "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",  \
                       "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", \
                       "v25", "v26", "v27", "v28", "v29", "v30", "v31", "x8",  \
                       "x9", "x10", "x11", "x12", "x13", "x14", "x15", "cc",   \
                       "memory");                                              \
  }
IREE_UK_CONV_NCHWC_S8_FW3S2_FUNC(1)
IREE_UK_CONV_NCHWC_S8_FW3S2_FUNC(2)
IREE_UK_CONV_NCHWC_S8_FW3S2_FUNC(3)
IREE_UK_CONV_NCHWC_S8_FW3S2_FUNC(4)
IREE_UK_CONV_NCHWC_S8_FW3S2_FUNC(5)
#undef IREE_UK_CONV_NCHWC_S8_FW3S2_FUNC

void iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod(
    void* IREE_UK_RESTRICT output_panel,
    const void* IREE_UK_RESTRICT input_panel,
    const void* IREE_UK_RESTRICT filter_panel,
    const iree_uk_conv_nchwc_params_t* params) {
  IREE_UK_ASSERT(params->ow_count > 0 && params->ow_count <= OW_TILE);
  iree_uk_int32_t* IREE_UK_RESTRICT out_ptr = (iree_uk_int32_t*)output_panel;
  const iree_uk_int8_t* IREE_UK_RESTRICT in_ptr =
      (const iree_uk_int8_t*)input_panel;
  const iree_uk_int8_t* IREE_UK_RESTRICT f_ptr =
      (const iree_uk_int8_t*)filter_panel;
  if ((params->stride_w == 1 || params->stride_w == 2) && params->FW == 3 &&
      params->filter_stride_fh == 3 * K0 * C0 &&
      params->filter_stride_ic_outer == params->FH * 3 * K0 * C0 &&
      params->IC_outer > 0 && params->FH > 0) {
    const long fh = (long)params->FH;
    const long n = (long)params->IC_outer * fh;
    const long sh = (long)params->input_stride_h;
    const long d = (long)params->input_stride_ic_outer - (fh - 1) * sh;
    const long acc = (params->flags & IREE_UK_FLAG_CONV_NCHWC_ACCUMULATE) != 0;
    if (params->stride_w == 2) {
#define IREE_UK_CONV_FW3S2_CASE(W)                                         \
  case W:                                                                  \
    iree_uk_conv_nchwc_s8_fw3s2_w##W(out_ptr, in_ptr, f_ptr, n, sh, d, fh, \
                                     acc);                                 \
    return;
      // A 6-wide stride-2 tile falls through to the C kernel below.
      switch (params->ow_count) {
        IREE_UK_CONV_FW3S2_CASE(5)
        IREE_UK_CONV_FW3S2_CASE(4)
        IREE_UK_CONV_FW3S2_CASE(3)
        IREE_UK_CONV_FW3S2_CASE(2)
        IREE_UK_CONV_FW3S2_CASE(1)
      }
#undef IREE_UK_CONV_FW3S2_CASE
    } else {
#define IREE_UK_CONV_FW3_CASE(W)                                               \
  case W:                                                                      \
    iree_uk_conv_nchwc_s8_fw3_w##W(out_ptr, in_ptr, f_ptr, n, sh, d, fh, acc); \
    return;
      switch (params->ow_count) {
        IREE_UK_CONV_FW3_CASE(6)
        IREE_UK_CONV_FW3_CASE(5)
        IREE_UK_CONV_FW3_CASE(4)
        IREE_UK_CONV_FW3_CASE(3)
        IREE_UK_CONV_FW3_CASE(2)
        IREE_UK_CONV_FW3_CASE(1)
      }
#undef IREE_UK_CONV_FW3_CASE
    }
  }
  // Instantiate every ow_count with a constant so that the per-column guards
  // fold away: no ow_count-dependent branch is left in the reduction loop,
  // also on the right-edge tail.
#define IREE_UK_CONV_TAIL_CASE(W)                                           \
  case W:                                                                   \
    iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(             \
        out_ptr, in_ptr, f_ptr, params, W, /*contiguous_full_tile=*/false); \
    return;
  switch (params->ow_count) {
    case OW_TILE:
      if (params->stride_w == 1) {
        iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(
            out_ptr, in_ptr, f_ptr, params, OW_TILE,
            /*contiguous_full_tile=*/true);
      } else {
        iree_uk_conv_nchwc_tile_s8s8s32_6x16x4_arm_64_dotprod_impl(
            out_ptr, in_ptr, f_ptr, params, OW_TILE,
            /*contiguous_full_tile=*/false);
      }
      return;
      IREE_UK_CONV_TAIL_CASE(5)
      IREE_UK_CONV_TAIL_CASE(4)
      IREE_UK_CONV_TAIL_CASE(3)
      IREE_UK_CONV_TAIL_CASE(2)
      IREE_UK_CONV_TAIL_CASE(1)
  }
#undef IREE_UK_CONV_TAIL_CASE
}

#undef OW_TILE

// 7-wide variant of the tile above, for full tiles with stride_w == 1 only:
// an output tile of [OW_TILE=7, k0=16] in 28 accumulators. The entry point
// selects it when OW is a multiple of 7 (7, 14, 28, 56 and 112 all are), so
// that such rows have no right-edge tail and need one filter pass fewer.
//
// Register budget: 28 accumulators + 2 input vectors leave 2 of the 32 NEON
// registers, so the 4 SDOT filter operands are loaded one at a time, right
// before the 7 SDOTs that use them, instead of all 4 up front. The 7
// contiguous input quads are loaded with two overlapping 16-byte loads
// (columns 0-3 and 3-6), which stay inside the 7 columns the tile reads.
#define OW_TILE 7

void iree_uk_conv_nchwc_tile_s8s8s32_7x16x4_arm_64_dotprod(
    void* IREE_UK_RESTRICT output_panel,
    const void* IREE_UK_RESTRICT input_panel,
    const void* IREE_UK_RESTRICT filter_panel,
    const iree_uk_conv_nchwc_params_t* params) {
  IREE_UK_ASSERT(params->ow_count == OW_TILE && params->stride_w == 1);
  iree_uk_int32_t* IREE_UK_RESTRICT out_ptr = (iree_uk_int32_t*)output_panel;
  const iree_uk_int8_t* IREE_UK_RESTRICT in_ptr =
      (const iree_uk_int8_t*)input_panel;
  const iree_uk_int8_t* IREE_UK_RESTRICT f_ptr =
      (const iree_uk_int8_t*)filter_panel;
  const iree_uk_index_t IC_outer = params->IC_outer;
  const iree_uk_index_t FH = params->FH;
  const iree_uk_index_t FW = params->FW;

  if (FW == 3 && params->filter_stride_fh == 3 * K0 * C0 &&
      params->filter_stride_ic_outer == FH * 3 * K0 * C0 && IC_outer > 0 &&
      FH > 0) {
    const long sh = (long)params->input_stride_h;
    iree_uk_conv_nchwc_s8_fw3_w7(
        out_ptr, in_ptr, f_ptr, (long)IC_outer * (long)FH, sh,
        (long)params->input_stride_ic_outer - ((long)FH - 1) * sh, (long)FH,
        (params->flags & IREE_UK_FLAG_CONV_NCHWC_ACCUMULATE) != 0);
    return;
  }

  const iree_uk_index_t in_stride_h = params->input_stride_h;
  const iree_uk_index_t in_stride_ic_outer = params->input_stride_ic_outer;
  const iree_uk_index_t f_stride_fw = (iree_uk_index_t)K0 * C0;
  const iree_uk_index_t f_stride_fh = params->filter_stride_fh;
  const iree_uk_index_t f_stride_ic_outer = params->filter_stride_ic_outer;

  // acc[i][g] lane j holds output[ow + i, OC_GROUP * g + j].
  int32x4_t acc[OW_TILE][NUM_OC_GROUPS];
  IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
    IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
      if (params->flags & IREE_UK_FLAG_CONV_NCHWC_ACCUMULATE) {
        acc[i][g] = vld1q_s32(out_ptr + i * K0 + g * OC_GROUP);
      } else {
        acc[i][g] = vdupq_n_s32(0);
      }
    }
  }

  for (iree_uk_index_t ic_o = 0; ic_o < IC_outer; ++ic_o) {
    const iree_uk_int8_t* in_ic = in_ptr + ic_o * in_stride_ic_outer;
    const iree_uk_int8_t* f_ic = f_ptr + ic_o * f_stride_ic_outer;

    for (iree_uk_index_t fh = 0; fh < FH; ++fh) {
      const iree_uk_int8_t* in_h = in_ic + fh * in_stride_h;
      const iree_uk_int8_t* f_h = f_ic + fh * f_stride_fh;

      for (iree_uk_index_t fw = 0; fw < FW; ++fw) {
        const iree_uk_int8_t* in_fw = in_h + fw * C0;
        const iree_uk_int8_t* f_fw = f_h + fw * f_stride_fw;

        // Input quads of columns 0-3 and 3-6.
        int8x16_t in_0123 = vld1q_s8(in_fw);
        int8x16_t in_3456 = vld1q_s8(in_fw + 3 * C0);
        IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
          int8x16_t filter = vld1q_s8(f_fw + g * OC_GROUP * C0);
          acc[0][g] = vdotq_laneq_s32(acc[0][g], filter, in_0123, 0);
          acc[1][g] = vdotq_laneq_s32(acc[1][g], filter, in_0123, 1);
          acc[2][g] = vdotq_laneq_s32(acc[2][g], filter, in_0123, 2);
          acc[3][g] = vdotq_laneq_s32(acc[3][g], filter, in_0123, 3);
          acc[4][g] = vdotq_laneq_s32(acc[4][g], filter, in_3456, 1);
          acc[5][g] = vdotq_laneq_s32(acc[5][g], filter, in_3456, 2);
          acc[6][g] = vdotq_laneq_s32(acc[6][g], filter, in_3456, 3);
        }
      }
    }
  }

  IREE_UK_UNROLL for (int i = 0; i < OW_TILE; ++i) {
    IREE_UK_UNROLL for (int g = 0; g < NUM_OC_GROUPS; ++g) {
      vst1q_s32(out_ptr + i * K0 + g * OC_GROUP, acc[i][g]);
    }
  }
}

#undef OW_TILE
#undef K0
#undef C0
#undef OC_GROUP
#undef NUM_OC_GROUPS
