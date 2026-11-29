// gpu_sqdist_fused.cu — GENERATED ARTIFACT, do not hand-edit.
//
// Kernel: O[i] = sum_j (A[i,j] - B[j])^2, one thread per row, fp32.
// Generated 2026-11-30 with the internal PTX emitter (raw-pointer ABI)
// for the emaopt gpu_emeans greedy k-means++ init distance op.
// The PTX below is generated output; this file
// only wraps it in a C string plus a CUDA driver-API loader so the repo's
// nvcc build can carry it. It is NOT wired into gpu_emeans.py or build.py
// yet — that integration (loader + fallback when the kernel is absent) is a
// separate decision. Measured 2026-11-30, RTX 4090, 100k x 128:
//   torch broadcast 0.190 ms/call -> x5000 calls = 0.95s
//   this kernel      0.057 ms/call -> x5000 calls = 0.29s  (3.31x)
// Parity vs torch: max rel diff 7.7e-07 (fp32 accumulation order).
// Requires ptxas >= 12.8 (PTX .version 8.5); build with -lcuda.

#include <cuda.h>

static const char* kSqdistFusedPtx =
".version 8.5\n"
".target sm_70\n"
".address_size 64\n"
"\n"
".visible .entry _rowwise_sq_dist_kernel(\n"
"	.param .u64 .ptr .global .align 1 A_ptr,\n"
"	.param .u64 .ptr .global .align 1 B_ptr,\n"
"	.param .u64 .ptr .global .align 1 O_ptr,\n"
"	.param .u64 rows,\n"
"	.param .u64 _extra1,\n"
"	.param .u64 _extra2,\n"
"	.param .u64 cols\n"
")\n"
".reqntid 256, 1, 1\n"
"{\n"
"	.reg .u64 %rd0;\n"
"	.reg .u64 %rd1;\n"
"	.reg .u64 %rd2;\n"
"	.reg .u64 %rd3;\n"
"	.reg .u64 %rd4;\n"
"	.reg .u64 %rd5;\n"
"	.reg .u64 %rd6;\n"
"	.reg .u32 %r0;\n"
"	.reg .u32 %r1;\n"
"	.reg .u32 %r2;\n"
"	.reg .u64 %rd7;\n"
"	.reg .u64 %rd8;\n"
"	.reg .u64 %rd9;\n"
"	.reg .u64 %rd10;\n"
"	.reg .u64 %rd11;\n"
"	.reg .u64 %rd12;\n"
"	.reg .u64 %rd13;\n"
"	.reg .u64 %rd14;\n"
"	.reg .f32 %f0;\n"
"	.reg .u64 %rd15;\n"
"	.reg .u64 %rd16;\n"
"	.reg .f32 %f1;\n"
"	.reg .u64 %rd17;\n"
"	.reg .f32 %f2;\n"
"	.reg .f32 %f3;\n"
"	.reg .pred %p<3>;\n"
"	.reg .u64 %rd18;\n"
"	ld.param.u64 %rd0, [A_ptr];\n"
"	ld.param.u64 %rd1, [B_ptr];\n"
"	ld.param.u64 %rd2, [O_ptr];\n"
"	ld.param.u64 %rd3, [rows];\n"
"	ld.param.u64 %rd4, [_extra1];\n"
"	ld.param.u64 %rd5, [_extra2];\n"
"	ld.param.u64 %rd6, [cols];\n"
"	mov.u32 %r0, %tid.x;\n"
"	mov.u32 %r1, %ctaid.x;\n"
"	mov.u32 %r2, %ntid.x;\n"
"	cvt.u64.u32 %rd7, %r0;\n"
"	cvt.u64.u32 %rd8, %r1;\n"
"	cvt.u64.u32 %rd9, %r2;\n"
"	mul.lo.s64 %rd10, %rd8, %rd9;\n"
"	add.s64 %rd10, %rd10, %rd7;\n"
"	setp.ge.u64 %p0, %rd10, %rd3;\n"
"	@!%p0 bra $_else_0;\n"
"	ret;\n"
"	bra $_endif_1;\n"
"$_else_0:\n"
"$_endif_1:\n"
"	mov.u64 %rd11, 0;\n"
"	mul.lo.s64 %rd12, %rd10, %rd6;\n"
"	mul.lo.s64 %rd13, %rd12, 4;\n"
"	add.u64 %rd14, %rd0, %rd13;\n"
"	mov.f32 %f0, 0.0;\n"
"sqdist_loop:\n"
"	setp.lt.u64 %p1, %rd11, %rd6;\n"
"	@!%p1 bra $_else_2;\n"
"	shl.b64 %rd15, %rd11, 2;\n"
"	add.u64 %rd16, %rd14, %rd15;\n"
"	ld.global.f32 %f1, [%rd16];\n"
"	add.u64 %rd17, %rd1, %rd15;\n"
"	ld.global.f32 %f2, [%rd17];\n"
"	sub.f32 %f3, %f1, %f2;\n"
"	fma.rn.f32 %f0, %f3, %f3, %f0;\n"
"	add.s64 %rd11, %rd11, 1;\n"
"	setp.lt.u64 %p2, %rd11, %rd6;\n"
"	@!%p2 bra $_else_4;\n"
"	bra sqdist_loop;\n"
"	bra $_endif_5;\n"
"$_else_4:\n"
"$_endif_5:\n"
"	bra $_endif_3;\n"
"$_else_2:\n"
"$_endif_3:\n"
"	mul.lo.s64 %rd18, %rd10, 4;\n"
"	add.s64 %rd18, %rd18, %rd2;\n"
"	st.global.f32 [%rd18], %f0;\n"
"}\n";

extern "C" const char* sqdist_fused_ptx(void) {
  return kSqdistFusedPtx;
}

// Load the embedded PTX and resolve the kernel. Caller owns the module.
// Returns CUDA_SUCCESS on success.
extern "C" CUresult sqdist_fused_load(CUmodule* mod, CUfunction* fn) {
  CUresult r = cuModuleLoadData(mod, kSqdistFusedPtx);
  if (r != CUDA_SUCCESS) return r;
  return cuModuleGetFunction(fn, *mod, "_rowwise_sq_dist_kernel");
}
