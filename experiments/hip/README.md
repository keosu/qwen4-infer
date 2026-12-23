# HIP experiments (not part of the build)

Question: would HIP kernels make this engine faster than its Vulkan compute
shaders on the Radeon 890M (gfx1150)? Measured in December 2026 with the HIP SDK
10.2 (TheRock wheels) and the runtime of Adrenalin driver 32.0.32029
(`amdhip64_7.dll`), Windows 11, 16 GB VGM.

## Answer

- **Decode: no.** Decode is memory-bandwidth bound (~2.39 GB of weights per
  token). HIP reads memory exactly as fast as Vulkan (102 vs 100 GB/s streaming),
  and its kernel launches cost more (2.2-2.7 vs 1.35 us per small read; decode
  runs ~1000 dispatches per token). The dense decode matvecs already run at
  90-97 GB/s.
- **Prefill MoE matmuls: yes, ~1.7x**, but not because of HIP itself: the gain
  comes from decoding each lane's weights straight into its WMMA registers,
  which is possible because the gfx11 WMMA register layout is documented. The
  AMD Vulkan driver lays out cooperative-matrix elements the same way (subgroup
  size 32), so the same design now runs in Vulkan:
  `engine/shaders/matmul_direct.glsl`.
- **HIP inside the Vulkan engine is not possible here.** Memory can be shared
  (Vulkan exports device-local memory, HIP imports it; HIP's writes are visible
  to Vulkan), but every imported GiB is counted twice against the GPU memory
  budget: HIP's free memory drops by 2 GiB per imported GiB and Vulkan
  allocations fail after ~11 GiB (`interop_budget.hip`). The model needs
  13.3 GB of device-local weights. A complete HIP port (decode included) would
  bring nothing for decode.

## Numbers (one 1024-token prefill chunk, every token routed to 8 of 256 experts)

| per layer, IQ3_S experts | Vulkan matmul_coop | Vulkan matmul_direct | HIP (moe_matmul.hip) |
|---|---|---|---|
| gate+up (K 2048 -> 2x512) | 11.0 ms | 7.8 ms | 6.3-6.5 ms |
| down (K 512 -> 2048) | 6.1 ms | 5.1 ms | 3.9-4.0 ms |

(Vulkan: `engine/tools/bench_matmul`; HIP: `bench_moe`, grid bounded by the
chunk's 1024 tokens as in the engine. HIP is still ahead mostly on the down
projection; Vulkan's 32 KB of shared memory per workgroup vs HIP's 64 KB and
the per-lane block loads are the likely differences.)

| | Vulkan | HIP |
|---|---|---|
| streaming read, 1 GiB | 100 GB/s | 102 GB/s |
| 64 KB read per dispatch / launch | 1.35 us | 2.2-2.7 us |
| shared memory per workgroup | 32 KB | 64 KB |
| WMMA f16 16x16x16 peak | - | ~19 TFLOPS |

## Files

- `moe_matmul.hip`, `moe_args.h`: the HIP MoE matmul kernels (IQ3_S, IQ3_XXS;
  gate+up fused) - the prototype of `matmul_direct.glsl`.
- `bench_moe.hip`: their speed for several tile shapes, checked against a CPU
  dequantization.
- `probe.hip`: device properties, bandwidth, launch overhead, WMMA peak.
- `interop_budget.hip`: Vulkan -> HIP memory sharing and its double-counted budget.
- `hybrid-integration.patch` (applies to commit ec82a27): the engine running
  these kernels inside prefill passes on memory shared with Vulkan
  (`Recorder::split`, exportable `MemKind::DeviceShared` arenas loaded through
  a staging buffer, the HIP runtime loaded at run time). It works for small
  memory footprints but fails to import the weights here (budget, above);
  worth revisiting only if a driver stops counting shared memory twice.

## Build / run

HIP SDK root (e.g. `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/
"rocm[libraries,devel,device-gfx1150]==10.2.0"` into a venv: the root is
`<venv>/Lib/site-packages/_rocm_sdk_devel`):

```
H=<sdk root>/bin/hipcc.exe
$H --offload-arch=gfx1150 -O3 -std=c++20 probe.hip -o probe.exe
$H --offload-arch=gfx1150 -O3 -std=c++20 bench_moe.hip -o bench_moe.exe       # bench_moe [iq3_s|iq3_xxs]
$H --offload-arch=gfx1150 -O2 -std=c++20 -I"$VULKAN_SDK/Include" interop_budget.hip \
   -o interop_budget.exe -L"$VULKAN_SDK/Lib" -lvulkan-1                           # interop_budget [buffers]
```

The executables use the driver's HIP runtime (`C:\Windows\System32\amdhip64_7.dll`).
Stop the server first: `interop_budget` allocates up to ~11 GiB.
