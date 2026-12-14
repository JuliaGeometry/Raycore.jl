```markdown (editor=false, logging=false, output=true, id=1)
# Ray Tracing on the GPU

In this tutorial, we'll take the ray tracer from the previous tutorial and port it to the GPU using **KernelAbstractions.jl** and a GPU backend of choice (CUDA.jl, AMDGPU.jl, OpenCL.jl, OneApi.jl, or Metal.jl). We'll explore three different kernel implementations, each with different optimization strategies, and benchmark their performance against each other.

By the end, you'll understand how to write efficient GPU kernels for ray tracing and the tradeoffs between different approaches!

## Setup

```
```julia (editor=true, logging=false, output=true, id=2)
using Raycore, GeometryBasics, LinearAlgebra
using Colors, ImageShow
using WGLMakie
using KernelAbstractions
using BenchmarkTools
```
```markdown (editor=false, logging=false, output=true, id=3)
To run things on the GPU with KernelAbstractions, you need to choose the correct package for your GPU and set the array type we use from there on.

```
```julia (editor=true, logging=false, output=true, id=4)
#using CUDA; GArray = CuArray; # For NVIDIA GPUS
#using AMDGPU; GArray = ROCArray; # for AMD GPUs
#using Metal; GArray = MtlArray; # for Apple hardware
#using oneAPI; GArray = oneArray; # for intel
# OpenCL with the pocl backend should work for most CPUs and some GPUs, but might not be as fast.
# using pocl_jll, OpenCL; GArray = CLArray;
GArray = Array # For the tutorial to run on CI we just use the CPU
```
```markdown (editor=false, logging=false, output=true, id=5)
**Ready for GPU!** We have:

  * `Raycore` for fast ray-triangle intersections
  * `KernelAbstractions` for portable GPU kernels (works with CUDA, AMD, Metal, oneAPI, and OpenCL)
  * `BenchmarkTools` for performance comparison

## Part 1: Scene Setup (Same as CPU Tutorial)

Let's use the exact same scene as the CPU tutorial - the Makie cat with room geometry:

```
```julia (editor=true, logging=false, output=true, id=6)
# Load and prepare the cat model
include("raytracing-core.jl")
bvh, ctx = example_scene()
md"**Scene loaded: $(length(bvh.all_blas_prims)) triangles, $(length(ctx.materials)) materials**"
```
```markdown (editor=false, logging=false, output=true, id=7)
## Part 2: GPU Kernel Version 1 - Basic Naive Approach

The simplest GPU kernel - one thread per pixel:

```
```julia (editor=true, logging=false, output=true, id=8)
import KernelAbstractions as KA

# Basic kernel: one thread per pixel, straightforward implementation
@kernel function raytrace_kernel_v1!(
    img, @Const(bvh), @Const(ctx),
    camera_pos, focal_length, aspect, sky_color, ::Val{NSamples}
) where {NSamples}
    # Get pixel coordinates
    idx = @index(Global, Linear)
    height, width = size(img)
    # Convert linear index to 2D coordinates
    x = ((idx - 1) % width) + 1
    y = ((idx - 1) ÷ width) + 1
    if x <= width && y <= height
        # Generate camera ray and calculate a simple light model
        color = Vec3f(0)
        for i in 1:NSamples
            color = color .+ sample_light(bvh, ctx, width, height, camera_pos, focal_length, aspect, x, y, sky_color)
        end
        @inbounds img[y, x] = to_rgb(color ./ NSamples)
    end
end
```
```markdown (editor=false, logging=false, output=true, id=9)
The `trace_gpu` function is a universal launcher that works with any of our kernels. It handles the backend-specific setup automatically using **KernelAbstractions.jl**:

```
```julia (editor=true, logging=false, output=true, id=10)
function trace_gpu(kernel, img, bvh, ctx;
        camera_pos=Point3f(0, -0.9, -2.5), fov=45.0f0,
        sky_color=RGB{Float32}(0.5f0,0.7f0,1.0f0),
        samples_per_pixel=4,
        ndrange=length(img), tilesize=nothing
    )
    height, width = size(img)
    aspect = Float32(width / height)
    focal_length = 1.0f0 / tan(deg2rad(fov / 2))

    # KernelAbstractions automatically detects the backend (CPU/GPU) from the array type
    backend = KA.get_backend(img)

    # Create the kernel with or without tilesize (for workgroup configuration)
    kernel! = isnothing(tilesize) ? kernel(backend) : kernel(backend, tilesize)

    kernel!(img, bvh, ctx, camera_pos, focal_length, aspect, sky_color, Val(samples_per_pixel), ndrange=ndrange)

    # Ensure GPU computation completes before returning
    KA.synchronize(backend)
    return img
end
```
```markdown (editor=false, logging=false, output=true, id=11)
**Key KernelAbstractions.jl concepts:**

  * **Backend detection**: `get_backend(array)` automatically determines if we're using CPU, AMD GPU, NVIDIA GPU, etc.
  * **Kernel compilation**: `kernel(backend)` compiles the kernel for the specific backend
  * **Workgroup configuration**: Optional `tilesize` parameter controls thread organization
  * **Thread indexing**: Inside kernels, use `@index(Global, Linear)` or `@index(Global, Cartesian)` to get thread IDs
  * **Synchronization**: `synchronize(backend)` ensures all GPU work completes before continuing

Let's test kernel v1 on the CPU (yes, they always work with normal Arrays):

```
```julia (editor=true, logging=false, output=true, id=12)
img = fill(RGBf(0, 0, 0), 400, 720)
bench_kernel_cpu_v1 = @benchmark trace_gpu(raytrace_kernel_v1!, img, bvh, ctx)
img
```
```markdown (editor=false, logging=false, output=true, id=13)
To run things on the GPU, we simply convert the arrays to the GPU backend array type. `to_gpu` is a helper in Raycore to convert nested structs correctly for the kernel. It's not doing anything special, besides that struct of arrays need to be converted to device arrays and for pure arrays `GPUArray(array)` is enough.

```
```julia (editor=true, logging=false, output=true, id=14)
using Raycore: to_gpu
img = fill(RGBf(0, 0, 0), 400, 720)
img_gpu = GArray(img);
bvh_gpu = to_gpu(GArray, bvh);
ctx_gpu = to_gpu(GArray, ctx);
bench_kernel_v1 = @benchmark trace_gpu(raytrace_kernel_v1!, img_gpu, bvh_gpu, ctx_gpu)
# Bring back to CPU to display image
Array(img_gpu)
```
```markdown (editor=false, logging=false, output=true, id=15)
**First GPU render!** This is the simplest approach - one thread per pixel with no optimization.

## Part 3: Optimized Kernel - Loop Unrolling

Loop overhead is significant on GPUs! Manually unrolling the sampling loop eliminates this overhead:

```
```julia (editor=true, logging=false, output=true, id=16)
# Optimized kernel: Unrolled sampling loop
@kernel function raytrace_kernel_unrolled!(
        img, @Const(bvh), @Const(ctx),
        camera_pos, focal_length, aspect, sky_color, ::Val{NSamples}
    ) where {NSamples}
    idx = @index(Global, Linear)
    height, width = size(img)
    x = ((idx - 1) % width) + 1
    y = ((idx - 1) ÷ width) + 1
    if x <= width && y <= height
        # ntuple with compile-time constant for unrolling
        samples = ntuple(NSamples) do i
            sample_light(bvh, ctx, width, height,
                camera_pos, focal_length, aspect,
                x, y, sky_color
            )
        end
        color = mean(samples)
        @inbounds img[y, x] = to_rgb(color)
    end
end

bench_kernel_unrolled = @benchmark trace_gpu(raytrace_kernel_unrolled!, img_gpu, bvh_gpu, ctx_gpu)
Array(img_gpu)
```
```markdown (editor=false, logging=false, output=true, id=17)
  * This eliminates branch overhead from loop conditions
  * Reduces register pressure
  * Better instruction-level parallelism
  * **1.39x faster than baseline!**

## Part 4: Tiled Kernel with Optimized Tile Size

The tile size dramatically affects performance. Let's use the optimal size discovered through benchmarking:

```
```julia (editor=true, logging=false, output=true, id=18)
# Tiled kernel with optimized tile size
@kernel function raytrace_kernel_tiled!(
    img, bvh, ctx,
    camera_pos, focal_length, aspect, sky_color, ::Val{NSamples}
) where {NSamples}
    # Get tile and local coordinates
    _tile_xy = @index(Group, Cartesian)
    _local_xy = @index(Local, Cartesian)
    _groupsize = @groupsize()

    # Direct tuple unpacking is faster than Vec construction
    tile_x, tile_y = Tuple(_tile_xy)
    local_x, local_y = Tuple(_local_xy)
    group_w, group_h = _groupsize

    # Compute global pixel coordinates
    x = (tile_x - 1) * group_w + local_x
    y = (tile_y - 1) * group_h + local_y

    height, width = size(img)
    if x <= width && y <= height
        samples = ntuple(NSamples) do i
            sample_light(bvh, ctx, width, height,
                camera_pos, focal_length, aspect,
                x, y, sky_color
            )
        end
        color = mean(samples)
        @inbounds img[y, x] = to_rgb(color)
    end
end
bench_kernel_tiled_32_16 = @benchmark trace_gpu(
    $raytrace_kernel_tiled!, $img_gpu, $bvh_gpu, $ctx_gpu;
    ndrange=size($img_gpu), tilesize=(32,16))

# Benchmark two more important tile sizes for comparison
bench_kernel_tiled_32_32 = @benchmark trace_gpu(
    $raytrace_kernel_tiled!, $img_gpu, $bvh_gpu, $ctx_gpu;
    ndrange=size($img_gpu), tilesize=(32,32))

bench_kernel_tiled_8_8 = @benchmark trace_gpu(
    $raytrace_kernel_tiled!, $img_gpu, $bvh_gpu, $ctx_gpu;
    ndrange=size($img_gpu), tilesize=(8,8))

# Use optimal tile size: (32, 16) - discovered through benchmarking!
Array(img_gpu)
```
```markdown (editor=false, logging=false, output=true, id=19)
**Tile size matters!** With `(32, 16)` tiles, this kernel is **1.22x faster** than baseline. With poor tile sizes like `(8, 8)`, it can be **2.5x slower**!

## Part 5: Wavefront Path Tracing

The wavefront approach reorganizes ray tracing to minimize thread divergence by grouping similar work together. Instead of each thread handling an entire pixel's path, we separate the work into stages. Discussing the exact implementation is outside the scope of this tutorial, so we only include the finished renderer here:

```
```julia (editor=true, logging=false, output=true, id=20)
include("wavefront-renderer.jl")
```
```markdown (editor=false, logging=false, output=true, id=21)
Let's benchmark the wavefront renderer on both CPU and GPU:

```
```julia (editor=true, logging=false, output=true, id=22)
# CPU benchmark
renderer_cpu = WavefrontRenderer(img, bvh, ctx)
bench_wavefront_cpu = @benchmark render!($renderer_cpu)

# GPU benchmark
renderer_gpu = to_gpu(GArray, renderer_cpu)
bench_wavefront_gpu = @benchmark render!($renderer_gpu)

renderer_gpu = to_gpu(GArray, WavefrontRenderer(img, bvh, ctx; samples_per_pixel=16))
render!(renderer_gpu)
# Display result
Array(renderer_gpu.framebuffer)
```
```markdown (editor=false, logging=false, output=true, id=23)
**Wavefront benefits:**

  * Reduces thread divergence by grouping similar work
  * Better memory access patterns
  * Scales well with scene complexity
  * Enables advanced features like path tracing

## Part 6: Comprehensive Performance Benchmarks

Now let's compare all kernels including the wavefront renderer:

```
```julia (editor=true, logging=false, output=true, id=24)
benchmarks = [
    bench_kernel_v1, bench_kernel_cpu_v1, bench_kernel_unrolled,
    bench_kernel_tiled_8_8, bench_kernel_tiled_32_16, bench_kernel_tiled_32_32,
    bench_wavefront_cpu, bench_wavefront_gpu
]
labels = [
    "Baseline\n(gpu)", "Baseline\n(cpu)", "Unrolled",
    "Tiled\n(8×8)", "Tiled\n(32×16)", "Tiled\n(32×32)",
    "Wavefront\n(cpu)", "Wavefront\n(gpu)"
]

fig, times, speedups = plot_kernel_benchmarks(benchmarks, labels)
# save(data"gpu-benchmarks.png", fig; backend=Main.GLMakie)
# We use the Fig from my local run, since on CI this won't show the differences
DOM.img(src=Asset(data"gpu-benchmarks.png"), width="700px")
```
```markdown (editor=false, logging=false, output=true, id=25)
### Next Steps

  * Add **adaptive sampling** (more samples only where needed)
  * Explore **shared memory** optimizations for BVH traversal
  * Implement **streaming multisampling** across frames

```
