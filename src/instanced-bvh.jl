# ==============================================================================
# Instanced BVH - Two-Level Acceleration Structure
# ==============================================================================
#
# Based on AMD RadeonRays SDK architecture:
# - BLAS (Bottom-Level Acceleration Structure): BVH over triangle geometry
# - TLAS (Top-Level Acceleration Structure): BVH over instances with transforms
# - Two-level traversal with transform handling
#
# Key optimizations:
# - LBVH (Linear BVH) construction using 30-bit Morton codes
# - Parametrized array types for CPU/GPU compatibility
# - Fully type-stable traversal kernels
# - Compact memory layout for cache efficiency
#
# Architecture (GPU-First):
# - BLASes are built directly on the backend (GPU arrays from the start)
# - TLAS stores a Vector of backend BLASes (CPU vector for management, but arrays inside are on GPU)
# - During sync!/adapt, isbits device pointers are extracted for kernel traversal
# - CPU-side dictionaries provide O(1) instance lookup
# - No CPU→GPU copy needed for BLAS data during sync!

using StaticArrays
using LinearAlgebra: I, det
import KernelAbstractions as KA
import AcceleratedKernels as AK

"""Mat3x4f

Row-major Float32 3×4 affine, stored as `SMatrix{4,3,Float32,12}` so linear
indices run along rows. Byte-identical to `VkTransformMatrixKHR`; Metal repacks
it into its column-major descriptor layout."""
const Mat3x4f = SMatrix{4, 3, Float32, 12}
# Backends hand these bytes to drivers, so the layout is asserted.
@assert sizeof(Mat3x4f) == 48   "Mat3x4f must be 48 bytes (12 × Float32)"
@assert isbitstype(Mat3x4f)     "Mat3x4f must be plain bits for kernel use"

# ==============================================================================
# Core Data Structures
# ==============================================================================

"""
    BVHNode2

Compact BVH node for two-child binary trees.
Stores AABBs for both children inline (BVH2IL layout from RadeonRays).

Fields:
- `aabb0_min`, `aabb0_max`: Child 0 bounding box (or vertex data for leaves)
- `aabb1_min`, `aabb1_max`: Child 1 bounding box (or unused for leaves)
- `child0`: Child 0 index (INVALID_NODE for leaves)
- `child1`: Child 1 index (or primitive index for leaves)
- `parent`: Parent node index
"""
struct BVHNode2
    # Child 0 AABB (or triangle vertex 0 for leaves)
    aabb0_min::Point3f
    aabb0_max::Point3f

    # Child 1 AABB (or triangle vertices 1,2 for leaves)
    aabb1_min::Point3f
    aabb1_max::Point3f

    # Topology
    child0::UInt32  # INVALID_NODE (0xFFFFFFFF) indicates leaf
    child1::UInt32  # Primitive index for leaves, child index for interior
    parent::UInt32
end

const INVALID_NODE = 0xffffffff

"""Check if a node is a leaf node."""
@inline is_leaf(node::BVHNode2) = node.child0 == INVALID_NODE

"""Check if a node is an interior node."""
@inline is_interior(node::BVHNode2) = node.child0 != INVALID_NODE

"""
    InstanceDescriptor

Describes an instance of a bottom-level BVH in world space.

Fields:
- `blas_index`: Index into BLAS array
- `instance_id`: the instance's custom index, which `closest_hit` / `any_hit`
  return as their 5th value, its low 24 bits, as the hardware structures do
  (Vulkan's `gl_InstanceCustomIndexEXT` is 24 bits wide). Hikari uses it as a
  `medium_interface_idx` override, `0` meaning "inherit from the triangle's
  per-face metadata", so N instances of one BLAS can have distinct materials /
  media / emission without duplicating the BLAS geometry.
- `transform`: Local-to-world transform (Vulkan row-major 3×4, `Mat3x4f`)
- `inv_transform`: World-to-local transform (Vulkan row-major 3×4, `Mat3x4f`)
- `flags`: Instance flags. `INSTANCE_HIDDEN` keeps the instance out of every
  ray's way (`set_visible!`); `INSTANCE_NON_OPAQUE` makes
  [`transparent_hits`](@ref) record its hits instead of stopping at them
  (`opaque` at `push!`, `set_opaque!`); the other bits are reserved.
- `mask`: the instance's cull mask. A ray traced with mask `m` sees the instance
  only when `mask & m != 0`; see [`closest_hit`](@ref). Only the low 8 bits count,
  as on the hardware structures. The 5-argument constructor gives `0xff`, which
  every ray sees.
"""
struct InstanceDescriptor
    blas_index::UInt32
    instance_id::UInt32
    transform::Mat3x4f
    inv_transform::Mat3x4f
    flags::UInt32
    mask::UInt32
end

InstanceDescriptor(blas_index, instance_id, transform, inv_transform, flags) =
    InstanceDescriptor(blas_index, instance_id, transform, inv_transform, flags, 0xff)

# Mat4f convenience: `convert(Mat3x4f, ::Mat4f)` fails (different SMatrix
# shape), so an explicit outer constructor lets callers pass the natural
# homogeneous 4×4 form. Mirrors push!(tlas, mesh, ::Mat4f).
InstanceDescriptor(blas_index, instance_id, transform::Mat4f, inv_transform::Mat4f, flags, mask = 0xff) =
    InstanceDescriptor(blas_index, instance_id, mat4_to_mat3x4(transform), mat4_to_mat3x4(inv_transform), flags, mask)

"""
    InstanceRecord(transform, id, mask)

One instance of a geometry in a top-level structure, in the form a kernel
writes it: the array [`instance_buffer`](@ref) returns holds these, and
[`refit!`](@ref) is what makes the structure take what was written. The same
on `Raycore.TLAS` and on the hardware structures.

- `transform`: object to world, a `Mat3x4f` (a `Mat4f` is converted).
- `id`: the instance's custom index, which `closest_hit` and `any_hit` return as
  their fifth value. The low 24 bits count (Vulkan's `instanceCustomIndex` is 24
  bits wide).
- `mask`: the cull mask; a ray traced with mask `m` sees the instance only when
  `mask & m != 0`. The low 8 bits count.

The same type on every backend. Which geometry a record instances is not in it:
every record of a batch instances the geometry the batch was pushed with, and
the structure writes its own descriptor from that (an
[`InstanceDescriptor`](@ref) on `Raycore.TLAS`, a device address on Vulkan, an
index on Metal).
"""
struct InstanceRecord
    transform::Mat3x4f
    id::UInt32
    mask::UInt32
end

InstanceRecord(transform::Mat4f, id, mask) = InstanceRecord(mat4_to_mat3x4(transform), id, mask)

# The instance `r` describes. No ray sees one whose transform has no inverse (scale zero,
# or flat): there is no object space to trace in, and its inverse is Inf and NaN.
@inline function InstanceDescriptor(blas_index, r::InstanceRecord, flags)
    invertible = abs(det(r.transform[SOneTo(3), SOneTo(3)])) >= floatmin(Float32)
    return InstanceDescriptor(blas_index, r.id, r.transform, mat3x4_inverse(r.transform), flags,
                              ifelse(invertible, r.mask, UInt32(0)))
end

"""
    BLAS{NodeArray, TriArray}

Bottom-Level Acceleration Structure - BVH over triangle geometry.

Type parameters allow CPU (Vector) or GPU (CuArray, ROCArray) storage.
"""
struct BLAS{
    NodeArray <: AbstractVector{BVHNode2},
    TriArray <: AbstractVector{<:Triangle}
}
    nodes::NodeArray
    primitives::TriArray
    root_aabb::Bounds3
end

"""
    BLASDescriptor

Lightweight descriptor for a BLAS in flat-array layout.
Instead of storing device pointers to per-BLAS arrays (which fail on Metal when
stored in GPU buffers), this stores offsets into concatenated flat arrays.

Fields:
- `nodes_offset`: 0-based offset into the flat all_blas_nodes array
- `primitives_offset`: 0-based offset into the flat all_blas_prims array
- `root_aabb`: Bounding box of the BLAS in local space
"""
struct BLASDescriptor
    nodes_offset::UInt32
    primitives_offset::UInt32
    root_aabb::Bounds3
end

# ==============================================================================
# StaticTLAS - Immutable structure for kernel traversal
# ==============================================================================

"""
    StaticTLAS{NodeArray, InstArray, BLASNodeArray, BLASPrimArray, DescArray}

Immutable Top-Level Acceleration Structure for GPU kernel traversal.
This is what `Adapt.adapt_structure` returns from a TLAS.

Uses flat arrays with offset-based indexing instead of per-BLAS pointer arrays.
This avoids the Metal issue where device pointers stored in GPU buffers cannot
be reliably dereferenced by kernels.

The struct is immutable and contains only the arrays needed for ray traversal.
No management state (dictionaries, free lists, etc.) - those stay on CPU in TLAS.
"""
struct StaticTLAS{
    NodeArray <: AbstractVector{BVHNode2},
    InstArray <: AbstractVector{InstanceDescriptor},
    BLASNodeArray <: AbstractVector{BVHNode2},
    BLASPrimArray <: AbstractVector{<:Triangle},
    DescArray <: AbstractVector{BLASDescriptor}
} <: AbstractAdaptedAccel
    nodes::NodeArray
    instances::InstArray
    all_blas_nodes::BLASNodeArray
    all_blas_prims::BLASPrimArray
    blas_descriptors::DescArray
    root_aabb::Bounds3
end

# ==============================================================================
# TLAS - Mutable structure with backend arrays + CPU management
# ==============================================================================

"""
    TLASHandle

Stable handle for referencing instances in a TLAS.
Simple unique ID for O(1) lookup in handle_to_range dictionary.
"""
struct TLASHandle
    id::UInt32
end

# Sentinel for invalid handle
const INVALID_HANDLE = TLASHandle(UInt32(0))

"""
    BLASArrays

Per-BLAS backing GPU arrays.  Field ownership transitively keeps the
`nodes` / `primitives` buffers alive while the TLAS holds them, so the
isbits device pointers stored in `blas_array` (and the flat arrays used
by StaticTLAS) remain valid.

`primitives` is left at the bare `AbstractVector` bound rather than
`AbstractVector{<:Triangle}` because differently-parameterized
`Triangle{TMetadata}` subtypes need to coexist across BLASes; the tighter
bound forces a UnionAll that doesn't help dispatch.
"""
struct BLASArrays
    nodes::AbstractVector{BVHNode2}
    primitives::AbstractVector
end

"""
    TLAS{Backend}

Mutable Top-Level Acceleration Structure with direct GPU arrays.

GPU-first design: instances are appended directly to GPU array using efficient
GPU append. CPU-side dictionary provides O(1) handle lookups.

# Adapted-form invariant (READ THIS)

`sync!(tlas)` is the single owner of the GPU-adapted form. It rebuilds as
efficiently as possible — in place via `resize!`/`copyto!` where the backing
buffer can be reused, freshly allocated only when a buffer grew — and stores
the result in `tlas.static_tlas`. `sync!` MAY reassign `tlas.static_tlas =
new_static_tlas` when a buffer was reallocated.

Every consumer that hands an accel to a raytracing kernel MUST go through
`tlas.static_tlas` or `Adapt.adapt(backend, tlas)` (which reads / refreshes
`tlas.static_tlas`) per dispatch. Those are cheap; `sync!` did the heavy
lifting. NEVER cache the `StaticTLAS` returned by `adapt` across mutations —
after a reshape-driven reallocation the cached snapshot holds a stale device
pointer.

The same contract applies to `HWTLAS` — see its docstring.

# Type Parameters
- `Backend`: KernelAbstractions backend (CPU(), LavaBackend(), CUDABackend(), etc.)

# Fields
- `backend`: KernelAbstractions backend for kernels
- `nodes`: BVH nodes array (on backend, grown in place on sync! where possible)
- `instances`: Instance descriptors array (GPU array, direct append)
- `blas_array`: BLAS objects array (GPU array with isbits pointers)
- `root_aabb`: World-space bounding box
- `handle_to_range`: Handle -> range in instances array (CPU-side)
- `deleted_handles`: Handles deleted but not yet compacted (CPU-side)
- `records`: Handle -> the batch's `InstanceRecord`s, a backend array a kernel
   may write ([`instance_buffer`](@ref)); [`refit!`](@ref) copies them into
   `instances`. Live handles only.
- `blas_storage`: Per-BLAS backing arrays; keeps GPU buffers alive for isbits pointers
- `static_tlas`: GPU-adapted form, owned by `sync!`. Consumers read this, do
   not cache it across mutations.
- `dirty`: Whether BVH topology needs rebuild
- `transforms_dirty`: Whether instance transforms changed and the TLAS needs refit
- `revision`: Monotonic counter bumped by every mutation that reshapes
   GPU-visible arrays. Intended purely as a diagnostic signal — consumers that
   go through `tlas.static_tlas` don't need to check it.

# Usage
```julia
tlas = TLAS(CPU())
h1 = push!(tlas, mesh)
h2 = push!(tlas, mesh, transforms)
update_transform!(tlas, h2, new_transform)
delete!(tlas, h1)
sync!(tlas)                    # Rebuild / refresh tlas.static_tlas
static = adapt(backend, tlas)  # Reads tlas.static_tlas — cheap, call per dispatch
```
"""
mutable struct TLAS{Backend} <: AbstractAccel
    backend::Backend

    # Backend arrays for kernel traversal (GPU from start).  Field types are
    # bounded by the abstract element type so `tlas.instances[i]` returns a
    # concrete `InstanceDescriptor` without boxing, while still allowing the
    # backing array to be reallocated to a different concrete container (e.g.
    # `Vector` ↔ `LavaArray`) across `sync!`.  The container itself stays
    # abstract because `KA.allocate` returns backend-specific types we don't
    # want to fix at struct definition.
    nodes::AbstractVector{BVHNode2}             # rebuilt on sync!
    instances::AbstractVector{InstanceDescriptor}  # direct GPU append
    # `blas_array` is a backend array of isbits `BLAS{NodeArr,TriArr}`.  Element
    # type varies by mesh metadata, so no tighter bound; `nothing` until the
    # first `push!` because the concrete BLAS type isn't known at construction.
    blas_array::Union{Nothing, AbstractVector}
    # World-space AABBs indexed after the triangle instances in the top-level tree.
    procedural_boxes::Union{Nothing, AbstractVector{Bounds3}}

    root_aabb::Bounds3

    # CPU-side management (dictionaries must stay on CPU for O(1) lookup)
    handle_to_range::Dict{TLASHandle, UnitRange{Int}}
    deleted_handles::Set{TLASHandle}

    # The instances as a kernel writes them, one backend array per batch, in the
    # order of the batch's range in `instances`. Every host update writes both;
    # `refit!` copies these into `instances`, which is how what a kernel wrote
    # reaches the traversal. A deleted handle's array leaves with the handle.
    records::Dict{TLASHandle, AbstractVector{InstanceRecord}}

    # Per-BLAS backing arrays.  Structural composition: the TLAS owning
    # `blas_storage` transitively pins every BLAS's `nodes` / `primitives`
    # buffer, so the isbits pointers stored in `blas_array` stay valid as
    # long as the TLAS does.
    blas_storage::Vector{BLASArrays}

    # Flat BLAS arrays for StaticTLAS traversal (built during sync!, kept alive for isbits pointers).
    # `nothing` before the first `build_flat_blas_arrays!`.
    _flat_blas_nodes::Union{Nothing, AbstractVector{BVHNode2}}
    _flat_blas_prims::Union{Nothing, AbstractVector}        # see blas_array note
    _flat_blas_descs::Union{Nothing, AbstractVector{BLASDescriptor}}

    # GPU-adapted form, owned by sync!. Consumers read this via `tlas.static_tlas`
    # or `Adapt.adapt(backend, tlas)` per dispatch — do NOT cache across
    # mutations. See the TLAS docstring for the full invariant.
    # `nothing` until the first sync!.
    static_tlas::Union{Nothing, StaticTLAS}

    # Whether BVH topology needs rebuild (geometry added/removed)
    dirty::Bool

    # Whether instance transforms changed and the TLAS needs refit (leaf AABB update)
    transforms_dirty::Bool

    # Counters
    next_handle_id::UInt32

    # The primitive type an EMPTY structure is typed over. With BLASes the
    # type comes from the first one; without any there is nothing to read it
    # from, and a guess makes the empty scene's kernel a DIFFERENT kernel from
    # the populated one, over a primitive whose metadata the caller's code was
    # never written for. Hikari's `resolve_mi_idx` reads
    # `metadata.medium_interface_idx`, which a bare `UInt32` does not have, so
    # an empty scene compiled a guaranteed field error, and Metal refuses to
    # compile a throw it cannot report. The caller knows what it will push;
    # this is where it says so. `HWTLAS{Tri}` is told the same thing through its
    # type parameter.
    empty_primtype::Type
end

# Note: get_isbits_ptr is defined in multitypeset.jl and reused here

# ------------------------------------------------------------------------------
# TLAS Constructor and Core Operations
# ------------------------------------------------------------------------------

"""
    TLAS(backend; primtype = Triangle{UInt32}) -> TLAS

Create an empty TLAS for the given backend.
Use `push!` to add geometries/instances, then `sync!` to rebuild the BVH.
`Adapt.adapt_structure` returns a StaticTLAS for kernel traversal.

`primtype` is the primitive type the structure holds while it holds nothing:
pass the `Triangle{Meta}` your pushes will carry, so an empty scene and a
populated one compile to the same kernel.

# Example
```julia
tlas = TLAS(OpenCLBackend())
h1 = push!(tlas, geometry)
h2 = push!(tlas, Instance(geometry, transforms))
sync!(tlas)  # Rebuild BVH on backend
static = adapt(backend, tlas)  # StaticTLAS with isbits pointers for kernels
```
"""
function TLAS(backend; primtype::Type = Triangle{UInt32})
    # GPU-first design: all arrays on backend from the start
    tlas = TLAS(
        backend,
        KA.allocate(backend, BVHNode2, 0),           # nodes (empty, rebuilt on sync!)
        KA.allocate(backend, InstanceDescriptor, 0), # instances (direct GPU append)
        allocate_empty_blas_array(backend),         # blas_array (GPU array of isbits BLASes)
        nothing,                                     # procedural_boxes
        Bounds3(),                                   # root_aabb
        Dict{TLASHandle, UnitRange{Int}}(),         # handle_to_range
        Set{TLASHandle}(),                          # deleted_handles
        Dict{TLASHandle, AbstractVector{InstanceRecord}}(),  # records
        BLASArrays[],                                # blas_storage
        nothing,                                     # _flat_blas_nodes
        nothing,                                     # _flat_blas_prims
        nothing,                                     # _flat_blas_descs
        nothing,                                     # static_tlas (owned by sync!)
        true,                                        # dirty (topology)
        false,                                       # transforms_dirty
        UInt32(1),                                   # next_handle_id
        primtype,                                    # empty_primtype
    )

    # Register finalizer to free GPU memory when TLAS is garbage collected
    finalizer(free!, tlas)

    return tlas
end

"""
    free!(x)

Trigger the registered finalizer on `x` to release GPU memory.
Safe to call on any object — no-op if no finalizer is registered.
"""
free!(x) = (finalize(x); nothing)

"""
    free!(tlas::TLAS)

Release all GPU memory held by `tlas`.  Does **not** synchronize.

**Precondition (caller's responsibility):** the GPU must be idle for
`tlas.backend` before this is called — either because the caller just
returned from `sync!(tlas)` / `Hikari.sync!(scene)`, from a
`colorbuffer` that issued its own `device_wait_idle`, or because the
caller has otherwise issued `KA.synchronize(tlas.backend)`.

Calling `free!` while dispatches are still in flight through a `LavaArray`
/ `VkAccelerationStructureKHR` BDA captured in an arg buffer is a
use-after-free.
"""
function free!(tlas::TLAS)
    finalize(tlas.nodes)
    finalize(tlas.instances)
    foreach(finalize, values(tlas.records))
    empty!(tlas.records)
    finalize(tlas.blas_array)
    tlas.procedural_boxes = nothing
    for ba in tlas.blas_storage
        finalize(ba.nodes)
        finalize(ba.primitives)
    end
    empty!(tlas.blas_storage)
    tlas._flat_blas_nodes !== nothing && finalize(tlas._flat_blas_nodes)
    tlas._flat_blas_prims !== nothing && finalize(tlas._flat_blas_prims)
    tlas._flat_blas_descs !== nothing && finalize(tlas._flat_blas_descs)
    tlas._flat_blas_nodes = nothing
    tlas._flat_blas_prims = nothing
    tlas._flat_blas_descs = nothing
    return nothing
end

"""Helper to create initial empty BLAS array placeholder."""
function allocate_empty_blas_array(_backend)
    # Return nothing - the array will be created on first push with the correct type
    return nothing
end

"""Get the isbits pointer type for a given element type and backend."""
function get_isbits_ptr_type(backend::KA.CPU, ::Type{T}) where T
    return Vector{T}  # On CPU, Vector is already isbits-compatible for our purposes
end

function get_isbits_ptr_type(backend, ::Type{T}) where T
    # For GPU backends, use argconvert to get the isbits device pointer type
    arr = KA.allocate(backend, T, 1)
    isbits_ptr = get_isbits_ptr(backend, arr)
    return typeof(isbits_ptr)
end

"""
Convert a BLAS with backend arrays to an isbits BLAS with device pointers.

Appends a `BLASArrays(nodes, primitives)` to `blas_storage` so the backing
buffers outlive every isbits pointer that references them.

Note: The isbits BLAS is only used by management kernels that read root_aabb
(inline data). For traversal, StaticTLAS uses flat arrays with offset-based
indexing instead (see BLASDescriptor).
"""
function to_isbits_blas(backend, blas::BLAS, blas_storage::Vector{BLASArrays})
    push!(blas_storage, BLASArrays(blas.nodes, blas.primitives))

    return isbits_blas(backend, blas)
end

"""`blas` with its arrays as isbits device pointers, the form `blas_array` holds."""
isbits_blas(backend, blas::BLAS) =
    BLAS(get_isbits_ptr(backend, blas.nodes), get_isbits_ptr(backend, blas.primitives), blas.root_aabb)

"""
Append a single isbits BLAS to blas_array using GPU-friendly append!.
Returns the (possibly new) blas_array.
"""
function append_blas!(backend, blas_array, isbits_blas)
    # Create a single-element array on CPU with the isbits BLAS, then adapt to backend
    single_arr = [isbits_blas]
    backend_arr = Adapt.adapt(backend, single_arr)

    if blas_array === nothing
        # First BLAS - create the array with correct type
        return backend_arr
    else
        # Append to existing array
        append!(blas_array, backend_arr)
        return blas_array
    end
end

"""
    flatten_blas(blases, bounds) -> (nodes, primitives, descriptors)

The nodes and the primitives of `blases`, each concatenated into one array like the
first BLAS's, and per BLAS a descriptor of its offsets into them and its box `bounds[i]`.
"""
function flatten_blas(blases, bounds)
    descriptors = Vector{BLASDescriptor}(undef, length(blases))
    total_nodes = 0
    total_prims = 0
    for (i, b) in enumerate(blases)
        descriptors[i] = BLASDescriptor(UInt32(total_nodes), UInt32(total_prims), bounds[i])
        total_nodes += length(b.nodes)
        total_prims += length(b.primitives)
    end
    all_nodes = similar(first(blases).nodes, total_nodes)
    all_prims = similar(first(blases).primitives, total_prims)
    nodes_pos = 1
    prims_pos = 1
    for b in blases
        copyto!(all_nodes, nodes_pos, b.nodes, 1, length(b.nodes))
        nodes_pos += length(b.nodes)
        copyto!(all_prims, prims_pos, b.primitives, 1, length(b.primitives))
        prims_pos += length(b.primitives)
    end
    return all_nodes, all_prims, descriptors
end

"""
    build_flat_blas_arrays!(tlas::TLAS)

Build concatenated flat arrays from individual BLAS GPU arrays and store them
in `tlas._flat_blas_nodes`, `tlas._flat_blas_prims`, `tlas._flat_blas_descs`.

This avoids storing device pointers in GPU buffers (which fails on Metal).
Instead, traversal kernels use BLASDescriptor offsets to index into the flat arrays.

The flat arrays are MtlVector/CuVector etc., kept alive by the TLAS.
During adapt, they are converted to isbits device pointers for kernels.
"""
function build_flat_blas_arrays!(tlas::TLAS)
    n_blas = length(tlas.blas_storage)
    backend = tlas.backend

    if n_blas == 0
        tlas._flat_blas_nodes = nothing
        tlas._flat_blas_prims = nothing
        tlas._flat_blas_descs = nothing
        return
    end

    # The root boxes from `blas_array` (inline data, right even on Metal).
    all_nodes, all_prims, descriptors = flatten_blas(tlas.blas_storage, [b.root_aabb for b in Array(tlas.blas_array)])

    # Store on TLAS to keep alive (prevents GC of backing GPU buffers)
    tlas._flat_blas_nodes = all_nodes
    tlas._flat_blas_prims = all_prims
    tlas._flat_blas_descs = Adapt.adapt(backend, descriptors)
end

"""
    is_valid(tlas::TLAS, handle::TLASHandle) -> Bool

Check if a handle is still valid (not deleted). O(1) operation.
"""
function is_valid(tlas::TLAS, handle::TLASHandle)::Bool
    haskey(tlas.handle_to_range, handle) && !(handle in tlas.deleted_handles)
end

"""
    n_instances(tlas::TLAS, handle::TLASHandle) -> Int

Get the number of instances referenced by a handle.
"""
function n_instances(tlas::TLAS, handle::TLASHandle)::Int
    haskey(tlas.handle_to_range, handle) || return 0
    handle in tlas.deleted_handles && return 0
    return length(tlas.handle_to_range[handle])
end

"""
    n_total_instances(tlas::TLAS) -> Int

Get the total number of active instances in the TLAS.
"""
n_total_instances(tlas::TLAS) = length(tlas.instances)

# ------------------------------------------------------------------------------
# TLAS: push! operations - Direct GPU append
# ------------------------------------------------------------------------------

"""
    build_triangle(vertices, normals, uvs, indices, face_idx, metadata)

Build a Triangle from decomposed mesh arrays at the given face index.
"""
function build_triangle(vertices, normals, uvs, indices, face_idx, metadata)
    f_idx = 1 + (3 * (face_idx - 1))
    vs = @SVector [vertices[indices[f_idx + i]] for i in 0:2]
    ns = @SVector [normals[indices[f_idx + i]] for i in 0:2]
    ts = @SVector [Vec3f(NaN) for _ in 1:3]
    uv = if !isempty(uvs)
        @SVector [uvs[indices[f_idx + i]] for i in 0:2]
    else
        SVector(Point2f(0), Point2f(1, 0), Point2f(1, 1))
    end
    Triangle(vs, ns, ts, uv, metadata)
end

"""
    is_degenerate_face(vertices, indices, face_idx)

Check if a triangle face is degenerate (zero area) without constructing a full Triangle.
"""
function is_degenerate_face(vertices, indices, face_idx)
    f_idx = 1 + (3 * (face_idx - 1))
    vs = @SVector [vertices[indices[f_idx + i]] for i in 0:2]
    is_degenerate(vs)
end

"""
    meshtriangles(mesh) -> Vector{<:Triangle}
    meshtriangles(Tri, mesh) -> Vector{Tri}

The nondegenerate triangles of `mesh` in face order, each carrying its face's
`face_meta`, or its face index when the mesh has none: dropping a degenerate face
does not renumber the others.
"""
function meshtriangles(mesh::GeometryBasics.Mesh)
    nmesh = GeometryBasics.expand_faceviews(mesh)
    fs = decompose(TriangleFace{UInt32}, nmesh)
    verts = decompose(Point3f, nmesh)
    norms = Normal3f.(decompose_normals(nmesh))
    uvs_raw = GeometryBasics.decompose_uv(nmesh)
    uvs = isnothing(uvs_raw) ? Point2f[] : Point2f.(uvs_raw)
    indices = collect(reinterpret(UInt32, fs))
    has_meta = hasproperty(nmesh, :face_meta)
    # After `expand_faceviews` the face metadata is per vertex, the same on a face's three.
    triangles = [build_triangle(verts, norms, uvs, indices, i, has_meta ? nmesh.face_meta[indices[3*(i-1)+1]] : UInt32(i))
                 for i in eachindex(fs) if !is_degenerate_face(verts, indices, i)]
    isempty(triangles) && error("Geometry has no valid triangles")
    return triangles
end
meshtriangles(::Type{Tri}, mesh::GeometryBasics.Mesh) where {Tri} = convert(Vector{Tri}, meshtriangles(mesh))

"""Internal: decompose a GB.Mesh, build a BLAS, append it to the TLAS, and
return the new BLAS's 1-based index.  Shared by every `push!` variant."""
function build_and_append_blas!(tlas::TLAS, mesh::GeometryBasics.Mesh)
    backend_triangles = Adapt.adapt(tlas.backend, meshtriangles(mesh))
    blas = build_blas(backend_triangles)
    device_blas = to_isbits_blas(tlas.backend, blas, tlas.blas_storage)
    tlas.blas_array = append_blas!(tlas.backend, tlas.blas_array, device_blas)
    return UInt32(length(tlas.blas_array))
end

"""Internal: append the instances of geometry `blas_idx` that `records` describe to
`tlas.instances`, register a handle for the appended range, give it the records
([`instance_buffer`](@ref)), and return it."""
function append_instances_with_handle!(tlas::TLAS, blas_idx, records::Vector{InstanceRecord}, opaque::Bool)
    start_idx = length(tlas.instances) + 1
    descriptors = [InstanceDescriptor(blas_idx, r, opacityflags(opaque)) for r in records]
    append!(tlas.instances, Adapt.adapt(tlas.backend, descriptors))
    end_idx = length(tlas.instances)

    handle = TLASHandle(tlas.next_handle_id)
    tlas.next_handle_id += UInt32(1)
    tlas.handle_to_range[handle] = start_idx:end_idx
    tlas.records[handle] = Adapt.adapt(tlas.backend, records)
    tlas.dirty = true
    return handle
end

"""
    push!(tlas::TLAS, mesh::GeometryBasics.Mesh, transform::Mat4f=Mat4f(I);
          instance_id::UInt32=UInt32(0), instance_mask::UInt8=0xff, opaque=true) -> TLASHandle

Add a GeometryBasics.Mesh to the TLAS. Per-face metadata is read from the mesh's
`face_meta` attribute (if present). If no `face_meta` attribute exists, each
triangle gets `UInt32(face_idx)` as metadata.

`instance_id` is forwarded to the `InstanceDescriptor`.  It defaults to `0`
(inherit from triangle metadata); pass a nonzero value to override the
per-triangle interface — see `InstanceDescriptor` for semantics.

`instance_mask` is the instance's cull mask: a ray traced with mask `m` sees it
only when `instance_mask & m != 0` (see [`closest_hit`](@ref)). The same keyword,
with the same meaning, as a hardware structure's `push!`.

`opaque = false` makes [`transparent_hits`](@ref) record the mesh's hits rather
than stop at them; see [`set_opaque!`](@ref).

Returns a stable handle for later reference.
"""
function Base.push!(tlas::TLAS, mesh::GeometryBasics.Mesh, transform::Mat4f=Mat4f(I);
                    instance_id::UInt32=UInt32(0), instance_mask::UInt8=UInt8(0xff), opaque::Bool=true)
    blas_idx = build_and_append_blas!(tlas, mesh)
    records = [InstanceRecord(transform, instance_id, instance_mask)]
    return append_instances_with_handle!(tlas, blas_idx, records, opaque)
end

"""
    push!(tlas::TLAS, mesh::GeometryBasics.Mesh, transforms::AbstractVector{Mat4f};
          instance_ids = nothing, instance_mask::UInt8 = 0xff, opaque = true) -> TLASHandle

Add a GeometryBasics.Mesh to the TLAS with multiple transforms (instancing).
Builds BLAS once, creates `length(transforms)` InstanceDescriptors.

`instance_ids` (if given) must match `length(transforms)` and supplies the
per-instance interface override.  When `nothing`, every instance gets `0`
(inherit from triangle metadata). Every instance gets `instance_mask` and `opaque`.

Returns a stable handle for later reference.
"""
function Base.push!(tlas::TLAS, mesh::GeometryBasics.Mesh, transforms::AbstractVector{Mat4f};
                    instance_ids::Union{Nothing, AbstractVector{<:Integer}}=nothing,
                    instance_mask::UInt8=UInt8(0xff), opaque::Bool=true)
    records = instancerecords(transforms, instance_ids, instance_mask)
    blas_idx = build_and_append_blas!(tlas, mesh)
    return append_instances_with_handle!(tlas, blas_idx, records, opaque)
end

"""
    instancerecords(transforms, ids, mask) -> Vector{InstanceRecord}

The records a `push!` of a batch of `transforms` (`Mat4f`s) makes, with custom
indices `ids` (`nothing` for all zero) and one `mask`. An `ArgumentError` when
`ids` does not have one entry per transform, before any geometry is built.
"""
function instancerecords(transforms::AbstractVector, ids::Union{Nothing,AbstractVector{<:Integer}}, mask::UInt8)
    ids === nothing || length(ids) == length(transforms) || throw(ArgumentError(
        "instance_ids length $(length(ids)) != transforms length $(length(transforms))"))
    return [InstanceRecord(mat4_to_mat3x4(m), ids === nothing ? UInt32(0) : UInt32(ids[i]), mask)
            for (i, m) in enumerate(transforms)]
end

# ------------------------------------------------------------------------------
# TLAS: delete! operation
# ------------------------------------------------------------------------------

"""
    delete!(tlas::TLAS, handle::TLASHandle) -> Bool

Remove all instances referenced by the handle. Returns true if successful.
The handle becomes invalid after deletion.

Note: The instances array is compacted during sync!, not immediately.
"""
function Base.delete!(tlas::TLAS, handle::TLASHandle)::Bool
    haskey(tlas.handle_to_range, handle) || return false
    handle in tlas.deleted_handles && return false

    # Mark as deleted (will be compacted on sync!). Its records go now: the
    # handle names no batch any more, for `instance_buffer` and `refit!` alike.
    push!(tlas.deleted_handles, handle)
    delete!(tlas.records, handle)
    tlas.dirty = true

    return true
end

# ------------------------------------------------------------------------------
# TLAS: get_instance - retrieve instance data
# ------------------------------------------------------------------------------

"""
    get_instance(tlas::TLAS, handle::TLASHandle) -> InstanceDescriptor
    get_instance(tlas::TLAS, handle::TLASHandle, instance_idx::Integer) -> InstanceDescriptor

Retrieve the InstanceDescriptor for a handle. If the handle has multiple instances
(created with multiple transforms), use `instance_idx` to specify which one (1-based).

Note: Reads from GPU array, may involve a device-to-host copy.
"""
function get_instance(tlas::TLAS, handle::TLASHandle, instance_idx::Integer=1)
    range = requirerange(tlas, handle, "get_instance")
    1 <= instance_idx <= length(range) || throw(ArgumentError("get_instance: instance $instance_idx out of range 1:$(length(range))"))

    idx = first(range) + instance_idx - 1
    # Copy single element from GPU to CPU
    return Array(tlas.instances[idx:idx])[1]
end

"""
    get_instances(tlas::TLAS, handle::TLASHandle) -> Vector{InstanceDescriptor}

Retrieve all InstanceDescriptors for a handle (for handles with multiple transforms).

Note: Reads from GPU array, involves a device-to-host copy.
"""
function get_instances(tlas::TLAS, handle::TLASHandle)
    range = requirerange(tlas, handle, "get_instances")
    # Copy range from GPU to CPU
    return Array(tlas.instances[range])
end

# ------------------------------------------------------------------------------
# TLAS: update_transform! operations - Direct GPU updates
# ------------------------------------------------------------------------------

"""
    update_transform!(tlas::TLAS, handle::TLASHandle, transform)

Set every instance of `handle` to `transform`, directly on the device. One
transform per instance is [`update_transforms!`](@ref). The hardware structures
(`Mantle.HWTLAS`) mean the same, and RayMakie moves a mesh, a batch of one, this
way on either.

`transform` may be a `Mat4f` (homogeneous 4×4) or the canonical Vulkan
row-major 3×4 (`Mat3x4f`); the `Mat4f` form is converted internally via
`mat4_to_mat3x4`. After calling this, use `refit_tlas!` to update the
BVH AABBs.
"""
function update_transform!(accel::AbstractAccel, handle::TLASHandle, transform::Mat3x4f)
    return update_transforms!(accel, handle, fill(transform, instancecount(accel, handle)))
end
update_transform!(accel::AbstractAccel, handle::TLASHandle, transform::Mat4f) =
    update_transform!(accel, handle, mat4_to_mat3x4(transform))

"""
    instancecount(accel, handle) -> Int

How many instances `handle` names in `accel`; an `ArgumentError` for a handle it
does not know or has deleted.
"""
instancecount(tlas::TLAS, handle::TLASHandle) = length(requirerange(tlas, handle, "instancecount"))

"""The positions in `tlas.instances` of the instances of `handle`; an `ArgumentError` naming `operation` for a handle it does not know or has deleted."""
function requirerange(tlas::TLAS, handle::TLASHandle, operation)
    (haskey(tlas.handle_to_range, handle) && !(handle in tlas.deleted_handles)) ||
        throw(ArgumentError("$operation: unknown or deleted handle $handle"))
    return tlas.handle_to_range[handle]
end

"""The `InstanceDescriptor.flags` bit of an instance no ray hits."""
const INSTANCE_HIDDEN = UInt32(1)

"""The `InstanceDescriptor.flags` bit of an instance whose hits [`transparent_hits`](@ref) records."""
const INSTANCE_NON_OPAQUE = UInt32(2)

@inline is_hidden(inst::InstanceDescriptor) = inst.flags & INSTANCE_HIDDEN != UInt32(0)
@inline is_opaque(inst::InstanceDescriptor) = inst.flags & INSTANCE_NON_OPAQUE == UInt32(0)
opacityflags(opaque::Bool) = opaque ? UInt32(0) : INSTANCE_NON_OPAQUE

# Whether a ray traced with cull mask `mask` enters `inst`: not hidden, and the
# two masks share a bit. `% UInt32` rather than `UInt32(...)`: the checked
# conversion has an error path, and this runs inside every traversal kernel.
@inline sees(inst::InstanceDescriptor, mask) =
    !is_hidden(inst) && (inst.mask & (mask % UInt32) & 0xff) != UInt32(0)

# The custom index a hit reports: the low 24 bits, all a hardware instance
# record holds (Vulkan's `instanceCustomIndex`, Metal's `userID` as written).
@inline custom_index(inst::InstanceDescriptor) = inst.instance_id & 0x00ffffff

"""
    set_visible!(accel, handle::TLASHandle, visible::Bool) -> Bool

Show or hide every instance of `handle`. A hidden instance stays in the
structure, with its geometry, its index and its transform; no ray hits it.
Showing it again costs no rebuild of its geometry. Returns `false` for a handle
that names nothing.
"""
set_visible!(tlas::TLAS, handle::TLASHandle, visible::Bool) =
    setflag!(tlas, handle, INSTANCE_HIDDEN, !visible)

"""
    set_opaque!(accel, handle::TLASHandle, opaque::Bool) -> Bool

Whether [`transparent_hits`](@ref) stops at the instances of `handle` (`true`, the
default at `push!`) or records their hits and goes on. Closest and any hits treat
every instance as opaque either way. Returns `false` for a handle that names
nothing.
"""
function set_opaque! end

set_opaque!(tlas::TLAS, handle::TLASHandle, opaque::Bool) =
    setflag!(tlas, handle, INSTANCE_NON_OPAQUE, !opaque)

# Set or clear `bit` in the flags of every instance of `handle`, in place: the
# traversal reads the flags from the instances, so nothing is rebuilt.
function setflag!(tlas::TLAS, handle::TLASHandle, bit::UInt32, on::Bool)
    haskey(tlas.handle_to_range, handle) || return false
    handle in tlas.deleted_handles && return false
    @allowscalar for i in tlas.handle_to_range[handle]
        inst = tlas.instances[i]
        flags = on ? inst.flags | bit : inst.flags & ~bit
        tlas.instances[i] = InstanceDescriptor(inst.blas_index, inst.instance_id,
                                               inst.transform, inst.inv_transform, flags, inst.mask)
    end
    return true
end

"""
    update_transforms!(tlas::TLAS, handle::TLASHandle, transforms)

Update all instances' transforms in a group directly on GPU, in the instances
and in the batch's records ([`instance_buffer`](@ref)) alike, keeping each
instance's id and mask. Length must match the number of instances in the handle.

Transforms may be `Mat4f` or the canonical Vulkan row-major 3×4
(`Mat3x4f`); `Mat4f` arrays are converted element-wise via
`mat4_to_mat3x4`. The array can be CPU or GPU — it'll be adapted to the
TLAS backend. The next `sync!` refits the BVH over them.
"""
function update_transforms!(tlas::TLAS, handle::TLASHandle, transforms::AbstractVector{Mat3x4f})
    range = requirerange(tlas, handle, "update_transforms!")
    length(transforms) == length(range) || throw(ArgumentError(
        "update_transforms!: $(length(transforms)) transforms for a batch of $(length(range)) instances"))

    backend = tlas.backend
    kernel! = update_instance_transforms_offset_kernel!(backend)
    kernel!(tlas.instances, tlas.records[handle], Adapt.adapt(backend, transforms),
            Int32(length(range)), Int32(first(range)); ndrange = length(range))
    KA.synchronize(backend)
    tlas.transforms_dirty = true
    return nothing
end

update_transforms!(tlas::TLAS, handle::TLASHandle, transforms::AbstractVector{Mat4f}) =
    update_transforms!(tlas, handle, map(mat4_to_mat3x4, transforms))

# ------------------------------------------------------------------------------
# TLAS: update! for geometry replacement
# ------------------------------------------------------------------------------

"""
    update!(tlas::TLAS, handle::TLASHandle, new_geometry)

Replace the geometry (BLAS) for a handle. All instances sharing this BLAS get updated.
"""
function update!(tlas::TLAS, handle::TLASHandle, new_geometry)
    range = requirerange(tlas, handle, "update!")
    isempty(range) && throw(ArgumentError("update!: handle $handle has no instances"))

    # Get blas_index from first instance (read from GPU)
    first_desc = Array(tlas.instances[first(range):first(range)])[1]
    blas_idx = Int(first_desc.blas_index)

    backend_triangles = Adapt.adapt(tlas.backend, meshtriangles(new_geometry))
    new_blas = build_blas(backend_triangles)

    # Swap in the new backing arrays; the old BLASArrays entry is replaced
    # atomically so the isbits pointers in `blas_array` are never left
    # dangling mid-update.
    tlas.blas_storage[blas_idx] = BLASArrays(new_blas.nodes, new_blas.primitives)

    tlas.blas_array[blas_idx] = isbits_blas(tlas.backend, new_blas)

    tlas.dirty = true
    return nothing
end

# ------------------------------------------------------------------------------
# TLAS: sync! - Rebuild BVH from GPU instances array
# ------------------------------------------------------------------------------

"""
    sync!(tlas::TLAS) -> TLAS

Rebuild the BVH structure if dirty, then **wait for the GPU to finish**
all work currently queued on `tlas.backend` (via `KA.synchronize`).
No-op if already up-to-date AND no work is pending.

`sync!` is the single owner of `tlas.static_tlas`. It rebuilds in place
(`resize!`/`copyto!` on the same backing buffer) wherever possible so that a
`StaticTLAS` returned by an earlier `Adapt.adapt(backend, tlas)` still sees
the new geometry, and reallocates + reassigns `tlas.static_tlas` when a
buffer needed to grow.

After `sync!(tlas)` returns:
- The TLAS reflects all prior `push!`/`delete!` calls.
- `tlas.static_tlas` is the fresh adapted form.
- The GPU is idle for `tlas.backend`.
- Any resource that is no longer reachable through the (new) accel is
  safe to release synchronously: its `VkAccelerationStructureKHR` /
  BDA captures in in-flight work have drained.

Invariants for callers:
- `update!` / `push!` / `delete!` on the TLAS do NOT wait and do NOT
  perform cleanup; they mark state dirty and return immediately. Call
  `sync!` to establish a safe boundary before freeing transitively-
  owned resources.
- Consumers of the adapted form read `tlas.static_tlas` (or call
  `Adapt.adapt(backend, tlas)`) per dispatch. They MUST NOT cache the
  returned `StaticTLAS` across mutations — after a reshape-driven reassign
  the cached snapshot holds a stale device pointer.
"""
function sync!(tlas::TLAS)
    # True no-op when nothing changed and static_tlas is already built.
    # adapt(backend, tlas) calls this per dispatch — the fast path MUST be
    # allocation-free and must not issue a GPU synchronize.
    if !tlas.dirty && !tlas.transforms_dirty && tlas.static_tlas !== nothing
        return tlas
    end

    if tlas.dirty
        rebuild_bvh!(tlas)
        tlas.transforms_dirty = false
        rebuild_static_tlas!(tlas)
    elseif tlas.transforms_dirty
        refit_tlas!(tlas)
        # refit updates AABBs in tlas.nodes in place — if static_tlas wraps the
        # same backing buffer (normal case) it sees the new AABBs. If the field
        # was never built yet, build it now.
        tlas.static_tlas === nothing && rebuild_static_tlas!(tlas)
    else
        # Freshly-built TLAS, no mutations yet — still need a valid static_tlas
        # so `adapt(backend, tlas)` returns something usable.
        rebuild_static_tlas!(tlas)
    end
    # Only synchronize when we actually touched the GPU. This keeps sync! cheap
    # on the clean path (above), so callers can invoke it liberally.
    KA.synchronize(tlas.backend)
    return tlas
end

"""
    refit!(tlas::TLAS) -> TLAS

Take every batch's instance records as they are now, wherever they were written
from — `update_transform!`, or a kernel writing [`instance_buffer`](@ref) — into
the instances (transform, its inverse, id and mask; each instance keeps its
geometry and its visibility), and refit the BVH over them; a structure whose
topology changed is rebuilt instead. See [`refit!`](@ref) for the contract every
acceleration structure shares.
"""
function refit!(tlas::TLAS)
    backend = tlas.backend
    for (handle, records) in tlas.records
        range = tlas.handle_to_range[handle]
        apply_instance_records_kernel!(backend)(tlas.instances, records, Int32(length(range)),
                                                Int32(first(range)); ndrange = length(range))
    end
    tlas.transforms_dirty = true
    return sync!(tlas)
end

"""
    instance_buffer(tlas::TLAS, handle::TLASHandle) -> backend vector of InstanceRecord

The records of the batch `handle` names, one per instance in push order: the
array `push!` made, on the structure's backend. See [`instance_buffer`](@ref).
"""
function instance_buffer(tlas::TLAS, handle::TLASHandle)
    records = get(tlas.records, handle, nothing)
    records === nothing && throw(ArgumentError("instance_buffer: no batch for handle $handle"))
    return records
end

"""
    rebuild_static_tlas!(tlas::TLAS)

Build a fresh `StaticTLAS` from the current `tlas.nodes` / `tlas.instances` /
flat-BLAS arrays and store it on `tlas.static_tlas`. Called by `sync!` — not a
public API; consumers read `tlas.static_tlas` or `Adapt.adapt(backend, tlas)`.
"""
function rebuild_static_tlas!(tlas::TLAS)
    backend = tlas.backend
    if tlas._flat_blas_nodes === nothing
        # Empty scene — use correctly-typed empty backing arrays so the
        # StaticTLAS type parameters are still concrete.
        prim_type = isempty(tlas.blas_storage) ? tlas.empty_primtype : eltype(tlas.blas_storage[1].primitives)
        empty_nodes = KA.allocate(backend, BVHNode2, 0)
        empty_prims = KA.allocate(backend, prim_type, 0)
        empty_descs = Adapt.adapt(backend, BLASDescriptor[])
        tlas.static_tlas = StaticTLAS(
            Adapt.adapt(backend, tlas.nodes),
            Adapt.adapt(backend, tlas.instances),
            Adapt.adapt(backend, empty_nodes),
            Adapt.adapt(backend, empty_prims),
            Adapt.adapt(backend, empty_descs),
            tlas.root_aabb,
        )
        return tlas
    end

    tlas.static_tlas = StaticTLAS(
        Adapt.adapt(backend, tlas.nodes),
        Adapt.adapt(backend, tlas.instances),
        Adapt.adapt(backend, tlas._flat_blas_nodes),
        Adapt.adapt(backend, tlas._flat_blas_prims),
        Adapt.adapt(backend, tlas._flat_blas_descs),
        tlas.root_aabb,
    )
    return tlas
end

"""Internal: Compact deleted instances and rebuild TLAS BVH."""
function rebuild_bvh!(tlas::TLAS)
    # If there are deletions, compact the instances array
    if !isempty(tlas.deleted_handles)
        compact_instances!(tlas)
    end

    boxes = tlas.procedural_boxes
    if isempty(tlas.instances) && boxes === nothing
        tlas.nodes = KA.allocate(tlas.backend, BVHNode2, 0)
        tlas.root_aabb = Bounds3()
        # Drain any stale flat-BLAS arrays from a previous non-empty state so
        # `length(tlas._flat_blas_*)` faithfully reports "no live geometry"
        # and the next non-empty rebuild starts from a clean slate.
        build_flat_blas_arrays!(tlas)
        tlas.dirty = false
        return
    end

    # Build TLAS BVH topology from existing GPU arrays
    # blas_array is only used for root_aabb (inline data, safe on Metal)
    nodes, root_aabb = build_tlas_topology(tlas.blas_array, tlas.instances, tlas.backend, boxes)

    tlas.nodes = nodes
    tlas.root_aabb = root_aabb

    # Build flat BLAS arrays during sync (not during adapt_structure).
    # This ensures the data is ready before any kernel dispatch.
    build_flat_blas_arrays!(tlas)

    tlas.dirty = false
    return
end

"""
    set_procedural_boxes!(tlas, boxes)

Set the world-space procedural AABBs for this TLAS. Pass a vector on the
TLAS backend, or `nothing` to remove them. `sync!` incorporates the boxes
into the same tree as the triangle instances. The procedural visitor receives
each leaf's original 0-based index in `boxes`.
"""
function set_procedural_boxes!(tlas::TLAS, boxes::Union{Nothing, AbstractVector{Bounds3}})
    if boxes !== nothing
        KA.get_backend(boxes) == tlas.backend ||
            throw(ArgumentError("Procedural boxes must be on the TLAS backend"))
        isempty(boxes) && (boxes = nothing)
    end
    tlas.procedural_boxes = boxes
    tlas.dirty = true
    return tlas
end

"""Internal: Compact instances array by removing deleted handles, and compact BLASes."""
function compact_instances!(tlas::TLAS)
    # Copy valid ranges to new array and update handle mappings
    cpu_instances = Array(tlas.instances)
    new_instances = InstanceDescriptor[]
    new_handle_to_range = Dict{TLASHandle, UnitRange{Int}}()

    for (handle, range) in tlas.handle_to_range
        handle in tlas.deleted_handles && continue
        new_start = length(new_instances) + 1
        append!(new_instances, cpu_instances[range])
        new_end = length(new_instances)
        new_handle_to_range[handle] = new_start:new_end
    end

    # Remove deleted handles from tracking
    for handle in tlas.deleted_handles
        delete!(tlas.handle_to_range, handle)
    end
    empty!(tlas.deleted_handles)
    tlas.handle_to_range = new_handle_to_range

    # Compact BLASes: find which blas_index values are still referenced
    used_blas_indices = Set{UInt32}()
    for inst in new_instances
        push!(used_blas_indices, inst.blas_index)
    end

    n_blas = tlas.blas_array === nothing ? 0 : length(tlas.blas_array)
    if n_blas > 0 && length(used_blas_indices) < n_blas
        # Build old→new index mapping (only for referenced BLASes)
        sorted_used = sort!(collect(used_blas_indices))
        old_to_new = Dict{UInt32, UInt32}()
        for (new_idx, old_idx) in enumerate(sorted_used)
            old_to_new[old_idx] = UInt32(new_idx)
        end

        # Remap blas_index in all instances
        for i in eachindex(new_instances)
            inst = new_instances[i]
            new_blas_idx = old_to_new[inst.blas_index]
            if new_blas_idx != inst.blas_index
                new_instances[i] = InstanceDescriptor(
                    new_blas_idx, inst.instance_id,
                    inst.transform, inst.inv_transform, inst.flags, inst.mask
                )
            end
        end

        # Rebuild blas_storage keeping only referenced entries; finalize the rest.
        new_blas_storage = BLASArrays[tlas.blas_storage[Int(old_idx)] for old_idx in sorted_used]
        for old_idx in UInt32(1):UInt32(n_blas)
            old_idx in used_blas_indices && continue
            drop = tlas.blas_storage[Int(old_idx)]
            finalize(drop.nodes)
            finalize(drop.primitives)
        end
        empty!(tlas.blas_storage)
        append!(tlas.blas_storage, new_blas_storage)

        # Rebuild blas_array with only referenced isbits BLASes
        cpu_blas = Array(tlas.blas_array)
        new_cpu_blas = [cpu_blas[Int(old_idx)] for old_idx in sorted_used]
        tlas.blas_array = Adapt.adapt(tlas.backend, new_cpu_blas)
    end

    # Update instances on backend
    tlas.instances = isempty(new_instances) ?
        KA.allocate(tlas.backend, InstanceDescriptor, 0) :
        Adapt.adapt(tlas.backend, new_instances)
end

# ------------------------------------------------------------------------------
# TLAS: Adapt integration - Returns StaticTLAS for kernel traversal
# ------------------------------------------------------------------------------

"""
    Adapt.adapt_structure(to, tlas::TLAS) -> StaticTLAS

Return `tlas.static_tlas` after a `sync!` to make sure it reflects any
pending mutation. `sync!` is the single owner of that field; this function
just reads it. On a clean TLAS, `sync!` is a true no-op — no GPU
synchronize, no allocations — so this is cheap to call per dispatch. Do
call it per dispatch, and do NOT cache the return.

`tlas.static_tlas` is in kernel-ready isbits form on `tlas.backend`. The
`to` argument is checked: passing a `KA.Backend` other than `tlas.backend`
errors loudly. Cross-backend conversion is not supported — build the TLAS
on the same backend you intend to dispatch kernels against.
"""
function Adapt.adapt_structure(to, tlas::TLAS)
    # Loud error on cross-backend adapt: silently returning a static_tlas
    # whose arrays live on a different backend than the kernel expects
    # surfaces later as a confusing GPUCompiler "non-bitstype argument" error.
    # Catch it at the API boundary instead.
    #
    # `!=`, not a type comparison: a backend's `==` is "the same device", so two
    # `LavaBackend`s on two GPUs are different backends here, as they must be,
    # while two spellings of one device (the default, a second queue) are not.
    if to isa KA.Backend && to != tlas.backend
        error(
            "Cross-backend Adapt.adapt(::$(typeof(to)), ::TLAS) is not supported. " *
            "TLAS was built on $(typeof(tlas.backend)), but adapt was called with $(typeof(to)). " *
            "Construct the TLAS on the matching backend (e.g. `Raycore.TLAS($(typeof(to))())`).")
    end
    sync!(tlas)
    return tlas.static_tlas
end

"""
    Adapt.adapt_structure(to, tlas::StaticTLAS) -> StaticTLAS

Adapt StaticTLAS arrays. If already isbits, returns as-is.
Otherwise adapts each array (CLArray → CLDeviceVector).

Note: StaticTLAS should come from adapting a mutable TLAS, where BLASes
already have isbits device pointers. Use TLAS(items) to create a mutable
TLAS that properly manages GPU array lifetimes.
"""
function Adapt.adapt_structure(to, tlas::StaticTLAS)
    isbitstype(typeof(tlas)) && return tlas

    return StaticTLAS(
        Adapt.adapt(to, tlas.nodes),
        Adapt.adapt(to, tlas.instances),
        Adapt.adapt(to, tlas.all_blas_nodes),
        Adapt.adapt(to, tlas.all_blas_prims),
        Adapt.adapt(to, tlas.blas_descriptors),
        tlas.root_aabb
    )
end

# Adapt BLAS when adapting to kernel arguments
function Adapt.adapt_structure(to, blas::BLAS)
    BLAS(
        Adapt.adapt(to, blas.nodes),
        Adapt.adapt(to, blas.primitives),
        blas.root_aabb
    )
end

# ==============================================================================
# AABB and Morton Code Utilities
# ==============================================================================

"""A BLAS's leaves: each holds its triangle's three vertices in its box slots (BVH2IL)."""
struct TriangleLeaves end
"""A TLAS's leaves: each holds its instance's world-space box in `aabb0`."""
struct BoxLeaves end

@inline function leaf_aabb(::TriangleLeaves, node::BVHNode2)::Bounds3
    v0, v1, v2 = node.aabb0_min, node.aabb0_max, node.aabb1_min
    return Bounds3(min.(min.(v0, v1), v2), max.(max.(v0, v1), v2))
end
@inline leaf_aabb(::BoxLeaves, node::BVHNode2)::Bounds3 = Bounds3(node.aabb0_min, node.aabb0_max)

"""The box around `node`: the union of an interior node's two child boxes, else its leaf's box."""
@inline function node_aabb(leaves, node::BVHNode2, is_interior::Bool)::Bounds3
    is_interior || return leaf_aabb(leaves, node)
    return Bounds3(min.(node.aabb0_min, node.aabb1_min), max.(node.aabb0_max, node.aabb1_max))
end

"""3-dilate bits for Morton code (spreads bits by factor of 3)."""
@inline function expand_bits(x::UInt32)::UInt32
    x = (x * 0x00010001) & 0xFF0000FF
    x = (x * 0x00000101) & 0x0F00F00F
    x = (x * 0x00000011) & 0xC30C30C3
    x = (x * 0x00000005) & 0x49249249
    return x
end

"""
Calculate 30-bit Morton code from normalized 3D point [0,1]³.
Interleaves x,y,z bits to create space-filling Z-curve ordering.
"""
@inline function morton_code_30bit(p::Point3f)::UInt32
    # Clamp to [0, 1023] for 10-bit precision per axis
    unit_side = 1024.0f0
    x = clamp(p[1] * unit_side, 0.0f0, unit_side - 1.0f0)
    y = clamp(p[2] * unit_side, 0.0f0, unit_side - 1.0f0)
    z = clamp(p[3] * unit_side, 0.0f0, unit_side - 1.0f0)

    # Interleave bits: xxyyzzxxyyzzxxyyzz...
    return (expand_bits(unsafe_trunc(UInt32, x)) << 2) |
           (expand_bits(unsafe_trunc(UInt32, y)) << 1) |
            expand_bits(unsafe_trunc(UInt32, z))
end

"""Count leading zeros (clz) for 32-bit integer."""
@inline function clz32(x::UInt32)::Int32
    x == 0 && return Int32(32)
    return Int32(31 - (sizeof(UInt32)*8 - 1 - leading_zeros(x)))
end

"""
Compute longest common prefix (LCP) of Morton codes.
Uses index fallback when codes are identical.
"""
@inline function delta(i1::Int32, i2::Int32, morton_codes::AbstractVector{UInt32}, num_prims::Int32)::Int32
    # Bounds check
    left = min(i1, i2)
    right = max(i1, i2)

    (left < 1 || right > num_prims) && return Int32(-1)

    left_code = morton_codes[left]
    right_code = morton_codes[right]

    # If codes differ, return common prefix length
    # If codes are same, use indices as tiebreaker
    if left_code != right_code
        return Int32(clz32(left_code ⊻ right_code))
    else
        return Int32(32 + clz32(UInt32(left) ⊻ UInt32(right)))
    end
end

"""Find the span of primitives covered by this internal node (Karras 2012)."""
@inline function find_span_for_node(
    idx::Int32,
    morton_codes::AbstractVector{UInt32},
    n_prims::Int32
)::Tuple{Int32, Int32}
    # Determine direction
    d_left = delta(idx, idx - Int32(1), morton_codes, n_prims)
    d_right = delta(idx, idx + Int32(1), morton_codes, n_prims)
    d = d_right > d_left ? Int32(1) : Int32(-1)

    # Compute upper bound for length
    delta_min = delta(idx, idx - d, morton_codes, n_prims)
    l_max = Int32(2)
    while delta(idx, idx + l_max * d, morton_codes, n_prims) > delta_min
        l_max *= Int32(2)
    end

    # Binary search for the other end
    l = Int32(0)
    t = l_max
    while t > Int32(1)
        t = t ÷ Int32(2)
        if delta(idx, idx + (l + t) * d, morton_codes, n_prims) > delta_min
            l = l + t
        end
    end
    j = idx + l * d

    # Return sorted span
    return d > Int32(0) ? (idx, j) : (j, idx)
end

"""Find the split position within a span (Karras 2012)."""
@inline function find_split_in_span(
    span_left::Int32,
    span_right::Int32,
    morton_codes::AbstractVector{UInt32},
    n_prims::Int32
)::Int32
    # Calculate the number of identical bits from higher end
    numidentical = delta(span_left, span_right, morton_codes, n_prims)

    # Binary search for split position using midpoint
    left = span_left
    right = span_right
    while right > left + Int32(1)
        # Proposed split at midpoint
        newsplit = (right + left) ÷ Int32(2)

        # If it has more equal leading bits than left and right, accept it
        if delta(left, newsplit, morton_codes, n_prims) > numidentical
            left = newsplit
        else
            right = newsplit
        end
    end

    return left
end

"""Compute leaf node index from primitive index."""
@inline function leaf_index(prim_idx::Integer, n_prims::Int32)::Int
    return Int(n_prims) - 1 + prim_idx
end

"""
The scene box's extent for Morton codes, at least 1e-6 on every axis: a flat mesh or a
row of instances has zero extent on an axis, and the codes divide by it.
"""
@inline morton_extent(b::Bounds3)::Vec3f = max.(Vec3f(b.p_max - b.p_min), 1f-6)

"""The permutation that sorts `codes`, and the sorted codes."""
function sort_morton(codes, backend)
    perm = backend isa KA.CPU ? sortperm(codes) : AK.sortperm(codes)
    KA.synchronize(backend)  # the sort's temporary buffers must outlive its kernels
    return perm, codes[perm]
end

"""
The node array of an LBVH over `n` leaves, with the radix tree over the sorted Morton
`codes` (Karras 2012) and the parent links in place; the leaves are the caller's to fill.
"""
function lbvh_topology(backend, codes, n::Integer)
    nodes = KA.allocate(backend, BVHNode2, 2n - 1)
    # Kernel-based fill: OpenCL's `fill!` takes no struct types.
    empty_node = BVHNode2(Point3f(0), Point3f(0), Point3f(0), Point3f(0), INVALID_NODE, INVALID_NODE, INVALID_NODE)
    fill_bvhnode2_kernel!(backend)(nodes, empty_node, ndrange=length(nodes))
    if n > 1
        emit_topology_kernel!(backend)(nodes, codes, Int32(n), ndrange=n - 1)
        set_parent_pointers_kernel!(backend)(nodes, Int32(n), ndrange=n - 1)
    end
    return nodes
end

"""Whether a refit needs separate dispatches to publish boxes across workgroups."""
refit_by_depth(backend) = false

function refit_depths!(nodes, n, leaves, backend)
    depths = KA.allocate(backend, Int32, n - 1)
    bvh_node_depths!(backend)(depths, nodes; ndrange = n - 1)
    deepest = only(Array(AK.maximum(depths; dims=1)))
    for level in deepest:-Int32(1):Int32(0)
        refit_bvh_depth!(backend)(nodes, depths, level, Int32(n), leaves; ndrange = n - 1)
    end
    return nothing
end

"""Refit the interior boxes of the LBVH bottom-up from its filled leaves."""
function refit_lbvh_nodes!(nodes, n::Integer, leaves, backend)
    # The leaf writes must be visible before the cross-workgroup atomic refit.
    KA.synchronize(backend)
    if n > 1
        if refit_by_depth(backend)
            refit_depths!(nodes, n, leaves, backend)
        else
            update_flags = KA.zeros(backend, UInt32, n - 1)
            refit_aabbs_kernel!(backend)(nodes, update_flags, Int32(n), leaves, ndrange=n)
        end
        KA.synchronize(backend)
    end
    return nothing
end

"""Refit the LBVH and return its root box."""
function refit_lbvh!(nodes, n::Integer, leaves, backend)
    refit_lbvh_nodes!(nodes, n, leaves, backend)
    root = Array(nodes[1:1])[1]
    return node_aabb(leaves, root, is_interior(root))
end

# ==============================================================================
# BLAS Construction (LBVH Algorithm)
# ==============================================================================

"""
    build_blas(primitives) -> BLAS

Build a Bottom-Level Acceleration Structure using Linear BVH (LBVH).

Uses KernelAbstractions for automatic CPU/GPU execution based on input array type.

Algorithm:
1. Compute scene AABB
2. Calculate Morton codes in parallel (GPU kernel)
3. Sort primitives by Morton code
4. Build binary radix tree in parallel (GPU kernel)
5. Compute AABBs bottom-up

Based on Karras 2012 "Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees"

# Arguments
- `primitives`: Vector or GPU array of Triangle objects (array type determines backend)

# Example
```julia
# CPU execution
blas_cpu = build_blas(triangles)  # Vector{Triangle}

# GPU execution (CUDA)
using CUDA
gpu_triangles = CuArray(triangles)
blas_gpu = build_blas(gpu_triangles)  # CuArray{Triangle}
```
"""
function build_blas(
    primitives::AbstractVector{T}
) where {T <: Triangle}
    n = length(primitives)
    n == 0 && error("Cannot build BLAS from empty primitive list")

    # Infer backend from input array type
    backend = KA.get_backend(primitives)

    scene_aabb = AK.mapreduce(world_bound, ∪, primitives; init=Bounds3(), neutral=Bounds3())
    morton_codes = KA.allocate(backend, UInt32, n)
    calculate_morton_codes_kernel!(backend)(morton_codes, primitives, scene_aabb.p_min, morton_extent(scene_aabb), ndrange=n)
    perm, morton_codes = sort_morton(morton_codes, backend)
    primitives = primitives[perm]

    nodes = lbvh_topology(backend, morton_codes, n)
    create_leaf_nodes_kernel!(backend)(nodes, primitives, Int32(n), ndrange=n)
    root_aabb = refit_lbvh!(nodes, n, TriangleLeaves(), backend)
    return BLAS(nodes, primitives, root_aabb)
end

# ==============================================================================
# TLAS Construction
# ==============================================================================

"""
    build_tlas_topology(blas_array, instances, backend, procedural_boxes=nothing)

Internal: Build TLAS BVH topology (Morton codes, sorting, tree construction, refit).
Returns (nodes, root_aabb). Only accesses blas_array for root_aabb (inline data).

`instances` and any `procedural_boxes` must already be on the backend.
"""
function build_tlas_topology(blas_array, instances, backend, procedural_boxes=nothing)
    n = length(instances) + (procedural_boxes === nothing ? 0 : length(procedural_boxes))

    bounds = KA.allocate(backend, Bounds3, n)
    compute_tlas_bounds_kernel!(backend)(bounds, instances, blas_array, procedural_boxes; ndrange=n)
    scene_bounds = AK.mapreduce(identity, ∪, bounds; dims=1, init=Bounds3(), neutral=Bounds3())

    morton_codes = KA.allocate(backend, UInt32, n)
    calculate_tlas_morton_codes_kernel!(backend)(morton_codes, bounds, scene_bounds; ndrange=n)
    # The permutation, not a key-value sort: on Lava, `merge_sort_by_key!` with a 64-bit
    # payload has corrupted it, which sent leaf creation out of bounds.
    sorted_indices, morton_codes = sort_morton(morton_codes, backend)

    nodes = lbvh_topology(backend, morton_codes, n)
    create_tlas_leaf_nodes_kernel!(backend)(nodes, sorted_indices, bounds, Int32(n); ndrange=n)
    refit_lbvh_nodes!(nodes, n, BoxLeaves(), backend)
    return (nodes, only(Array(scene_bounds)))
end

"""
    build_tlas(blas_array::AbstractVector{BLAS}, instances::AbstractVector{InstanceDescriptor}) -> StaticTLAS

Build a Top-Level Acceleration Structure over instances.
Uses LBVH over transformed instance AABBs.

Returns a StaticTLAS with flat BLAS arrays suitable for ray traversal.
Uses KernelAbstractions for automatic CPU/GPU execution based on input array type.
"""
function build_tlas(
    blas_array::AbstractVector{B},
    instances::AbstractVector{InstanceDescriptor}
) where {B <: BLAS}
    n_blas = length(blas_array)
    n = length(instances)

    if n == 0
        prim_type = n_blas > 0 ? eltype(blas_array[1].primitives) : Triangle{UInt32}
        return StaticTLAS(
            BVHNode2[], instances,
            BVHNode2[], prim_type[],
            BLASDescriptor[],
            Bounds3()
        )
    end

    # From the BLASes' own arrays: `blas_array` is a host vector whatever they live
    # on, so asking it answered the CPU and built the topology there for a GPU scene.
    backend = KA.get_backend(first(blas_array).nodes)
    backend_instances = Adapt.adapt(backend, instances)
    # Their root bounds and not the BLASes: a host struct of arrays is no kernel
    # argument, and the bounds are all the topology kernels read (`rootbounds`).
    roots = Adapt.adapt(backend, Bounds3[b.root_aabb for b in blas_array])

    nodes, root_aabb = build_tlas_topology(roots, backend_instances, backend)

    all_nodes, all_prims, descriptors = flatten_blas(blas_array, [b.root_aabb for b in blas_array])

    return StaticTLAS(nodes, backend_instances, all_nodes, all_prims, Adapt.adapt(backend, descriptors), root_aabb)
end


# Type union for traversal - both TLAS and StaticTLAS have the same traversal-relevant fields
const TraversableTLAS = Union{TLAS, StaticTLAS}

# ==============================================================================
# Transform Utilities
# ==============================================================================

# Mat4f (column-major 4×4) → Mat3x4f (Vulkan row-major 3×4).
# The upper three rows of the 4×4 become the three Vulkan rows.
@inline function mat4_to_mat3x4(m)::Mat3x4f
    Mat3x4f(
        Float32(m[1,1]), Float32(m[1,2]), Float32(m[1,3]), Float32(m[1,4]),
        Float32(m[2,1]), Float32(m[2,2]), Float32(m[2,3]), Float32(m[2,4]),
        Float32(m[3,1]), Float32(m[3,2]), Float32(m[3,3]), Float32(m[3,4]),
    )
end

# Affine inverse of a Mat3x4f.
# SMatrix{4,3} stores columns: col k = [Vk_row0_colK, Vk_row1_colK, Vk_row2_colK, tx/ty/tz].
# The upper-left SMatrix{3,3} equals inv(A_vulkan) in row-major terms; translation inverts as
# -(inv(A_vulkan)^T * t) which reduces to -(B^T * t) with B = inv(upper-left 3×3).
@inline function mat3x4_inverse(m::Mat3x4f)::Mat3x4f
    R = m[SOneTo(3), SOneTo(3)]
    B = inv(R)
    tx, ty, tz = m[4,1], m[4,2], m[4,3]
    t_inv_x = -(B[1,1]*tx + B[2,1]*ty + B[3,1]*tz)
    t_inv_y = -(B[1,2]*tx + B[2,2]*ty + B[3,2]*tz)
    t_inv_z = -(B[1,3]*tx + B[2,3]*ty + B[3,3]*tz)
    return Mat3x4f(
        B[1,1], B[2,1], B[3,1], t_inv_x,
        B[1,2], B[2,2], B[3,2], t_inv_y,
        B[1,3], B[2,3], B[3,3], t_inv_z,
    )
end

# Transform point by a Mat3x4f (Vulkan row-major 3×4 affine transform).
# m[j+1, i+1] = Vulkan element (row i, col j), so each result component is
# a dot of one Julia column with (p..., 1).
@inline function transform_point(m::Mat3x4f, p::Point3f)::Point3f
    Point3f(
        m[1,1] * p[1] + m[2,1] * p[2] + m[3,1] * p[3] + m[4,1],
        m[1,2] * p[1] + m[2,2] * p[2] + m[3,2] * p[3] + m[4,2],
        m[1,3] * p[1] + m[2,3] * p[2] + m[3,3] * p[3] + m[4,3],
    )
end

# Transform point by a homogeneous Mat4f (Julia column-major; translation in column 4).
# Standard graphics convention: out_i = sum_j m[i,j]*p[j] + m[i,4].
@inline function transform_point(m::Mat4f, p::Point3f)::Point3f
    Point3f(
        m[1,1] * p[1] + m[1,2] * p[2] + m[1,3] * p[3] + m[1,4],
        m[2,1] * p[1] + m[2,2] * p[2] + m[2,3] * p[3] + m[2,4],
        m[3,1] * p[1] + m[3,2] * p[2] + m[3,3] * p[3] + m[3,4],
    )
end

# Transform direction (ignoring translation).
@inline function transform_direction(m::Mat3x4f, v::Vec3f)::Vec3f
    Vec3f(
        m[1,1] * v[1] + m[2,1] * v[2] + m[3,1] * v[3],
        m[1,2] * v[1] + m[2,2] * v[2] + m[3,2] * v[3],
        m[1,3] * v[1] + m[2,3] * v[2] + m[3,3] * v[3],
    )
end

"""
    transform_normal(m::Mat3x4f, n::Vec3f) -> Vec3f

Surface normal `n` under `m`, normalized. Uses the cofactor of the linear part,
which is its inverse transpose up to the determinant: right under non-uniform
scale, and no inverse to compute.
"""
@inline function transform_normal(m::Mat3x4f, n::Vec3f)::Vec3f
    # Columns of the linear part: the images of the three axes.
    a1 = Vec3f(m[1,1], m[1,2], m[1,3])
    a2 = Vec3f(m[2,1], m[2,2], m[2,3])
    a3 = Vec3f(m[3,1], m[3,2], m[3,3])
    c1, c2, c3 = cross(a2, a3), cross(a3, a1), cross(a1, a2)
    v = n[1] * c1 + n[2] * c2 + n[3] * c3
    # A mirroring transform (negative determinant) flips the cofactor.
    return normalize(dot(a1, c1) < 0f0 ? -v : v)
end

"""
    transform(m::Mat3x4f, t::Triangle) -> Triangle

The triangle moved by instance transform `m`: vertices as points, tangents as
directions, normals through [`transform_normal`](@ref). Used to hand a hit
triangle to the caller in the space of the ray, not of its BLAS.
"""
@inline function transform(m::Mat3x4f, t::Triangle)
    return typeof(t)(map(p -> transform_point(m, p), t.vertices),
                     map(n -> Normal3f(transform_normal(m, Vec3f(n))), t.normals),
                     map(v -> transform_direction(m, v), t.tangents),
                     t.uv, t.metadata)
end

# Mat4f variant — translation column ignored for direction transforms.
@inline function transform_direction(m::Mat4f, v::Vec3f)::Vec3f
    Vec3f(
        m[1,1] * v[1] + m[1,2] * v[2] + m[1,3] * v[3],
        m[2,1] * v[1] + m[2,2] * v[2] + m[2,3] * v[3],
        m[3,1] * v[1] + m[3,2] * v[2] + m[3,3] * v[3],
    )
end

# ==============================================================================
# Two-Level Traversal
# ==============================================================================

"""Sentinel value to mark top-level to bottom-level transitions."""
const TOP_LEVEL_SENTINEL = 0xFFFFFFFE

"""
    safe_invdir(d::Vec3f) -> Vec3f

Safe ray direction inversion that avoids division by zero.
Clamps near-zero components to ±1e-5.
Matches HLSL reference implementation.
"""
@inline function safe_invdir(d::Vec3f)::Vec3f
    ooeps = 1.0f-5
    inv_x = 1.0f0 / (abs(d[1]) > ooeps ? d[1] : copysign(ooeps, d[1]))
    inv_y = 1.0f0 / (abs(d[2]) > ooeps ? d[2] : copysign(ooeps, d[2]))
    inv_z = 1.0f0 / (abs(d[3]) > ooeps ? d[3] : copysign(ooeps, d[3]))
    return Vec3f(inv_x, inv_y, inv_z)
end

"""
    fast_intersect_triangle(ray_o, ray_d, v0, v1, v2, t_min, closest_t) -> (hit, t, u, v)

Möller-Trumbore ray-triangle intersection test.
Matches HLSL reference implementation.
"""
@inline function fast_intersect_triangle(
    ray_o::Point3f, ray_d::Vec3f,
    v0::Point3f, v1::Point3f, v2::Point3f,
    t_min::Float32, closest_t::Float32
)
    # Edge vectors
    e1 = v1 - v0
    e2 = v2 - v0

    # Begin calculating determinant - also used to calculate u parameter
    s1 = cross(ray_d, e2)
    determinant = dot(s1, e1)
    invd = 1.0f0 / determinant

    # Calculate distance from v0 to ray origin
    d = ray_o - v0
    u = dot(d, s1) * invd

    # Test u parameter
    if u < 0.0f0 || u > 1.0f0
        return (false, 0.0f0, 0.0f0, 0.0f0)
    end

    # Prepare to test v parameter
    s2 = cross(d, e1)
    v = dot(ray_d, s2) * invd

    # Test v parameter
    if v < 0.0f0 || (u + v) > 1.0f0
        return (false, 0.0f0, 0.0f0, 0.0f0)
    end

    # Calculate t
    t = dot(e2, s2) * invd

    # Test t against range
    if t < t_min || t > closest_t
        return (false, 0.0f0, 0.0f0, 0.0f0)
    end

    return (true, t, u, v)
end

"""
    intersect_internal_node(node, ray_inv_d, ray_o, t_min, t_max) -> (near_child, far_child)

Test ray against internal node's two children AABBs.
Returns ordered children indices (near first, far second).
INVALID_NODE if child is not intersected.
Matches HLSL IntersectInternalNode.
"""
@inline function intersect_internal_node(
    node::BVHNode2,
    ray_inv_d::Vec3f,
    ray_o::Point3f,
    t_min::Float32,
    t_max::Float32,
    parallel = nothing
)
    # Get child AABBs
    aabb0 = Bounds3(Point3f(node.aabb0_min...), Point3f(node.aabb0_max...))
    aabb1 = Bounds3(Point3f(node.aabb1_min...), Point3f(node.aabb1_max...))

    # Test both children
    t0_min, t0_max = fast_intersect_bbox(ray_o, ray_inv_d, aabb0, t_min, t_max, parallel)
    t1_min, t1_max = fast_intersect_bbox(ray_o, ray_inv_d, aabb1, t_min, t_max, parallel)

    # Determine which children to traverse
    traverse0 = (t0_min <= t0_max) ? node.child0 : INVALID_NODE
    traverse1 = (t1_min <= t1_max) ? node.child1 : INVALID_NODE

    # Order by distance (near first)
    if t0_min < t1_min && traverse0 != INVALID_NODE
        return (traverse0, traverse1)
    else
        return (traverse1, traverse0)
    end
end

"""
    fast_intersect_bbox(ray_o, ray_inv_d, bbox, t_min, t_max) -> (entry_t, exit_t)

Fast ray-AABB intersection using slab method.
Returns parametric distances to entry and exit points.
Matches HLSL fast_intersect_bbox.
"""
@inline function fast_intersect_bbox(
    ray_o::Point3f,
    ray_inv_d::Vec3f,
    bbox::Bounds3,
    t_min::Float32,
    t_max::Float32,
    parallel = nothing
)
    oxinvdir = -ray_o .* ray_inv_d
    f = bbox.p_max .* ray_inv_d .+ oxinvdir
    n = bbox.p_min .* ray_inv_d .+ oxinvdir

    # `min_fast`/`max_fast` (`@fastmath min`): the native minimum on every backend. Julia's
    # `min`, which propagates NaN and orders -0.0 before 0.0, costs 40-80% of a Hikari frame
    # on Metal, and the slab test needs neither: a NaN only arises for a ray parallel to a
    # face that starts on its plane (0 * Inf), where any answer is acceptable.
    tmax_vec = max_fast.(f, n)
    tmin_vec = min_fast.(f, n)

    if parallel !== nothing
        inside = (bbox.p_min .<= ray_o) .& (ray_o .<= bbox.p_max)
        tmin_vec = ifelse.(parallel, ifelse.(inside, -Inf32, Inf32), tmin_vec)
        tmax_vec = ifelse.(parallel, ifelse.(inside, Inf32, -Inf32), tmax_vec)
    end

    max_t = min_fast(min_fast(min_fast(tmax_vec[1], tmax_vec[2]), tmax_vec[3]), t_max)
    min_t = max_fast(max_fast(max_fast(tmin_vec[1], tmin_vec[2]), tmin_vec[3]), t_min)

    return (min_t, max_t)
end

"""
    intersect_leaf_node(node, ray_d, ray_o, t_min, closest_t) -> (hit, t, u, v)

Test ray against triangle stored in leaf node.
Returns hit status and intersection parameters.
Matches HLSL IntersectLeafNode.
"""
@inline function intersect_leaf_node(
    node::BVHNode2,
    ray_d::Vec3f,
    ray_o::Point3f,
    t_min::Float32,
    closest_t::Float32
)
    # In BVH2IL format, leaf nodes store triangle vertices in AABB slots
    v0 = Point3f(node.aabb0_min...)
    v1 = Point3f(node.aabb0_max...)
    v2 = Point3f(node.aabb1_min...)

    return fast_intersect_triangle(ray_o, ray_d, v0, v1, v2, t_min, closest_t)
end

"""
    HitRecord

What [`closest_hit_record`](@ref) and [`any_hit_record`](@ref) found, small
enough to keep in a queue and expand later with [`hit_primitive`](@ref).

`kind` is `HIT_MISS`, `HIT_TRIANGLE` or `HIT_GENERATED` (an intersection a
procedural payload committed). `t` is the hit's distance along the ray. For a
triangle `a[1]` and `a[2]` are the barycentrics of its second and third vertex;
for a generated hit `a` is the payload's running best, packed. `instance` is the
instance's index in build order, 0-based. `primitive` is the primitive's index
in its BLAS as the structure counts it, from 1 in a [`StaticTLAS`](@ref) and from
0 in a hardware structure; [`hit_primitive`](@ref) of the same structure
resolves it. `custom` is the instance's custom index (`instance_id` at `push!`,
the record's `id`), low 24 bits.
"""
struct HitRecord
    t::Float32
    a::NTuple{4,Float32}
    instance::UInt32
    primitive::UInt32
    custom::UInt32
    kind::UInt32
end

const HIT_MISS = UInt32(0)
const HIT_TRIANGLE = UInt32(1)
const HIT_GENERATED = UInt32(2)

HitRecord() = HitRecord(0f0, (0f0, 0f0, 0f0, 0f0), UInt32(0), UInt32(0), UInt32(0), HIT_MISS)
# A triangle hit, from its distance, barycentrics and indices.
HitRecord(t::Real, u::Real, v::Real, instance::Integer, primitive::Integer, custom::Integer) =
    HitRecord(Float32(t), (Float32(u), Float32(v), 0f0, 0f0), UInt32(instance), UInt32(primitive),
              UInt32(custom), HIT_TRIANGLE)

"""
    TransparentHits{N}

What [`transparent_hits`](@ref) found along a ray.

- `hits`: the nearest `min(count, N)` hits on instances that are not opaque,
  nearest first.
- `count`: how many such hits were found, each primitive once. A structure may stop
  looking once it has `N`; so when `count` reaches `N`, hits past `hits[N]` may
  exist: trace on from `hits[N].t`.
- `blocked`: the ray met an opaque instance, or more than `limit` others were found.
"""
struct TransparentHits{N}
    hits::NTuple{N,HitRecord}
    count::UInt32
    blocked::Bool
end

# An empty slot is farther than any hit, so a hit always goes before it. A triangle
# record, so that without generated hits every slot's `kind` is the same constant.
TransparentHits{N}() where {N} = TransparentHits{N}(
    ntuple(_ -> HitRecord(Inf32, (0f0, 0f0, 0f0, 0f0), UInt32(0), UInt32(0), UInt32(0), HIT_TRIANGLE), Val(N)),
    UInt32(0), false)

@inline blocked(th::TransparentHits{N}) where {N} = TransparentHits{N}(th.hits, th.count, true)

"""
    record(th::TransparentHits, rec::HitRecord, limit) -> TransparentHits

`th` with the hit `rec` counted and kept, if among the nearest `N`; past `limit`
counted hits, `blocked`. A primitive already kept is not counted again: a
traversal may offer one twice. What every structure's [`transparent_hits`](@ref)
calls at a hit it does not stop at, as Cycles' `bvh_shadow_all_anyhit_filter`.
"""
@inline function record(th::TransparentHits{N}, rec::HitRecord, limit::Integer) where {N}
    hits = th.hits
    kept = min(th.count, UInt32(N))
    seen = any(ntuple(k -> (k <= kept) & (hits[k].instance == rec.instance) & (hits[k].primitive == rec.primitive), Val(N)))
    seen && return th
    count = th.count + UInt32(1)
    count > limit && return TransparentHits{N}(hits, count, true)
    # In order of distance; a full buffer drops its farthest.
    at = 1 + sum(ntuple(k -> Int(hits[k].t <= rec.t), Val(N)))
    return TransparentHits{N}(ntuple(k -> k < at ? hits[k] : k == at ? rec : hits[k - 1], Val(N)), count, false)
end

@inline everything(::InstanceDescriptor) = true

"""
    traverse(visit, state, tlas::StaticTLAS, ray, mask, enters=everything, visit_box=nothing) -> state

Walk the two-level BVH along `ray` and call `visit` for every triangle the ray
intersects. [`closest_hit_record`](@ref), [`any_hit_record`](@ref) and
[`transparent_hits`](@ref) are this walk with different visitors and different
instances entered; any other query is a visitor of its own, on the host or in a
kernel.

    visit(state, t, u, v, instance, primitive, custom) -> (state, t_max, done)

- `t`: the hit's distance in the ray's own parameter, `ray.o + t * ray.d`.
- `u`, `v`: the barycentrics of the triangle's second and third vertex.
- `instance`: the instance's index in build order, 0-based.
- `primitive`: the triangle's index in its BLAS, 1-based.
- `custom`: the instance's custom index (`instance_id` at `push!`), low 24 bits.

`HitRecord(t, u, v, instance, primitive, custom)` is the same hit as a record,
which [`hit_primitive`](@ref) expands to the triangle in world space.

The visitor returns the next state, the ray's far end from here on, and whether
to stop. The walk reports the hits with `ray.t_min <= t <= t_max`: return `t` to
be given only hits that are no farther, the ray's own `t_max` to be given all of
them. Hits come in the order the walk reaches them, which is not by distance.
`traverse` returns the last state.

The state lives in registers for the whole walk, so it must stay small: a count,
a flag, one hit. Larger results go into arrays the visitor captures. Four
recorded hits carried through the state made a shadow ray three times slower on
an RTX 4000 Ada, with nothing ever recorded.

`mask` is the ray's cull mask: an instance takes part only when its own mask
(`instance_mask` at `push!`) shares a bit with it, so `0xff` sees every instance
and `0x00` none. The same rule as the hardware structures, which only count
the low 8 bits, as this does. Of those, the walk enters only the instances
`enters(instance_descriptor)` accepts.

For a procedural leaf, call `visit_box(state, ray, entry, exit, primitive, t_max)`
with its clipped ray interval and 0-based index in the procedural boxes. The
visitor returns the updated state, ray limit, and stop flag. With no visitor,
procedural leaves are skipped.

The walk follows HLSL `TraceRays`: the top level finds the instances on the ray,
the ray is moved into each one's space, and its BLAS is walked there.

# Examples

The number of triangles on the ray:

```julia
count_hits(tlas, ray) =
    Raycore.traverse(0, tlas, ray, 0xff) do n, t, u, v, instance, primitive, custom
        (n + 1, ray.t_max, false)
    end
```

Their distances, written to `distances` in the walk's order:

```julia
hit_distances!(distances, tlas, ray) =
    Raycore.traverse(0, tlas, ray, 0xff) do n, t, u, v, instance, primitive, custom
        n < length(distances) && (distances[n + 1] = t)
        (n + 1, ray.t_max, false)
    end
```
"""
@inline function traverse(visit::F, state, tlas::StaticTLAS, ray::AbstractRay, mask::Integer,
                          enters::E = everything, visit_box::B = nothing) where {F, E, B}
    ray = check_direction(ray)
    ray_o::Point3f = ray.o
    ray_d::Vec3f = ray.d
    ray_mint::Float32 = ray.t_min
    ray_maxt::Float32 = ray.t_max
    ray_inv_d::Vec3f = safe_invdir(ray_d)  # Use safe inversion to avoid division by zero
    parallel = visit_box === nothing ? nothing : iszero.(ray.d)

    # Stack for traversal (32 entries sufficient for typical BVH depths of ~20 levels)
    stack = MVector{32, UInt32}(undef)
    stack_ptr::Int32 = Int32(1)
    @inbounds stack[stack_ptr] = INVALID_NODE

    # Traversal state - use Int32 for indices to avoid UInt32 arithmetic issues
    current_instance::Int32 = Int32(-1)  # -1 means no instance (top level)
    current_custom::UInt32 = UInt32(0)

    # Cached BLAS offset for current instance (avoids repeated descriptor lookup)
    current_blas_offset::UInt32 = UInt32(0)

    tlas_nodes = tlas.nodes
    tlas_instances = tlas.instances
    tlas_blas_nodes = tlas.all_blas_nodes
    tlas_blas_descs = tlas.blas_descriptors

    # Entry point is node 1 (1-indexed in Julia). A tree with no leaves has no
    # root, so a ray misses without reading the node array.
    node_index::UInt32 = isempty(tlas_nodes) ? INVALID_NODE : UInt32(1)

    @inbounds while node_index != INVALID_NODE
        # Fetch node based on current level
        node::BVHNode2 = if current_instance < Int32(0)
            tlas_nodes[node_index]
        else
            tlas_blas_nodes[current_blas_offset + node_index]
        end

        is_leaf::Bool = (node.child0 == INVALID_NODE)

        if !is_leaf
            # Interior node - test both children and get ordered traversal
            near_child, far_child = intersect_internal_node(
                node, ray_inv_d, ray_o, ray_mint, ray_maxt,
                current_instance < Int32(0) ? parallel : nothing
            )

            # Push far child if valid
            if far_child != INVALID_NODE
                stack_ptr += Int32(1)
                stack[stack_ptr] = far_child
            end

            # Visit near child if valid
            if near_child != INVALID_NODE
                node_index = near_child
                continue
            end
        elseif current_instance < Int32(0) && node.child1 >= length(tlas_instances)
            # Procedural leaves follow triangle instances in the top-level tree.
            if visit_box !== nothing && (mask & 0xff) != 0
                bounds = leaf_aabb(BoxLeaves(), node)
                entry, exit = fast_intersect_bbox(ray_o, ray_inv_d, bounds, ray_mint, ray_maxt, parallel)
                if entry <= exit
                    primitive = node.child1 - UInt32(length(tlas_instances))
                    state, ray_maxt, done = visit_box(state, ray, entry, exit, primitive, ray_maxt)
                    done && return state
                end
            end
        elseif current_instance < Int32(0)
            # Top-level leaf - transition to instance, unless the ray does not
            # see it (hidden, or no mask bit in common) or the walk does not
            # enter it: then it is popped like a missed node.
            inst = tlas_instances[node.child1 + UInt32(1)]
            if sees(inst, mask) && enters(inst)
                current_instance = Int32(node.child1)  # 0-indexed instance index
                current_custom = custom_index(inst)

                # Push sentinel
                stack_ptr += Int32(1)
                stack[stack_ptr] = TOP_LEVEL_SENTINEL

                # Transform the ray into the instance
                node_index = UInt32(1)  # Start at root of BLAS
                desc = tlas_blas_descs[inst.blas_index]
                current_blas_offset = desc.nodes_offset
                ray_o = transform_point(inst.inv_transform, ray.o)
                ray_d = transform_direction(inst.inv_transform, ray.d)
                ray_inv_d = safe_invdir(ray_d)
                continue
            end
        else
            # Bottom-level leaf - test triangle
            hit, t, u, v = intersect_leaf_node(node, ray_d, ray_o, ray_mint, ray_maxt)
            if hit
                state, ray_maxt, done = visit(state, t, u, v, UInt32(current_instance), node.child1,
                                              current_custom)
                done && return state
            end
        end

        # Pop from stack
        node_index = stack[stack_ptr]
        stack_ptr -= Int32(1)

        # Check for level transition
        if node_index == TOP_LEVEL_SENTINEL
            # Return to top level
            node_index = stack[stack_ptr]
            stack_ptr -= Int32(1)
            current_instance = Int32(-1)

            # Restore original ray
            ray_o = ray.o
            ray_d = ray.d
            ray_inv_d = safe_invdir(ray_d)
        end
    end
    return state
end

"""
    closest_hit_record(tlas::StaticTLAS, ray::AbstractRay, mask) -> HitRecord

The ray's closest intersection, every instance taken as opaque; `mask` is the
ray's cull mask (see [`traverse`](@ref)).
"""
@inline closest_hit_record(tlas::StaticTLAS, ray::AbstractRay, mask::Integer) =
    closest_hit_record(tlas, ray, mask, everything)

@inline closest_hit_record(tlas::StaticTLAS, ray::AbstractRay, mask::Integer, enters, visit_box=nothing) =
    traverse(HitRecord(), tlas, ray, mask, enters, visit_box) do _, t, u, v, inst, prim, custom
        (HitRecord(t, u, v, inst, prim, custom), t, false)
    end

"""
    any_hit_record(tlas::StaticTLAS, ray::AbstractRay, mask) -> HitRecord

An intersection of the ray, the first the traversal finds, every instance taken
as opaque. Faster than [`closest_hit_record`](@ref) when only occlusion matters.
"""
@inline any_hit_record(tlas::StaticTLAS, ray::AbstractRay, mask::Integer) =
    any_hit_record(tlas, ray, mask, everything)

@inline any_hit_record(tlas::StaticTLAS, ray::AbstractRay, mask::Integer, enters, visit_box=nothing) =
    traverse(HitRecord(), tlas, ray, mask, enters, visit_box) do _, t, u, v, inst, prim, custom
        (HitRecord(t, u, v, inst, prim, custom), t, true)
    end

@inline see_through(inst::InstanceDescriptor) = !is_opaque(inst)

# In passes, each with a state as small as a closest hit's: whether an opaque
# instance blocks the ray, then the nearest hit on the others past the last one,
# until `N` are kept. The kept hits stay out of the walks.
@inline function transparent_hits(tlas::StaticTLAS, ray::AbstractRay, mask::Integer, ::Val{N},
                                  limit::Integer, visit_opaque=nothing, visit_transparent=nothing) where {N}
    th = TransparentHits{N}()
    any_hit_record(tlas, ray, mask, is_opaque, visit_opaque).kind == HIT_MISS || return blocked(th)
    r = Ray(o = ray.o, d = ray.d, t_min = Float32(ray.t_min), t_max = Float32(ray.t_max))
    for _ in 1:N
        rec = closest_hit_record(tlas, r, mask, see_through, visit_transparent)
        rec.kind == HIT_MISS && return th
        th = record(th, rec, limit)
        th.blocked && return th
        r = Ray(r; t_min = nextfloat(rec.t))
    end
    return th
end

# The BLAS stores the triangle in object space; the caller shades in the ray's
# (world) space.
@inline function hit_primitive(tlas::StaticTLAS, r::HitRecord)
    @inbounds inst = tlas.instances[r.instance + UInt32(1)]
    @inbounds desc = tlas.blas_descriptors[inst.blas_index]
    return @inbounds transform(inst.transform, tlas.all_blas_prims[desc.primitives_offset + r.primitive])
end

@inline miss_primitive(tlas::StaticTLAS) = empty_triangle(eltype(tlas.all_blas_prims))

# ==============================================================================
# Hit records, and the queries every adapted structure answers through them
# ==============================================================================

"""
    closest_hit_record(adapted, ray, mask = 0xff) -> HitRecord

The ray's nearest intersection. Every adapted structure implements the
three-argument method; [`closest_hit`](@ref) is derived from it.
"""
function closest_hit_record end

"""
    any_hit_record(adapted, ray, mask = 0xff) -> HitRecord

An intersection of the ray, the first traversal accepts. Every adapted structure
implements the three-argument method; [`any_hit`](@ref) is derived from it.
"""
function any_hit_record end

"""
    transparent_hits(adapted, ray, mask, Val(N), limit) -> TransparentHits{N}

The hits of `ray` on instances that are not opaque (`opaque = false` at `push!`,
[`set_opaque!`](@ref)), the nearest `N` of them kept, until a hit on an opaque
instance blocks the ray. Nothing decides about a hit during the traversal: a
caller shades the kept hits in order, and traces on from the last of them when
`count >= N`. Cycles' shadow rays through transparent surfaces
(`scene_intersect_shadow_all`). Every adapted structure implements it.
"""
function transparent_hits end

"""
    hit_primitive(adapted, rec::HitRecord) -> primitive

The primitive `rec` hit, in world space (moved by its instance's transform).
Every adapted structure implements it, for the records it returns.
"""
function hit_primitive end

"""
    miss_primitive(adapted) -> primitive

What [`closest_hit`](@ref) returns as the primitive of a miss: the empty one of
the structure's primitive type.
"""
function miss_primitive end

"""
    hit_barycentric(adapted, rec::HitRecord) -> SVector{3,Float32}

The barycentrics of the hit on [`hit_primitive`](@ref)'s primitive. A structure
with generated hits answers those itself.
"""
@inline hit_barycentric(::AbstractAdaptedAccel, r::HitRecord) =
    SVector{3,Float32}(1f0 - r.a[1] - r.a[2], r.a[1], r.a[2])

"""
    hit_result(adapted, rec::HitRecord) -> (hit, primitive, t, bary, instance_id)

A record as the tuple [`closest_hit`](@ref) and [`any_hit`](@ref) return.
"""
@inline function hit_result(accel::AbstractAdaptedAccel, r::HitRecord)
    r.kind == HIT_MISS && return (false, miss_primitive(accel), 0f0, SVector{3,Float32}(1f0, 0f0, 0f0), UInt32(0))
    return (true, hit_primitive(accel, r), r.t, hit_barycentric(accel, r), r.custom)
end

"""
    closest_hit(adapted, ray, mask = 0xff) -> (hit, primitive, t, bary, instance_id)

The nearest intersection, expanded: `primitive` is the hit triangle in world
space and `instance_id` the instance's custom index; the empty primitive and `0`
on a miss. The same on every adapted structure, software and hardware.
"""
@inline closest_hit(accel::AbstractAdaptedAccel, ray::AbstractRay, mask::Integer) =
    hit_result(accel, closest_hit_record(accel, ray, mask))

"""
    any_hit(adapted, ray, mask = 0xff) -> (hit, primitive, t, bary, instance_id)

The SAME shape as [`closest_hit`](@ref), not a `Bool`: only the traversal
differs, stopping at the first accepted hit.
"""
@inline any_hit(accel::AbstractAdaptedAccel, ray::AbstractRay, mask::Integer) =
    hit_result(accel, any_hit_record(accel, ray, mask))

# The two-argument forms trace with mask `0xff`, which every instance pushed
# with the default mask matches.
@inline closest_hit_record(accel::AbstractAdaptedAccel, ray::AbstractRay) = closest_hit_record(accel, ray, 0xff)
@inline any_hit_record(accel::AbstractAdaptedAccel, ray::AbstractRay) = any_hit_record(accel, ray, 0xff)
@inline closest_hit(accel::AbstractAdaptedAccel, ray::AbstractRay) = closest_hit(accel, ray, 0xff)
@inline any_hit(accel::AbstractAdaptedAccel, ray::AbstractRay) = any_hit(accel, ray, 0xff)

# ==============================================================================
# Helper Functions
# ==============================================================================

"""Get world-space AABB of a TLAS."""
function world_bound(tlas::TraversableTLAS)::Bounds3
    return tlas.root_aabb
end

"""Get world-space AABB of a BLAS."""
function world_bound(blas::BLAS)::Bounds3
    return blas.root_aabb
end

# ==============================================================================
# Dynamic TLAS Updates
# ==============================================================================

"""
    update_instance_transform!(tlas::TLAS, instance_idx::Integer, transform)

Update the transform of the instance at position `instance_idx` of
`tlas.instances`, in the instance and in its batch's record
([`instance_buffer`](@ref)) alike, keeping its id and mask. The next `sync!`
refits the BVH over it. An `ArgumentError` for a position no live instance has.

# Arguments
- `tlas`: The TLAS to update
- `instance_idx`: 1-based index of the instance to update
- `transform`: New local-to-world transform — `Mat4f` or canonical Vulkan row-major 3×4 (`Mat3x4f`)
"""
function update_instance_transform!(tlas::TLAS, instance_idx::Integer, transform::Mat3x4f)
    for (handle, records) in tlas.records
        range = tlas.handle_to_range[handle]
        instance_idx in range || continue
        i = instance_idx - first(range) + 1
        @allowscalar begin
            r = records[i]
            records[i] = moved = InstanceRecord(transform, r.id, r.mask)
            inst = tlas.instances[instance_idx]
            tlas.instances[instance_idx] = InstanceDescriptor(inst.blas_index, moved, inst.flags)
        end
        tlas.transforms_dirty = true
        return nothing
    end
    throw(ArgumentError("update_instance_transform!: no live instance at position $instance_idx"))
end

update_instance_transform!(tlas::TLAS, instance_idx::Integer, transform::Mat4f) =
    update_instance_transform!(tlas, instance_idx, mat4_to_mat3x4(transform))

"""
    update_instance_transforms!(tlas::TLAS, transforms, n_to_update[, first_idx = 1])

The flat-index form of [`update_transforms!`](@ref): the instances
`first_idx:first_idx + n_to_update - 1` of `tlas.instances`, which must be
exactly one batch, written in the instances and in the batch's records alike.
Written once for every structure, on its [`instanceranges`](@ref). Any other
range is an `ArgumentError`: a range that splits a batch has no records of its
own to write. Zero instances is a no-op.
"""
function update_instance_transforms!(accel::AbstractAccel, transforms::AbstractVector,
                                     n_to_update::Integer, first_idx::Integer = 1)
    n_to_update > 0 || return nothing
    wanted = first_idx:(first_idx + n_to_update - 1)
    for (handle, range) in instanceranges(accel)
        range == wanted && return update_transforms!(accel, handle, transforms)
    end
    throw(ArgumentError("update_instance_transforms!: instances $wanted are not one batch; " *
                        "address the batch by its handle (update_transforms!)"))
end

"""
    instanceranges(accel) -> iterator of (handle, range)

Every live batch of `accel` with the positions of its instances in the
structure's instance order.
"""
instanceranges(tlas::TLAS) = ((handle, tlas.handle_to_range[handle]) for handle in keys(tlas.records))

"""
    refit_tlas!(tlas::TLAS)

Refit the TLAS after instance transforms have been updated.
Updates leaf AABBs from instance transforms and propagates changes up the tree.

This is much faster than rebuilding the TLAS from scratch when only transforms change.
Operates directly on the backend arrays stored in the TLAS.
"""
function refit_tlas!(tlas::TLAS)
    tlas.transforms_dirty || return tlas
    isempty(tlas.instances) && (tlas.transforms_dirty = false; return tlas)
    boxes = tlas.procedural_boxes
    n = length(tlas.instances) + (boxes === nothing ? 0 : length(boxes))
    backend = tlas.backend

    # Update leaf node AABBs from new transforms (kernel)
    # blas_array is only used for root_aabb (inline data, safe on Metal)
    leaf_kernel! = update_tlas_leaf_aabbs_kernel!(backend)
    leaf_kernel!(tlas.nodes, tlas.instances, tlas.blas_array, Int32(n), ndrange=n)
    KA.synchronize(backend)
    # `world_bound(tlas)` reports the refitted root: rays and grids read it.
    tlas.root_aabb = refit_lbvh!(tlas.nodes, n, BoxLeaves(), backend)
    tlas.transforms_dirty = false
    return tlas
end


# ==============================================================================
# BVH-Compatible API
# ==============================================================================

"""
    TLAS(primitives::AbstractVector, metadata_fn::Function; backend=KA.CPU())

Universal TLAS constructor. Each primitive (GB.Mesh or AbstractGeometry) becomes
a BLAS with a single instance.

Each mesh is automatically treated as an instance at identity transform.
Perfect for scenes where you just have different meshes and want automatic instancing.

GPU-first: Specify backend to build all BLASes directly on GPU.

Example:
```julia
geometries = [cat_mesh, floor, sphere]
tlas = TLAS(geometries, (mesh_idx, tri_idx) -> UInt32(mesh_idx))

# GPU-first:
tlas = TLAS(geometries, metadata_fn; backend=OpenCLBackend())
```
"""
function TLAS(
    primitives::AbstractVector{P},
    metadata_fn::Function;
    backend = KA.CPU()
) where {P}
    first_metadata = metadata_fn(1, 1)
    TMetadata = typeof(first_metadata)

    identity = mat4_to_mat3x4(Mat4f(I))
    blas_array = BLAS[]
    instances = InstanceDescriptor[]

    for mi in 1:length(primitives)
        prim = primitives[mi]
        # Convert to GB.Mesh if needed
        gb_mesh = prim isa GeometryBasics.Mesh ? prim : GeometryBasics.uv_normal_mesh(prim)
        nmesh = GeometryBasics.expand_faceviews(gb_mesh)
        fs = decompose(TriangleFace{UInt32}, nmesh)
        verts = decompose(Point3f, nmesh)
        norms = Normal3f.(decompose_normals(nmesh))
        uvs_raw = GeometryBasics.decompose_uv(nmesh)
        uvs = isnothing(uvs_raw) ? Point2f[] : Point2f.(uvs_raw)
        indices = collect(reinterpret(UInt32, fs))

        triangles = Triangle{TMetadata}[]
        for i in 1:length(fs)
            if !is_degenerate_face(verts, indices, i)
                metadata = metadata_fn(mi, i)
                push!(triangles, build_triangle(verts, norms, uvs, indices, i, metadata))
            end
        end

        # Build BLAS on backend
        backend_tris = Adapt.adapt(backend, triangles)
        blas = build_blas(backend_tris)
        push!(blas_array, blas)

        # Create instance at identity
        push!(instances, InstanceDescriptor(
            UInt32(length(blas_array)),
            UInt32(mi),
            identity,
            identity,
            UInt32(0)
        ))
    end

    return build_tlas(blas_array, instances)
end

# Note: TLAS(meshes::AbstractVector{<:GB.Mesh}) is defined below.

"""
    Base.eltype(tlas::TraversableTLAS)

Get the element type of primitives stored in the TLAS.  Returns the element
type of the first BLAS's primitives; the `primtype` it was constructed with
when it has no BLASes yet.
"""
function Base.eltype(tlas::TLAS)
    isempty(tlas.blas_storage) && return tlas.empty_primtype
    return eltype(tlas.blas_storage[1].primitives)
end

function Base.eltype(::StaticTLAS{NA, IA, BNA, BPA, DA}) where {NA, IA, BNA, BPA, DA}
    return eltype(BPA)
end

# ==============================================================================
# Convenience TLAS Constructor
# ==============================================================================

"""
    TLAS(meshes::AbstractVector{<:GeometryBasics.Mesh}; backend=KA.CPU()) -> (TLAS, Vector{TLASHandle})

Create a mutable TLAS from a vector of GB.Mesh objects.
Each mesh becomes a BLAS with a single instance at identity transform.

Returns the mutable TLAS and a vector of TLASHandles for later reference.

# Examples
```julia
tlas, handles = TLAS([floor_mesh, wall_mesh, sphere_mesh])
```
"""
function TLAS(meshes::AbstractVector{<:GeometryBasics.Mesh}; backend=KA.CPU())
    isempty(meshes) && error("Cannot create TLAS from empty mesh list")

    # Create mutable TLAS with the specified backend
    tlas = TLAS(backend)
    handles = TLASHandle[]

    # Push each mesh at identity transform
    for mesh in meshes
        h = push!(tlas, mesh)
        push!(handles, h)
    end

    # Sync to build the BVH structure
    sync!(tlas)

    return tlas, handles
end

"""
    n_instances(tlas::TraversableTLAS)

Return total number of *live* instance descriptors in the TLAS.

For a `TLAS`, instances `delete!`d but not yet compacted by `sync!` are
excluded; the count tracks what the next `sync!` will publish, not the
backing buffer length. `StaticTLAS` has no pending state, so it returns
`length(tlas.instances)` directly.
"""
n_instances(tlas::StaticTLAS) = length(tlas.instances)
function n_instances(tlas::TLAS)
    pending = 0
    for h in tlas.deleted_handles
        r = get(tlas.handle_to_range, h, nothing)
        r === nothing || (pending += length(r))
    end
    return length(tlas.instances) - pending
end

"""
    n_geometries(tlas::TraversableTLAS)

Return number of unique BLAS geometries in the TLAS.
"""
n_geometries(tlas::TLAS) = tlas.blas_array === nothing ? 0 : length(tlas.blas_array)
n_geometries(tlas::StaticTLAS) = length(tlas.blas_descriptors)

"""
    wait_for_gpu!(accel::AbstractAccel)

Block the CPU until the GPU has completed all prior work that could be
reading `accel` or its adapted form. Default implementation calls
`KA.synchronize` on `accel.backend`. Concrete types that carry their own
queue (e.g. `Mantle.HWTLAS`) override this to wait on the specific timeline.

Convenience only. The per-dispatch hot path does NOT call this; see `sync!`.
"""
function wait_for_gpu!(accel::AbstractAccel)
    KA.synchronize(accel.backend)
    return accel
end

# Export public API
export BLAS, BLASDescriptor, TLAS, StaticTLAS, TraversableTLAS, InstanceDescriptor, BVHNode2
export build_blas, build_tlas, closest_hit, any_hit, world_bound
export INVALID_NODE

# TLAS Handle API — the only user-facing mutation interface.
#
# Design contract: mutations write directly to the backing buffers
# (`tlas.instances` and the batch's records / `tlas.nodes`), set `dirty` or
# `transforms_dirty`, and return.  `sync!` is the single commit boundary that
# decides rebuild-vs-refit and runs it; `refit!` first copies the records,
# which a kernel may have written, into `tlas.instances`.  No staging, no caches keyed on `objectid(tlas)`, no
# global mutable state — every piece of mutable state lives on a TLAS instance
# and dies with it.
#
# `refit_tlas!` / `update_instance_transform!` / `update_instance_transforms!`
# are internal helpers; they must not be called directly by user code.
export TLASHandle
export n_instances, n_geometries, get_instance, get_instances
export update_transform!, update_transforms!, is_valid
