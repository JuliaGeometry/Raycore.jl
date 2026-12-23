# ==============================================================================
# Instanced BVH Tests
# ==============================================================================

using Test
using Raycore
using GeometryBasics
using StaticArrays
using LinearAlgebra
using KernelAbstractions
import Adapt

# Use qualified names to avoid conflicts with other packages
const RTriangle = Raycore.Triangle   # Conflicts with GeometryBasics.Triangle
const RBLAS = Raycore.BLAS           # Conflicts with LinearAlgebra.BLAS
const is_leaf = Raycore.is_leaf
const is_interior = Raycore.is_interior

# Host data on the suite's device, where the structures are built.
ondevice(x) = Adapt.adapt(test_backend(), x)

# A vector whose every read is bounds-checked, whatever `@inbounds` the caller
# wrote: an out-of-range read throws here instead of reading whatever memory
# follows, which on a device is undefined.
struct BoundsChecked{T, A <: AbstractVector{T}} <: AbstractVector{T}
    data::A
end
Base.size(v::BoundsChecked) = size(v.data)
Base.getindex(v::BoundsChecked, i::Integer) = v.data[i]

# One ray traced with cull mask `mask`, in a kernel on the structure's backend.
@kernel function masked_hit_kernel!(hits, distances, tlas, origin, direction, mask)
    hit, _, dist, _, _ = closest_hit(tlas, Ray(o = origin, d = direction), mask)
    hits[1] = hit
    distances[1] = dist
end

# One ray traced with `trace` (`closest_hit` or `any_hit`) and cull mask `mask`,
# in a kernel on the structure's backend: whether it hit, the distance, the
# fifth value, and the triangle.
@kernel function whole_hit_kernel!(out, tris, tlas, origin, direction, mask, trace)
    hit, tri, t, _, id = trace(tlas, Ray(o = origin, d = direction), mask)
    out[1] = (hit, t, id)
    tris[1] = tri
end

# `transparent_hits` of one ray, keeping `n` hits, in a kernel on the structure's backend.
@kernel function transparent_kernel!(out, tlas, ray, limit, n)
    out[1] = transparent_hits(tlas, ray, 0xff, n, limit)
end

# What `Raycore.traverse` hands its visitor along one ray, in a kernel on the
# structure's backend: the number of hits, and each one's distance and custom
# index in the arrays the visitor captures. `shorten` returns each hit's distance
# as the ray's far end; the walk stops after `stop_after` hits.
@kernel function visited_kernel!(counts, distances, customs, tlas, ray, mask, enters, stop_after, shorten)
    counts[1] = Raycore.traverse(Int32(0), tlas, ray, mask, enters) do n, t, u, v, instance, primitive, custom
        n += Int32(1)
        @inbounds distances[n] = t
        @inbounds customs[n] = custom
        (n, shorten ? t : ray.t_max, n >= stop_after)
    end
end

# A 2 x 2 square at height `z`, two triangles.
quad(z) = GeometryBasics.normal_mesh(GeometryBasics.Mesh(
    [Point3f(-1, -1, z), Point3f(1, -1, z), Point3f(1, 1, z), Point3f(-1, 1, z)],
    [GLTriangleFace(1, 2, 3), GLTriangleFace(1, 3, 4)]))

# Instance records written on the device, as a simulation would: record `i`
# gets `transforms[i]`, `ids[i]` and `mask`.
@kernel function write_records_kernel!(records, @Const(transforms), @Const(ids), mask)
    i = @index(Global)
    @inbounds records[i] = InstanceRecord(transforms[i], ids[i], mask)
end

@testset "Instanced BVH" begin

@testset "Morton Code Generation" begin
    # Test Morton code for known points
    p1 = Point3f(0.0, 0.0, 0.0)
    p2 = Point3f(1.0, 1.0, 1.0)
    p3 = Point3f(0.5, 0.5, 0.5)

    code1 = Raycore.morton_code_30bit(p1)
    code2 = Raycore.morton_code_30bit(p2)
    code3 = Raycore.morton_code_30bit(p3)

    @test code1 isa UInt32
    @test code2 isa UInt32
    @test code3 isa UInt32

    # Morton codes should order points along Z-curve
    @test code1 < code2
    @test code1 < code3 < code2
end

@testset "BLAS Construction - Single Triangle" begin
    # Create a single triangle
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        nothing
    )

    primitives = [tri]
    blas = build_blas(ondevice(primitives))

    @test blas isa RBLAS
    @test length(blas.nodes) == 1  # Single triangle = 1 node (leaf)
    @test length(blas.primitives) == 1
    root = Array(blas.nodes)[1]
    @test is_leaf(root)
    @test root.child1 == UInt32(1)  # Points to primitive 1
end

@testset "BLAS Construction - Multiple Triangles" begin
    # Create a simple quad (2 triangles)
    v1 = Point3f(0, 0, 0)
    v2 = Point3f(1, 0, 0)
    v3 = Point3f(1, 1, 0)
    v4 = Point3f(0, 1, 0)

    tri1 = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(1, 1)),
        nothing
    )

    tri2 = RTriangle(
        SVector(v1, v3, v4),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 1), Point2f(0, 1)),
        nothing
    )

    primitives = [tri1, tri2]
    blas = build_blas(ondevice(primitives))

    @test blas isa RBLAS
    @test length(blas.nodes) == 3  # 2 leaves + 1 interior = 3 nodes
    @test length(blas.primitives) == 2

    # Check root is interior node
    @test is_interior(Array(blas.nodes)[1])

    # Check root AABB contains all primitives
    root_aabb = blas.root_aabb
    @test root_aabb.p_min[1] ≈ 0.0f0
    @test root_aabb.p_min[2] ≈ 0.0f0
    @test root_aabb.p_max[1] ≈ 1.0f0
    @test root_aabb.p_max[2] ≈ 1.0f0
end

@testset "BLAS Type Stability" begin
    # Test type stability of build_blas
    v1 = Point3f(0, 0, 0)
    v2 = Point3f(1, 0, 0)
    v3 = Point3f(0, 1, 0)

    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        nothing
    )

    primitives = [tri]

    # build_blas should be type-stable
    result_type = @inferred build_blas(ondevice(primitives))
    @test result_type isa RBLAS
end

@testset "Transform Utilities" begin
    # Test point transformation
    identity = Mat4f(I)
    p = Point3f(1, 2, 3)
    p_transformed = Raycore.transform_point(identity, p)
    @test p_transformed ≈ p

    # Test translation
    translation = Mat4f(
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        5, 10, 15, 1
    )
    p_translated = Raycore.transform_point(translation, p)
    @test p_translated ≈ Point3f(6, 12, 18)

    # Test direction transformation (should ignore translation)
    v = Vec3f(1, 0, 0)
    v_transformed = Raycore.transform_direction(translation, v)
    @test v_transformed ≈ v

    # Test type stability
    @test (@inferred Raycore.transform_point(identity, p)) isa Point3f
    @test (@inferred Raycore.transform_direction(identity, v)) isa Vec3f
end

@testset "BVHNode2 Utilities" begin
    # Test leaf detection
    leaf_node = BVHNode2(
        Point3f(0), Point3f(1),
        Point3f(0), Point3f(0),
        INVALID_NODE, UInt32(5), INVALID_NODE
    )
    @test is_leaf(leaf_node)
    @test !is_interior(leaf_node)

    # Test interior detection
    interior_node = BVHNode2(
        Point3f(0), Point3f(1),
        Point3f(0), Point3f(1),
        UInt32(2), UInt32(3), INVALID_NODE
    )
    @test !is_leaf(interior_node)
    @test is_interior(interior_node)

    # Test AABB extraction
    aabb = Raycore.node_aabb(Raycore.TriangleLeaves(), interior_node, true)
    @test aabb isa Bounds3
    @test aabb.p_min == Point3f(0, 0, 0)
    @test aabb.p_max == Point3f(1, 1, 1)
end

@testset "AABB Utilities" begin
    # Test expand_bits
    @test Raycore.expand_bits(UInt32(0)) == UInt32(0)
    @test Raycore.expand_bits(UInt32(1)) isa UInt32

    # Test clz32
    @test Raycore.clz32(UInt32(0)) == Int32(32)
    @test Raycore.clz32(UInt32(1)) == Int32(31)
    @test Raycore.clz32(UInt32(0x80000000)) == Int32(0)
end

@testset "Delta Function (LCP)" begin
    # Test longest common prefix calculation
    codes = UInt32[0x00000001, 0x00000002, 0x00000004, 0x00000008]

    # Adjacent codes with different prefixes
    d1 = Raycore.delta(Int32(1), Int32(2), codes, Int32(4))
    d2 = Raycore.delta(Int32(2), Int32(3), codes, Int32(4))

    @test d1 isa Int32
    @test d2 isa Int32

    # Out of bounds should return -1
    d_oob = Raycore.delta(Int32(1), Int32(10), codes, Int32(4))
    @test d_oob == Int32(-1)
end

# ==============================================================================
# TLAS Construction Tests
# ==============================================================================

@testset "TLAS Construction - Single Instance" begin
    # Create a single triangle as BLAS
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )

    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)
    instances = [InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0))]

    tlas = build_tlas([blas], instances)

    @test tlas isa Raycore.StaticTLAS
    @test length(tlas.instances) == 1
    @test length(tlas.blas_descriptors) == 1
    @test length(tlas.nodes) == 1  # Single instance = 1 node (leaf)
end

@testset "TLAS Construction - Multiple Instances" begin
    # Create a triangle BLAS
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )

    blas = build_blas(ondevice([tri]))

    # Create two instances with different transforms
    identity = Mat4f(I)
    translation = Mat4f(
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        5, 0, 0, 1
    )
    inv_translation = Mat4f(inv(translation))

    instances = [
        InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0)),
        InstanceDescriptor(UInt32(1), UInt32(2), translation, inv_translation, UInt32(0))
    ]

    tlas = build_tlas([blas], instances)

    @test tlas isa Raycore.StaticTLAS
    @test length(tlas.instances) == 2
    @test length(tlas.blas_descriptors) == 1
    @test length(tlas.nodes) == 3  # 2 leaves + 1 interior = 3 nodes

    # World bound should encompass both instances
    wb = world_bound(tlas)
    @test wb.p_min[1] ≈ 0.0f0
    @test wb.p_max[1] ≈ 6.0f0  # Original + translated
end

# ==============================================================================
# TLAS Ray Intersection Tests
# ==============================================================================

@testset "TLAS closest_hit - Basic" begin
    # Create a unit triangle in XY plane at z=0
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(42)
    )

    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)
    instances = [InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0))]
    tlas = build_tlas([blas], instances)

    # Ray pointing down at center of triangle
    ray = Ray(o=Point3f(0.25, 0.25, 1.0), d=Vec3f(0, 0, -1))
    hit, prim, dist, bary, inst_id = traced(closest_hit, tlas, ray)

    @test hit == true
    @test dist ≈ 1.0f0
    @test prim.metadata == UInt32(42)

    # Ray missing the triangle
    ray_miss = Ray(o=Point3f(2, 2, 1.0), d=Vec3f(0, 0, -1))
    hit_miss, _, _, _, _ = traced(closest_hit, tlas, ray_miss)
    @test hit_miss == false
end

@testset "TLAS closest_hit - Transformed Instance" begin
    # Create a unit triangle
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )

    blas = build_blas(ondevice([tri]))

    # Translate instance by (10, 0, 0)
    translation = Mat4f(
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        10, 0, 0, 1
    )
    inv_translation = Mat4f(inv(translation))
    instances = [InstanceDescriptor(UInt32(1), UInt32(1), translation, inv_translation, UInt32(0))]

    tlas = build_tlas([blas], instances)

    # Ray at original position should miss
    ray_miss = Ray(o=Point3f(0.25, 0.25, 1.0), d=Vec3f(0, 0, -1))
    hit_miss, _, _, _, _ = traced(closest_hit, tlas, ray_miss)
    @test hit_miss == false

    # Ray at translated position should hit
    ray_hit = Ray(o=Point3f(10.25, 0.25, 1.0), d=Vec3f(0, 0, -1))
    hit, _, dist, _, _ = traced(closest_hit, tlas, ray_hit)
    @test hit == true
    @test dist ≈ 1.0f0
end

@testset "TLAS closest_hit - Multiple Instances (Closest Selection)" begin
    # Create a unit triangle
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )

    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)

    # Two instances: one at z=0, one at z=-5 (further from camera)
    translate_back = Mat4f(
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, -5, 1
    )
    inv_translate_back = Mat4f(inv(translate_back))

    instances = [
        InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0)),
        InstanceDescriptor(UInt32(1), UInt32(2), translate_back, inv_translate_back, UInt32(0))
    ]

    tlas = build_tlas([blas], instances)

    # Ray should hit the closer one (z=0)
    ray = Ray(o=Point3f(0.25, 0.25, 1.0), d=Vec3f(0, 0, -1))
    hit, _, dist, _, inst_id = traced(closest_hit, tlas, ray)

    @test hit == true
    @test dist ≈ 1.0f0  # Distance to z=0 plane
    @test inst_id == UInt32(1)  # First instance
end

@testset "TLAS any_hit - Basic" begin
    # Create a unit triangle
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )

    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)
    instances = [InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0))]
    tlas = build_tlas([blas], instances)

    # Ray hitting triangle
    ray = Ray(o=Point3f(0.25, 0.25, 1.0), d=Vec3f(0, 0, -1))
    hit, _, _, _, _ = traced(any_hit, tlas, ray)
    @test hit == true

    # Ray missing triangle
    ray_miss = Ray(o=Point3f(2, 2, 1.0), d=Vec3f(0, 0, -1))
    hit_miss, _, _, _, _ = traced(any_hit, tlas, ray_miss)
    @test hit_miss == false
end

@testset "TLAS - an empty structure is traced without reading a node" begin
    # A TLAS with no instances has no nodes, and the traversal started at node 1
    # regardless: a read past the end of an empty array, under `@inbounds`. On the
    # host it read whatever followed; on lavapipe a ray against the drained TLAS of
    # the stress suite never finished. Built on the device, its arrays read back to
    # the host, where every read is checked.
    tlas = Raycore.TLAS(test_backend())
    sync!(tlas)
    st = tlas.static_tlas
    checked = Raycore.StaticTLAS(BoundsChecked(Array(st.nodes)), BoundsChecked(Array(st.instances)),
                                 BoundsChecked(Array(st.all_blas_nodes)), BoundsChecked(Array(st.all_blas_prims)),
                                 BoundsChecked(Array(st.blas_descriptors)), st.root_aabb)
    ray = Ray(o = Point3f(0, 0, 5), d = Vec3f(0, 0, -1))
    @test !closest_hit(checked, ray)[1]
    @test !any_hit(checked, ray)[1]
end

@testset "TLAS - a hidden instance is not hit" begin
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )
    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)
    back = Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -5, 1)
    # The front instance hidden: the ray passes it and meets the one behind.
    instances = [
        InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, Raycore.INSTANCE_HIDDEN),
        InstanceDescriptor(UInt32(1), UInt32(2), back, Mat4f(inv(back)), UInt32(0))
    ]
    tlas = build_tlas([blas], instances)
    ray = Ray(o=Point3f(0.25, 0.25, 1.0), d=Vec3f(0, 0, -1))
    hit, _, dist, _, inst_id = traced(closest_hit, tlas, ray)
    @test hit
    @test dist ≈ 6.0f0
    @test inst_id == UInt32(2)
    # Only the hidden one in the ray's way: nothing is hit.
    only_front = build_tlas([blas], instances[1:1])
    @test !traced(closest_hit, only_front, ray)[1]
    @test !traced(any_hit, only_front, ray)[1]
end

@testset "TLAS - a ray sees an instance only through a common mask bit" begin
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )
    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)
    back = Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -5, 1)
    # The front instance has mask 0x01, the one behind it 0x02.
    instances = [
        InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0), UInt32(0x01)),
        InstanceDescriptor(UInt32(1), UInt32(2), back, Mat4f(inv(back)), UInt32(0), UInt32(0x02))
    ]
    tlas = build_tlas([blas], instances)
    ray = Ray(o=Point3f(0.25, 0.25, 1.0), d=Vec3f(0, 0, -1))
    for trace in (closest_hit, any_hit)
        # The two-argument form is mask 0xff and sees both: the nearer one for
        # `closest_hit`, either for `any_hit`.
        @test traced(trace, tlas, ray)[1]
        hit, _, dist, _, inst = traced(trace, tlas, ray, 0x01)
        @test hit && dist ≈ 1.0f0 && inst == UInt32(1)
        hit, _, dist, _, inst = traced(trace, tlas, ray, UInt32(0x02))
        @test hit && dist ≈ 6.0f0 && inst == UInt32(2)
        @test !traced(trace, tlas, ray, 0x04)[1]
        # Only the low 8 bits count, as on the hardware structures.
        @test !traced(trace, tlas, ray, 0x100)[1]
    end
    @test traced(closest_hit, tlas, ray)[3] ≈ 1.0f0
end

@testset "TLAS - push! takes an instance mask, refit! takes rewritten instances" begin
    backend = test_backend()
    tlas = Raycore.TLAS(backend)
    mesh = GeometryBasics.normal_mesh(Rect3f(Point3f(-1), Vec3f(2)))
    h = push!(tlas, mesh, Mat4f(I); instance_mask = 0x04)
    sync!(tlas)
    static = tlas.static_tlas
    # (hit, distance) of one ray down the z axis, traced where the structure lives.
    function trace(mask)
        hits, distances = KA.zeros(backend, Bool, 1), KA.zeros(backend, Float32, 1)
        masked_hit_kernel!(backend)(hits, distances, tlas.static_tlas, Point3f(0, 0, 5),
                                    Vec3f(0, 0, -1), mask; ndrange = 1)
        KA.synchronize(backend)
        return Array(hits)[1], Array(distances)[1]
    end
    @test trace(0x04)[1]
    @test !trace(0x03)[1]
    # Move the instance by rewriting its record, as a kernel would, and refit.
    moved = Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -2, 1)
    copyto!(instance_buffer(tlas, h), [InstanceRecord(moved, UInt32(0), UInt32(0x04))])
    @test Raycore.refit!(tlas) === tlas
    @test tlas.static_tlas === static          # refit in place
    hit, dist = trace(0x04)
    @test hit && dist ≈ 6.0f0                  # the top face moved from z = 1 to z = -1
    # The mask survives a transform update, which rebuilds each descriptor.
    Raycore.update_transforms!(tlas, h, [Mat4f(I)])
    sync!(tlas)
    @test only(Array(tlas.instances)).mask == UInt32(0x04)
end

@testset "TLAS - no ray hits an instance whose transform has no inverse" begin
    scaled(x, y, z) = Mat4f(x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1)
    @testset "$name" for (name, singular) in ("scale zero" => scaled(0, 0, 0), "flat" => scaled(1, 1, 0),
                                              "too small to invert" => scaled(1f-20, 1f-20, 1f-20))
        # The only instance: with others, the tree can cull it before a ray gets there.
        tlas = Raycore.TLAS(test_backend())
        h = push!(tlas, quad(0), singular; instance_mask = 0x04)
        ray = Ray(o = Point3f(0.25, 0.1, 1), d = Vec3f(0, 0, -1))
        hits(trace) = traced(trace, sync!(tlas).static_tlas, ray)[1]
        @test !hits(closest_hit) && !hits(any_hit)
        # It is hit once its transform has an inverse, with the mask it was pushed with.
        update_transform!(tlas, h, scaled(1, 1, 1))
        @test hits(closest_hit) && hits(any_hit)
        @test only(Array(tlas.instances)).mask == 0x04
        # The same for transforms and for records a kernel writes.
        Raycore.update_transforms!(tlas, h, [singular])
        @test !hits(closest_hit) && !hits(any_hit)
        copyto!(instance_buffer(tlas, h), [InstanceRecord(scaled(1, 1, 1), UInt32(0), UInt32(0x04))])
        Raycore.refit!(tlas)
        @test hits(closest_hit) && hits(any_hit)
    end
end

@testset "TLAS - the hit a hardware structure returns, records a kernel writes" begin
    # What `Mantle.HWTLAS` returns, asserted here on the software structure and
    # compared with the hardware one ray by ray in Mantle's
    # `test_tlas_same_hit.jl`: the triangle in world space, the custom index.
    backend = test_backend()
    tri_mesh(z) = GeometryBasics.normal_mesh(GeometryBasics.Mesh(
        [Point3f(0, 0, z), Point3f(1, 0, z), Point3f(0, 1, z)], [GLTriangleFace(1, 2, 3)]))
    # Scale x by 2, move to (x, y): the vertices move, the normal stays +z.
    at(x, y) = Mat4f(2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, 0, 1)
    tlas = Raycore.TLAS(backend)
    h1 = push!(tlas, tri_mesh(0f0), [at(10, 0), at(20, 0)]; instance_ids = UInt32[101, 102])
    # An id past 24 bits: a hit reports its low 24, as a hardware record holds.
    h2 = push!(tlas, tri_mesh(-1f0), at(30, 0); instance_id = UInt32(0x01000005))
    h3 = push!(tlas, tri_mesh(0f0), at(80, 0); instance_id = UInt32(7))
    set_visible!(tlas, h3, false)
    sync!(tlas)

    function shoot(x, y; mask = 0xff, trace = closest_hit)
        out = Adapt.adapt(backend, [(false, 0f0, UInt32(99))])
        tris = Adapt.adapt(backend, [Raycore.empty_triangle(Raycore.Triangle{UInt32})])
        whole_hit_kernel!(backend)(out, tris, tlas.static_tlas, Point3f(x, y, 5), Vec3f(0, 0, -1),
                                   UInt32(mask), trace; ndrange = 1)
        KA.synchronize(backend)
        hit, t, id = only(Array(out))
        return (; hit, t, id, tri = only(Array(tris)))
    end

    for trace in (closest_hit, any_hit)
        r = shoot(20.5, 0.25; trace)
        @test r.hit && r.t ≈ 5f0 && r.id == UInt32(102)
        @test all(r.tri.vertices .≈ [Point3f(20, 0, 0), Point3f(22, 0, 0), Point3f(20, 1, 0)])
        @test all(n -> Vec3f(n) ≈ Vec3f(0, 0, 1), r.tri.normals)
        r = shoot(30.5, 0.25; trace)
        @test r.hit && r.t ≈ 6f0 && r.id == UInt32(5)
        @test all(r.tri.vertices .≈ [Point3f(30, 0, -1), Point3f(32, 0, -1), Point3f(30, 1, -1)])
        r = shoot(100, 100; trace)
        @test !r.hit && r.id == UInt32(0)
    end
    @test !shoot(80.5, 0.25).hit      # hidden

    # The records `push!` made, one per instance.
    @test Array(instance_buffer(tlas, h1)) ==
          [InstanceRecord(at(10, 0), UInt32(101), UInt32(0xff)), InstanceRecord(at(20, 0), UInt32(102), UInt32(0xff))]
    @test Array(instance_buffer(tlas, h3)) == [InstanceRecord(at(80, 0), UInt32(7), UInt32(0xff))]

    # A kernel writes new transforms, ids and a mask into h1's records: the
    # structure takes them at `refit!`, not before.
    write_records_kernel!(backend)(instance_buffer(tlas, h1),
                                   Adapt.adapt(backend, Raycore.mat4_to_mat3x4.([at(40, 0), at(50, 0)])),
                                   Adapt.adapt(backend, UInt32[201, 202]), UInt32(0x02); ndrange = 2)
    KA.synchronize(backend)
    @test shoot(20.5, 0.25).hit
    static = tlas.static_tlas
    @test Raycore.refit!(tlas) === tlas
    @test tlas.static_tlas === static           # refit in place
    @test !shoot(20.5, 0.25).hit                # nothing left at the old place
    r = shoot(50.5, 0.25)
    @test r.hit && r.id == UInt32(202) && r.tri.vertices[1] ≈ Point3f(50, 0, 0)
    @test shoot(40.5, 0.25).id == UInt32(201)
    @test !shoot(40.5, 0.25; mask = 0x01).hit   # the mask the kernel wrote
    @test shoot(40.5, 0.25; mask = 0x02).hit
    @test !shoot(80.5, 0.25).hit                # a refit keeps an instance hidden

    # A host transform update writes the records too, keeping id and mask.
    update_transforms!(tlas, h1, [at(60, 0), at(70, 0)])
    @test Array(instance_buffer(tlas, h1)) ==
          [InstanceRecord(at(60, 0), UInt32(201), UInt32(0x02)), InstanceRecord(at(70, 0), UInt32(202), UInt32(0x02))]
    sync!(tlas)
    @test shoot(70.5, 0.25).id == UInt32(202)
    # ...so a refit after it does not put the instances back.
    Raycore.refit!(tlas)
    @test shoot(70.5, 0.25).id == UInt32(202)
    # The position forms write the records as well: one instance, or a whole
    # batch by its range; a range that splits a batch is refused.
    first1 = first(tlas.handle_to_range[h1])
    Raycore.update_instance_transform!(tlas, first1 + 1, at(75, 0))
    @test Array(instance_buffer(tlas, h1))[2] == InstanceRecord(at(75, 0), UInt32(202), UInt32(0x02))
    Raycore.update_instance_transforms!(tlas, [at(60, 0), at(70, 0)], 2, first1)
    @test Array(instance_buffer(tlas, h1))[2] == InstanceRecord(at(70, 0), UInt32(202), UInt32(0x02))
    @test_throws ArgumentError Raycore.update_instance_transforms!(tlas, [at(60, 0)], 1, first1)
    Raycore.refit!(tlas)
    @test shoot(70.5, 0.25).id == UInt32(202)

    # The records of a deleted handle go with it; the others still name their
    # own instances once the structure has compacted around the hole.
    delete!(tlas, h1)
    @test_throws ArgumentError instance_buffer(tlas, h1)
    sync!(tlas)
    copyto!(instance_buffer(tlas, h2), [InstanceRecord(at(90, 0), UInt32(55), UInt32(0xff))])
    Raycore.refit!(tlas)
    r = shoot(90.5, 0.25)
    @test r.hit && r.t ≈ 6f0 && r.id == UInt32(55)
    @test !shoot(70.5, 0.25).hit
    @test !shoot(80.5, 0.25).hit
    @test_throws ArgumentError instance_buffer(tlas, Raycore.TLASHandle(UInt32(999)))
end

@testset "TLAS - transparent_hits records what is not opaque" begin
    # Six see-through layers and an opaque floor under them, pushed out of order:
    # what a shadow ray through foliage onto the ground meets.
    backend = test_backend()
    tlas = Raycore.TLAS(backend)
    layers = Dict(z => push!(tlas, quad(Float32(z)), Mat4f(I); instance_id = UInt32(10 + z), opaque = false)
                  for z in (2, 5, 0, 3, 1, 4))
    push!(tlas, quad(-3f0), Mat4f(I); instance_id = UInt32(99))
    sync!(tlas)

    function shoot(; t_min = 0f0, t_max = 12f0, limit = 10, keep = 4)
        out = Adapt.adapt(backend, [TransparentHits{keep}()])
        transparent_kernel!(backend)(out, tlas.static_tlas, Raycore.Ray(o = Point3f(0.1, 0.2, 10), d = Vec3f(0, 0, -1),
                                                                         t_min = t_min, t_max = t_max),
                                     limit, Val(keep); ndrange = 1)
        KA.synchronize(backend)
        return only(Array(out))
    end
    kept(th) = [(h.t, h.custom) for h in th.hits[1:min(th.count, length(th.hits))]]

    th = shoot()                              # down to z = -2: the floor is past the end
    @test !th.blocked && th.count >= 4        # four kept; there may be more
    @test kept(th) == [(5f0, 15), (6f0, 14), (7f0, 13), (8f0, 12)]
    @test all(h -> h.kind == Raycore.HIT_TRIANGLE, th.hits)
    th = shoot(t_min = nextfloat(8f0))       # on from the last kept hit
    @test !th.blocked && kept(th) == [(9f0, 11), (10f0, 10)]
    @test shoot(t_max = 20f0).blocked         # the floor
    @test shoot(limit = 3).blocked            # four layers are more than three
    # One kept: whether anything see-through lies on the way at all, on every
    # structure (the software walk counts only the hits it keeps). What Hikari's
    # shading asks of a shadow ray before it queues one for the whole trace.
    th = shoot(keep = 1, limit = typemax(UInt32))
    @test !th.blocked && th.count >= 1 && kept(th)[1:1] == [(5f0, 15)]
    @test shoot(keep = 1, limit = typemax(UInt32), t_max = 20f0).blocked
    th = shoot(keep = 1, limit = typemax(UInt32), t_max = 4f0)
    @test !th.blocked && th.count == 0
    # Closest hits stop at the top layer, see-through or not.
    out = Adapt.adapt(backend, [(false, 0f0, UInt32(99))])
    tris = Adapt.adapt(backend, [Raycore.empty_triangle(Raycore.Triangle{UInt32})])
    whole_hit_kernel!(backend)(out, tris, tlas.static_tlas, Point3f(0.1, 0.2, 10), Vec3f(0, 0, -1),
                               UInt32(0xff), closest_hit; ndrange = 1)
    KA.synchronize(backend)
    @test only(Array(out)) == (true, 5f0, UInt32(15))

    # Made opaque, a layer stops the ray; made see-through again, it is recorded.
    @test set_opaque!(tlas, layers[2], true)
    @test shoot().blocked
    @test set_opaque!(tlas, layers[2], false)
    @test !shoot().blocked
    delete!(tlas, layers[2])
    @test !set_opaque!(tlas, layers[2], true)
end

@testset "TLAS - traverse hands every hit to its visitor" begin
    # Six layers and a floor under them, pushed out of order. The ray goes
    # straight down and crosses one triangle of each.
    backend = test_backend()
    tlas = Raycore.TLAS(backend)
    for z in (2, 5, 0, 3, 1, 4)
        push!(tlas, quad(Float32(z)), Mat4f(I); instance_id = UInt32(10 + z))
    end
    push!(tlas, quad(-3f0), Mat4f(I); instance_id = UInt32(99), instance_mask = 0x02)
    sync!(tlas)

    # `(distance, custom index)` of every hit the visitor was given, in the walk's order.
    function visited(; t_min = 0f0, t_max = 20f0, mask = 0xff, enters = inst -> true,
                     stop_after = typemax(Int32), shorten = false)
        counts = Adapt.adapt(backend, Int32[0])
        distances = Adapt.adapt(backend, zeros(Float32, 8))
        customs = Adapt.adapt(backend, zeros(UInt32, 8))
        ray = Raycore.Ray(o = Point3f(0.1, 0.2, 10), d = Vec3f(0, 0, -1), t_min = t_min, t_max = t_max)
        visited_kernel!(backend)(counts, distances, customs, tlas.static_tlas, ray, mask, enters,
                                 Int32(stop_after), shorten; ndrange = 1)
        KA.synchronize(backend)
        n = only(Array(counts))
        return collect(zip(Array(distances)[1:n], Array(customs)[1:n]))
    end
    layers = [(5f0, 15), (6f0, 14), (7f0, 13), (8f0, 12), (9f0, 11), (10f0, 10)]
    floor = (13f0, 99)

    @test sort(visited()) == [layers; floor]
    # The ray's own range bounds the walk at both ends.
    @test sort(visited(t_max = 12f0)) == layers
    @test sort(visited(t_min = 7.5f0)) == [layers[4:6]; floor]
    # The cull mask and `enters` each leave instances out.
    @test sort(visited(mask = 0x01)) == layers
    @test isempty(visited(mask = 0x00))
    @test sort(visited(enters = inst -> inst.instance_id > UInt32(12))) == [layers[1:3]; floor]
    # A returned `t_max` is the ray's far end from then on: with each hit's own
    # distance, no later hit is farther, and the last one is the closest.
    shortened = visited(shorten = true)
    @test issorted(first.(shortened); rev = true) && last(shortened) == layers[1]
    # `done` ends the walk.
    @test length(visited(stop_after = 1)) == 1
    @test length(visited(stop_after = 3)) == 3
end

@testset "TLAS - set_visible! keeps the instance" begin
    tlas = Raycore.TLAS(test_backend())
    mesh = GeometryBasics.normal_mesh(Sphere(Point3f(0), 1f0))
    h = push!(tlas, mesh, Mat4f(I))
    sync!(tlas)
    hidden(t) = Raycore.is_hidden(only(Raycore.get_instances(t, h)))
    @test !hidden(tlas)
    @test set_visible!(tlas, h, false)
    @test hidden(tlas)
    @test Raycore.n_instances(tlas) == 1
    @test set_visible!(tlas, h, true)
    @test !hidden(tlas)
    delete!(tlas, h)
    @test !set_visible!(tlas, h, true)
end

# ==============================================================================
# GB.Mesh TLAS API Tests
# ==============================================================================

# Helper to create a GB.Mesh with normals
function make_test_mesh(verts, normals)
    faces = [GLTriangleFace(1, 2, 3)]
    GeometryBasics.mesh(verts, faces; normal=normals)
end

@testset "TLASHandle and n_instances" begin
    mesh1 = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )
    mesh2 = make_test_mesh(
        [Point3f(5, 0, 0), Point3f(6, 0, 0), Point3f(5, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    tlas, handles = TLAS([mesh1, mesh2]; backend = test_backend())

    @test length(handles) == 2
    @test handles[1] isa TLASHandle
    @test handles[2] isa TLASHandle

    count1 = n_instances(tlas, handles[1])
    count2 = n_instances(tlas, handles[2])

    @test count1 == 1
    @test count2 == 1
    @test is_valid(tlas, handles[1])
    @test is_valid(tlas, handles[2])
end

@testset "TLAS with multi-transform push!" begin
    mesh1 = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )
    mesh2 = make_test_mesh(
        [Point3f(5, 0, 0), Point3f(6, 0, 0), Point3f(5, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    # Use multi-transform push! for mesh1 (instancing)
    transforms = [
        Mat4f(I),
        Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1)
    ]

    tlas = Raycore.TLAS(test_backend())
    h1 = push!(tlas, mesh1, transforms)
    h2 = push!(tlas, mesh2)
    sync!(tlas)

    @test n_geometries(tlas) == 2  # 2 unique BLAS
    @test n_instances(tlas) == 3   # 2 + 1 = 3 instance descriptors

    @test n_instances(tlas, h1) == 2  # First handle has 2 instances
    @test n_instances(tlas, h2) == 1  # Second handle has 1 instance
end

@testset "TLAS from GB.Mesh Vector" begin
    mesh1 = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )
    mesh2 = make_test_mesh(
        [Point3f(5, 0, 0), Point3f(6, 0, 0), Point3f(5, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    tlas, handles = TLAS([mesh1, mesh2]; backend = test_backend())

    @test n_geometries(tlas) == 2
    @test n_instances(tlas) == 2
    @test length(handles) == 2
end

@testset "Face analysis with sparse triangle metadata" begin
    meshes = [normal_mesh(Tesselation(Sphere(Point3f(x, 0, 0), 0.5f0), 6))
              for x in (-0.55f0, 0.55f0)]
    tlas = TLAS(meshes, (mesh, face) -> UInt32(100 * mesh + face))
    n = length(tlas.all_blas_prims)
    @test maximum(triangle.metadata for triangle in tlas.all_blas_prims) > n

    factors = view_factors(tlas; rays_per_triangle=20)
    @test size(factors) == (n, n)
    @test all(iszero, diag(factors))

    direction = Vec3f(0, 0, -1)
    hits = Raycore.hits_from_grid(tlas, direction; grid_size=10)
    illumination = get_illumination(tlas, direction; grid_size=10)
    @test length(illumination) == n
    @test sum(illumination) == count(hit -> hit.hit, hits) > 0
end

# ==============================================================================
# Dynamic Update Tests
# ==============================================================================

@testset "update_transform! (single instance)" begin
    mesh = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    tlas, handles = TLAS([mesh]; backend = test_backend())

    new_transform = Mat4f(
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        10, 0, 0, 1
    )
    update_transform!(tlas, handles[1], new_transform)

    # TLAS stores transforms as Mat3x4f (Vulkan row-major 3×4); compare in
    # that form, since `≈` between SMatrix{4,3} and SMatrix{4,4} would
    # throw on size mismatch.
    @test get_instance(tlas, handles[1]).transform ≈ Raycore.mat4_to_mat3x4(new_transform)
end

@testset "update_transforms! (multiple instances)" begin
    mesh = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    # Create with 3 transforms using multi-transform push!
    initial_transforms = [Mat4f(I), Mat4f(I), Mat4f(I)]
    tlas = Raycore.TLAS(test_backend())
    h = push!(tlas, mesh, initial_transforms)
    sync!(tlas)
    handles = [h]

    # Update all transforms
    new_transforms = [
        Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1),
        Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1),
        Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0, 1)
    ]
    update_transforms!(tlas, handles[1], new_transforms)

    instances = get_instances(tlas, handles[1])
    for (i, inst) in enumerate(instances)
        @test inst.transform ≈ Raycore.mat4_to_mat3x4(new_transforms[i])
    end
end

@testset "push! GB.Mesh" begin
    mesh1 = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )
    mesh2 = make_test_mesh(
        [Point3f(5, 0, 0), Point3f(6, 0, 0), Point3f(5, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    tlas, handles = TLAS([mesh1]; backend = test_backend())

    @test n_geometries(tlas) == 1
    @test n_instances(tlas) == 1

    # Add new mesh using push! + sync!
    new_handle = push!(tlas, mesh2)
    sync!(tlas)

    @test n_geometries(tlas) == 2
    @test n_instances(tlas) == 2
    @test new_handle isa TLASHandle
end

@testset "delete! and sync!" begin
    mesh1 = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )
    mesh2 = make_test_mesh(
        [Point3f(5, 0, 0), Point3f(6, 0, 0), Point3f(5, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    tlas, handles = TLAS([mesh1, mesh2]; backend = test_backend())

    @test n_instances(tlas) == 2
    @test is_valid(tlas, handles[1])
    @test is_valid(tlas, handles[2])

    deleted = delete!(tlas, handles[1])
    @test deleted == true

    @test !is_valid(tlas, handles[1])

    sync!(tlas)

    @test n_instances(tlas) == 1
    @test is_valid(tlas, handles[2])
end

# ==============================================================================
# Type Stability Tests for TLAS
# ==============================================================================

@testset "TLAS Type Stability" begin
    # Create triangle with concrete metadata type
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )

    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)
    instances = [InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0))]
    tlas = build_tlas([blas], instances)

    ray = Ray(o=Point3f(0.25, 0.25, 1.0), d=Vec3f(0, 0, -1))

    # The inferred result is concrete, and what a kernel computes has that type.
    T = Base.promote_op(closest_hit, typeof(tlas), typeof(ray))
    @test T == Tuple{Bool, RTriangle{UInt32}, Float32, SVector{3, Float32}, UInt32}
    @test traced(closest_hit, tlas, ray) isa T
    T_any = Base.promote_op(any_hit, typeof(tlas), typeof(ray))
    @test isconcretetype(T_any) && fieldtype(T_any, 1) === Bool
    @test traced(any_hit, tlas, ray) isa T_any
end

@testset "TLAS eltype" begin
    # Verify eltype returns the correct triangle type without indexing into arrays
    v1, v2, v3 = Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)
    tri = RTriangle(
        SVector(v1, v2, v3),
        SVector(Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)),
        SVector(Vec3f(0), Vec3f(0), Vec3f(0)),
        SVector(Point2f(0, 0), Point2f(1, 0), Point2f(0, 1)),
        UInt32(1)
    )

    blas = build_blas(ondevice([tri]))
    identity = Mat4f(I)
    instances = [InstanceDescriptor(UInt32(1), UInt32(1), identity, identity, UInt32(0))]
    tlas = build_tlas([blas], instances)

    @test eltype(tlas) == RTriangle{UInt32}
end

@testset "n_instances and n_geometries" begin
    mesh = make_test_mesh(
        [Point3f(0, 0, 0), Point3f(1, 0, 0), Point3f(0, 1, 0)],
        [Normal3f(0, 0, 1), Normal3f(0, 0, 1), Normal3f(0, 0, 1)]
    )

    # 5 instances of same geometry using multi-transform push!
    transforms = [Mat4f(I) for _ in 1:5]
    tlas = Raycore.TLAS(test_backend())
    push!(tlas, mesh, transforms)
    sync!(tlas)

    @test n_geometries(tlas) == 1
    @test n_instances(tlas) == 5
end

end # main testset "Instanced BVH"

# ==============================================================================
# KernelAbstractions Dynamic Scene Tests (the backend under test)
# ==============================================================================

# Load packages at top-level (required for KA.@kernel macro)
import KernelAbstractions as KA
using KernelAbstractions: @index, @Const
import Adapt

# ===========================================================================
# Kernel definitions - at top-level so KA.@kernel macro works
# ===========================================================================

# Kernel 1: Basic closest_hit - returns hit/distance
KA.@kernel function closest_hit_kernel!(hits, distances, tlas, origins, directions)
    i = @index(Global, Linear)
    @inbounds begin
        ray = Ray(o=origins[i], d=directions[i])
        hit, _, dist, _, _ = closest_hit(tlas, ray)
        hits[i] = hit
        distances[i] = dist
    end
end

# Kernel 2: any_hit for shadow/occlusion testing
KA.@kernel function any_hit_kernel!(hits, tlas, origins, directions)
    i = @index(Global, Linear)
    @inbounds begin
        ray = Ray(o=origins[i], d=directions[i])
        hit, _, _, _, _ = any_hit(tlas, ray)
        hits[i] = hit
    end
end

# Kernel 3: closest_hit with instance ID retrieval
KA.@kernel function closest_hit_instance_id_kernel!(hits, distances, instance_ids, tlas, origins, directions)
    i = @index(Global, Linear)
    @inbounds begin
        ray = Ray(o=origins[i], d=directions[i])
        hit, _, dist, _, inst_id = closest_hit(tlas, ray)
        hits[i] = hit
        distances[i] = dist
        instance_ids[i] = inst_id
    end
end

# Kernel 4: closest_hit with primitive metadata retrieval
KA.@kernel function closest_hit_metadata_kernel!(hits, metadata_out, tlas, origins, directions)
    i = @index(Global, Linear)
    @inbounds begin
        ray = Ray(o=origins[i], d=directions[i])
        hit, prim, _, _, _ = closest_hit(tlas, ray)
        hits[i] = hit
        # Only access metadata if hit
        metadata_out[i] = hit ? prim.metadata : UInt32(0)
    end
end

# Kernel 5: closest_hit with barycentric coordinates
KA.@kernel function closest_hit_bary_kernel!(hits, barys, tlas, origins, directions)
    i = @index(Global, Linear)
    @inbounds begin
        ray = Ray(o=origins[i], d=directions[i])
        hit, _, _, bary, _ = closest_hit(tlas, ray)
        hits[i] = hit
        barys[i] = bary
    end
end

# Kernel 6: Batch trace with all outputs (stress test)
KA.@kernel function full_trace_kernel!(hits, distances, instance_ids, metadata_out, barys, tlas, origins, directions)
    i = @index(Global, Linear)
    @inbounds begin
        ray = Ray(o=origins[i], d=directions[i])
        hit, prim, dist, bary, inst_id = closest_hit(tlas, ray)
        hits[i] = hit
        distances[i] = dist
        instance_ids[i] = inst_id
        metadata_out[i] = hit ? prim.metadata : UInt32(0)
        barys[i] = bary
    end
end

# GPU kernel compilation is incompatible with --check-bounds=yes (Pkg.test default)
# because bounds checking injects error-throwing paths that can't compile to SPIR-V.
# Use: Pkg.test("Raycore"; julia_args=`--check-bounds=auto`)
if Base.JLOptions().check_bounds == 1  # 1 = --check-bounds=yes
    @testset "KernelAbstractions Dynamic Scenes" begin
        @test_broken false  # skipped: --check-bounds=yes is incompatible with GPU kernel compilation
    end
else
@testset "KernelAbstractions Dynamic Scenes" begin
    cl_backend = test_backend()

    # Helper to create a simple GB.Mesh
    function make_triangle_mesh(offset::Vec3f=Vec3f(0, 0, 0))
        verts = [
            Point3f(0, 0, 0) + offset,
            Point3f(1, 0, 0) + offset,
            Point3f(0, 1, 0) + offset
        ]
        norms = fill(Normal3f(0, 0, 1), 3)
        faces = [GLTriangleFace(1, 2, 3)]
        return GeometryBasics.mesh(verts, faces; normal=norms)
    end

    @testset "TLAS adapt moves the nodes onto the backend" begin
        mesh = make_triangle_mesh()
        tlas, handles = TLAS([mesh]; backend=cl_backend)

        # GPU-first: adapt must put the storage where the kernels run.
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        @test cl_tlas isa Raycore.StaticTLAS
        # `get_backend`, not a named array type. This asserted `isa LavaArray`,
        # which is a driver type — so the whole branch errored the first time
        # the suite ran on anything else. What is being claimed is where the
        # storage LIVES, and that is the portable way to ask it.
        #
        # A device array is not isbits on the host; KA converts the pointer at
        # launch, and the kernel tests below are what prove that end works.
        @test KA.get_backend(cl_tlas.nodes) == cl_backend
    end

    @testset "TLAS sync with many instances" begin
        mesh = make_triangle_mesh()
        transforms = [Mat4f(1, 0, 0, 0,
                            0, 1, 0, 0,
                            0, 0, 1, 0,
                            Float32(mod(i - 1, 9)) * 1.5f0,
                            Float32((i - 1) ÷ 9) * 1.25f0,
                            0,
                            1) for i in 1:81]

        tlas = Raycore.TLAS(cl_backend)
        push!(tlas, mesh, transforms)
        sync!(tlas)

        @test length(tlas.instances) == 81
        @test length(tlas.nodes) == 161
        @test Raycore.world_bound(tlas) isa Bounds3
    end

    @testset "closest_hit_kernel! - basic intersection" begin
        mesh = make_triangle_mesh()
        tlas, _ = TLAS([mesh]; backend=cl_backend)
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        n = 4
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)
        distances = KA.allocate(cl_backend, Float32, n)

        # Test rays: 2 hits, 2 misses
        KA.copyto!(cl_backend, origins, [
            Point3f(0.25, 0.25, 1.0),  # hit
            Point3f(0.5, 0.25, 1.0),   # hit
            Point3f(5.0, 5.0, 1.0),    # miss
            Point3f(-1.0, -1.0, 1.0)   # miss
        ])
        KA.copyto!(cl_backend, directions, fill(Vec3f(0, 0, -1), n))

        kernel = closest_hit_kernel!(cl_backend)
        kernel(hits, distances, cl_tlas, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        distances_cpu = Array(distances)

        @test hits_cpu[1] == true
        @test hits_cpu[2] == true
        @test hits_cpu[3] == false
        @test hits_cpu[4] == false
        @test distances_cpu[1] ≈ 1.0f0
        @test distances_cpu[2] ≈ 1.0f0
    end

    @testset "any_hit_kernel! - shadow/occlusion test" begin
        mesh = make_triangle_mesh()
        tlas, _ = TLAS([mesh]; backend=cl_backend)
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        n = 4
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)

        # Test rays
        KA.copyto!(cl_backend, origins, [
            Point3f(0.25, 0.25, 1.0),  # hit
            Point3f(0.1, 0.1, 1.0),    # hit
            Point3f(5.0, 5.0, 1.0),    # miss
            Point3f(0.9, 0.9, 1.0)     # miss (outside triangle)
        ])
        KA.copyto!(cl_backend, directions, fill(Vec3f(0, 0, -1), n))

        kernel = any_hit_kernel!(cl_backend)
        kernel(hits, cl_tlas, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        @test hits_cpu[1] == true
        @test hits_cpu[2] == true
        @test hits_cpu[3] == false
        @test hits_cpu[4] == false
    end

    @testset "closest_hit_instance_id_kernel! - instance identification" begin
        mesh = make_triangle_mesh()

        # Three instances at different positions, each with its own custom
        # index, which is what the traversal returns: not the instance's
        # position in the structure (1, 2, 3).
        transforms = [
            Mat4f(I),  # Instance 1 at origin
            Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1),   # Instance 2 at x=5
            Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 5, 0, 1)    # Instance 3 at y=5
        ]
        tlas_tmp = Raycore.TLAS(cl_backend)
        push!(tlas_tmp, mesh, transforms; instance_ids = UInt32[11, 12, 13])
        sync!(tlas_tmp)
        tlas = tlas_tmp
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        n = 3
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)
        distances = KA.allocate(cl_backend, Float32, n)
        instance_ids = KA.allocate(cl_backend, UInt32, n)

        # Each ray targets a different instance
        KA.copyto!(cl_backend, origins, [
            Point3f(0.25, 0.25, 1.0),   # hits instance 1
            Point3f(5.25, 0.25, 1.0),   # hits instance 2
            Point3f(0.25, 5.25, 1.0)    # hits instance 3
        ])
        KA.copyto!(cl_backend, directions, fill(Vec3f(0, 0, -1), n))

        kernel = closest_hit_instance_id_kernel!(cl_backend)
        kernel(hits, distances, instance_ids, cl_tlas, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        instance_ids_cpu = Array(instance_ids)

        @test all(hits_cpu)
        # closest_hit returns the instance's custom index
        @test instance_ids_cpu == UInt32[11, 12, 13]
    end

    @testset "closest_hit_metadata_kernel! - primitive metadata" begin
        # Create meshes at different positions (metadata test simplified - mesh default is 0)
        mesh1 = make_triangle_mesh(Vec3f(0, 0, 0))
        mesh2 = make_triangle_mesh(Vec3f(5, 0, 0))
        mesh3 = make_triangle_mesh(Vec3f(0, 5, 0))

        tlas, _ = TLAS([mesh1, mesh2, mesh3]; backend=cl_backend)
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        n = 4
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)
        metadata_out = KA.allocate(cl_backend, UInt32, n)

        KA.copyto!(cl_backend, origins, [
            Point3f(0.25, 0.25, 1.0),   # hits mesh1
            Point3f(5.25, 0.25, 1.0),   # hits mesh2
            Point3f(0.25, 5.25, 1.0),   # hits mesh3
            Point3f(10.0, 10.0, 1.0)    # miss
        ])
        KA.copyto!(cl_backend, directions, fill(Vec3f(0, 0, -1), n))

        kernel = closest_hit_metadata_kernel!(cl_backend)
        kernel(hits, metadata_out, cl_tlas, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)

        @test hits_cpu[1] == true
        @test hits_cpu[2] == true
        @test hits_cpu[3] == true
        @test hits_cpu[4] == false
        # Note: metadata from mesh is 0 by default, so we just test hits work
    end

    @testset "closest_hit_bary_kernel! - barycentric coordinates" begin
        mesh = make_triangle_mesh()
        tlas, _ = TLAS([mesh]; backend=cl_backend)
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        n = 3
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)
        barys = KA.allocate(cl_backend, SVector{3, Float32}, n)

        # Triangle vertices: (0,0,0), (1,0,0), (0,1,0)
        # Hit points chosen to give predictable barycentrics
        KA.copyto!(cl_backend, origins, [
            Point3f(0.25, 0.25, 1.0),  # should give bary ≈ (0.25, 0.25, 0.5)
            Point3f(0.1, 0.1, 1.0),    # should give bary ≈ (0.1, 0.1, 0.8)
            Point3f(0.5, 0.0, 1.0)     # edge hit, bary ≈ (0.5, 0.0, 0.5)
        ])
        KA.copyto!(cl_backend, directions, fill(Vec3f(0, 0, -1), n))

        kernel = closest_hit_bary_kernel!(cl_backend)
        kernel(hits, barys, cl_tlas, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        barys_cpu = Array(barys)

        @test all(hits_cpu)
        # Barycentrics are (w, u, v) where w = 1-u-v
        # For hit at (0.25, 0.25): u=0.25, v=0.25, w=0.5
        @test barys_cpu[1][1] ≈ 0.5f0 atol=0.01   # w
        @test barys_cpu[1][2] ≈ 0.25f0 atol=0.01  # u
        # For hit at (0.1, 0.1): u=0.1, v=0.1, w=0.8
        @test barys_cpu[2][1] ≈ 0.8f0 atol=0.01   # w
        @test barys_cpu[2][2] ≈ 0.1f0 atol=0.01   # u
        # For edge hit at (0.5, 0.0): u=0.5, v=0.0, w=0.5
        @test barys_cpu[3][1] ≈ 0.5f0 atol=0.01   # w
        @test barys_cpu[3][2] ≈ 0.5f0 atol=0.01   # u
    end

    @testset "full_trace_kernel! - comprehensive output" begin
        mesh1 = make_triangle_mesh(Vec3f(0, 0, 0))
        mesh2 = make_triangle_mesh(Vec3f(5, 0, 0))

        # Two instances with the custom indices 7 and 9, which closest_hit
        # returns.
        tlas = Raycore.TLAS(cl_backend)
        push!(tlas, mesh1; instance_id = UInt32(7))
        push!(tlas, mesh2; instance_id = UInt32(9))
        sync!(tlas)
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        n = 3
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)
        distances = KA.allocate(cl_backend, Float32, n)
        instance_ids = KA.allocate(cl_backend, UInt32, n)
        metadata_out = KA.allocate(cl_backend, UInt32, n)
        barys = KA.allocate(cl_backend, SVector{3, Float32}, n)

        KA.copyto!(cl_backend, origins, [
            Point3f(0.25, 0.25, 2.0),   # hits mesh1 at dist=2
            Point3f(5.25, 0.25, 3.0),   # hits mesh2 at dist=3
            Point3f(10.0, 10.0, 1.0)    # miss
        ])
        KA.copyto!(cl_backend, directions, fill(Vec3f(0, 0, -1), n))

        kernel = full_trace_kernel!(cl_backend)
        kernel(hits, distances, instance_ids, metadata_out, barys, cl_tlas, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        distances_cpu = Array(distances)
        instance_ids_cpu = Array(instance_ids)
        barys_cpu = Array(barys)

        @test hits_cpu[1] == true
        @test hits_cpu[2] == true
        @test hits_cpu[3] == false

        @test distances_cpu[1] ≈ 2.0f0
        @test distances_cpu[2] ≈ 3.0f0

        @test instance_ids_cpu[1] == UInt32(7)
        @test instance_ids_cpu[2] == UInt32(9)
        @test instance_ids_cpu[3] == UInt32(0)    # a miss

        # Barycentrics are (w, u, v) where w = 1-u-v
        # For hit at (0.25, 0.25): u=0.25, v=0.25, w=0.5
        @test barys_cpu[1][1] ≈ 0.5f0 atol=0.01  # w
        @test barys_cpu[2][1] ≈ 0.5f0 atol=0.01  # w
    end

    @testset "Dynamic transform updates via kernel" begin
        mesh = make_triangle_mesh()

        # Create mutable TLAS with backend for dynamic updates
        tlas = Raycore.TLAS(cl_backend)
        handle = push!(tlas, mesh)
        Raycore.sync!(tlas)

        # Initial position: ray at origin should hit
        cl_tlas1 = Adapt.adapt(cl_backend, tlas)

        n = 1
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)
        distances = KA.allocate(cl_backend, Float32, n)

        KA.copyto!(cl_backend, origins, [Point3f(0.25, 0.25, 1.0)])
        KA.copyto!(cl_backend, directions, [Vec3f(0, 0, -1)])

        kernel = closest_hit_kernel!(cl_backend)
        kernel(hits, distances, cl_tlas1, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)
        @test Array(hits)[1] == true

        # Update transform: move to x=10
        new_transform = Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 0, 0, 1)
        Raycore.update_transform!(tlas, handle, new_transform)
        Raycore.sync!(tlas)

        # Adapt again after update
        cl_tlas2 = Adapt.adapt(cl_backend, tlas)

        # Now ray at origin should miss
        kernel(hits, distances, cl_tlas2, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)
        @test Array(hits)[1] == false

        # Ray at x=10 should hit
        KA.copyto!(cl_backend, origins, [Point3f(10.25, 0.25, 1.0)])
        kernel(hits, distances, cl_tlas2, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)
        @test Array(hits)[1] == true
        @test Array(distances)[1] ≈ 1.0f0
    end

    @testset "Dynamic scene: add instances via kernel" begin
        mesh1 = make_triangle_mesh()
        mesh2 = make_triangle_mesh(Vec3f(5, 0, 0))

        # Create mutable TLAS
        tlas = Raycore.TLAS(cl_backend)
        h1 = push!(tlas, mesh1)
        Raycore.sync!(tlas)

        n = 2
        origins = KA.allocate(cl_backend, Point3f, n)
        directions = KA.allocate(cl_backend, Vec3f, n)
        hits = KA.allocate(cl_backend, Bool, n)
        distances = KA.allocate(cl_backend, Float32, n)

        KA.copyto!(cl_backend, origins, [Point3f(0.25, 0.25, 1.0), Point3f(5.25, 0.25, 1.0)])
        KA.copyto!(cl_backend, directions, fill(Vec3f(0, 0, -1), n))

        kernel = closest_hit_kernel!(cl_backend)

        # Test with just first instance
        cl_tlas1 = Adapt.adapt(cl_backend, tlas)
        kernel(hits, distances, cl_tlas1, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        @test hits_cpu[1] == true   # first mesh
        @test hits_cpu[2] == false  # second mesh not added yet

        # Add second instance
        h2 = push!(tlas, mesh2)
        Raycore.sync!(tlas)

        # Test again with both instances
        cl_tlas2 = Adapt.adapt(cl_backend, tlas)
        kernel(hits, distances, cl_tlas2, origins, directions; ndrange=n)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        @test hits_cpu[1] == true   # first mesh
        @test hits_cpu[2] == true   # second mesh now present
    end

    @testset "Batch ray tracing via kernel (64 rays)" begin
        mesh = make_triangle_mesh()
        tlas, _ = TLAS([mesh]; backend=cl_backend)
        cl_tlas = Adapt.adapt(cl_backend, tlas)

        # Create batch of rays
        n_rays = 64
        origins_vec = [Point3f(0.25 + 0.5*(i % 8)/7, 0.25 + 0.5*((i ÷ 8) % 8)/7, 1.0) for i in 0:n_rays-1]
        directions_vec = fill(Vec3f(0, 0, -1), n_rays)

        origins = KA.allocate(cl_backend, Point3f, n_rays)
        directions = KA.allocate(cl_backend, Vec3f, n_rays)
        hits = KA.allocate(cl_backend, Bool, n_rays)
        distances = KA.allocate(cl_backend, Float32, n_rays)

        KA.copyto!(cl_backend, origins, origins_vec)
        KA.copyto!(cl_backend, directions, directions_vec)

        kernel = closest_hit_kernel!(cl_backend)
        kernel(hits, distances, cl_tlas, origins, directions; ndrange=n_rays)
        KA.synchronize(cl_backend)

        hits_cpu = Array(hits)
        n_hits = count(hits_cpu)
        @test n_hits > 0       # At least some hits
        @test n_hits < n_rays  # Some misses near edges
    end

    @testset "StaticTLAS field types after adapt" begin
        mesh = make_triangle_mesh()
        tlas, _ = TLAS([mesh]; backend=cl_backend)

        cl_tlas = Adapt.adapt(cl_backend, tlas)

        # Verify fields land on the right backend after adapt. Every one of
        # them, not just `nodes`: a partial adapt is the failure this catches,
        # and it reads the same on every backend because it names none.
        for f in (:nodes, :instances, :all_blas_nodes, :all_blas_prims,
                  :blas_descriptors)
            @test KA.get_backend(getfield(cl_tlas, f)) == cl_backend
        end
        # root_aabb stays isbits (not an array)
        @test isbitstype(typeof(cl_tlas.root_aabb))
    end

    @testset "World bound preserved after adapt" begin
        mesh = make_triangle_mesh()
        transforms = [
            Mat4f(I),
            Mat4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 10, 0, 1)
        ]
        tlas, _ = begin; tlas_tmp = Raycore.TLAS(cl_backend); push!(tlas_tmp, mesh, transforms); sync!(tlas_tmp); (tlas_tmp, [TLASHandle(UInt32(1))]); end

        gpu_bound = tlas.root_aabb
        cl_tlas = Adapt.adapt(cl_backend, tlas)
        cl_bound = cl_tlas.root_aabb

        @test gpu_bound.p_min ≈ cl_bound.p_min
        @test gpu_bound.p_max ≈ cl_bound.p_max
    end

end
end # if check_bounds
