[[vk::binding(4, 2)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> output;
[[vk::binding(16, 2)]] RaytracingAccelerationStructure scene;

static const float kSize = 64.0;

[numthreads(8, 8, 1)]
void csMain(uint3 id : SV_DispatchThreadID) {
    const float2 position = (float2(id.xy) + 0.5) / kSize * 2.0 - 1.0;
    RayDesc ray;
    ray.Origin = float3(position, 0.0);
    ray.Direction = float3(0.0, 0.0, -1.0);
    ray.TMin = 0.0;
    ray.TMax = 10.0;

    bool candidate = false;
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
        candidate = true;

    const bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    output[id.xy] = float4(hit ? 1.0 : 0.0, candidate ? 1.0 : 0.0, 0.0, 1.0);
}
