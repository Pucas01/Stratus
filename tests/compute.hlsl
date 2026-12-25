struct Constants {
    float4 color;
    float4 stored;
};

[[vk::push_constant]] Constants constants;

[[vk::binding(0, 0)]] Texture2D<float4> filled;
[[vk::binding(1, 0)]] Texture2D<float4> drawn;
[[vk::binding(0, 2)]] RWStructuredBuffer<float4> values;
[[vk::binding(0, 3)]] cbuffer Added {
    float4 added;
};
[[vk::binding(4, 2)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> fillTarget;
[[vk::binding(5, 2)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> sumTarget;

[numthreads(4, 4, 1)]
void csFill(uint3 id : SV_DispatchThreadID) {
    fillTarget[id.xy] = constants.color;
    values[0] = constants.stored;
}

[numthreads(4, 4, 1)]
void csSum(uint3 id : SV_DispatchThreadID) {
    sumTarget[id.xy] =
        filled.Load(int3(id.xy, 1)) + drawn.Load(int3(id.xy, 0)) + values[0] + added;
}

[[vk::binding(0, 2)]] StructuredBuffer<float4> shown;

float4 vsMain(uint index : SV_VertexID) : SV_Position {
    float2 corner = float2((index << 1) & 2, index & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

float4 psMain() : SV_Target0 {
    return shown[0];
}

[[vk::binding(12, 0)]] Texture2D<uint> counted;
[[vk::binding(13, 0)]] Texture2D<float2> pair;
[[vk::binding(14, 0)]] Texture2D<float4> quad;
[[vk::binding(15, 0)]] Texture2D<float> signedValue;
[[vk::binding(15, 2)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> lastTarget;

[numthreads(4, 4, 1)]
void csSlots(uint3 id : SV_DispatchThreadID) {
    int3 at = int3(id.xy, 0);
    lastTarget[id.xy] = float4(counted.Load(at) == 77 ? 64.0 / 255.0 : 0.0, pair.Load(at).y,
                               quad.Load(at).z, signedValue.Load(at));
}
