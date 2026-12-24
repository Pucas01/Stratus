[[vk::binding(0, 0)]] TextureCube source;
[[vk::binding(0, 1)]] SamplerState sourceSampler;

struct Constants {
    float level;
    float scale;
};

[[vk::push_constant]] Constants constants;

float4 vsMain(uint vertex : SV_VertexID) : SV_Position {
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    return float4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
}

float4 psMain() : SV_Target0 {
    uint face = uint(constants.level);
    float3 direction = float3(0.0, 0.0, 0.0);
    direction[face / 2] = (face & 1) != 0 ? -1.0 : 1.0;
    return source.SampleLevel(sourceSampler, direction, 0.0);
}
