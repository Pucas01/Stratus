[[vk::binding(0, 0)]] Texture2D source;
[[vk::binding(0, 1)]] SamplerState sourceSampler;

struct Constants {
    float level;
    float scale;
};

[[vk::push_constant]] Constants constants;

struct Varyings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

Varyings vsMain(uint vertex : SV_VertexID) {
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    Varyings output;
    output.position = float4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
    output.uv = corner;
    return output;
}

float4 psMain(Varyings input) : SV_Target0 {
    if (constants.level < 0.0) return source.Sample(sourceSampler, input.uv * constants.scale);
    return source.SampleLevel(sourceSampler, input.uv, constants.level);
}
