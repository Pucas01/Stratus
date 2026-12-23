[[vk::binding(0, 0)]] Texture2D source;
[[vk::binding(0, 1)]] SamplerState sourceSampler;

struct Constants {
    float2 scale;
    float2 translate;
};

[[vk::push_constant]] Constants constants;

struct Vertex {
    [[vk::location(0)]] float2 position : POSITION;
    [[vk::location(1)]] float2 uv : TEXCOORD0;
    [[vk::location(2)]] float4 color : COLOR0;
};

struct Varyings {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
};

Varyings vsMain(Vertex input) {
    Varyings output;
    output.position = float4(input.position * constants.scale + constants.translate, 0.0, 1.0);
    output.uv = input.uv;
    output.color = input.color;
    return output;
}

float4 psMain(Varyings input) : SV_Target0 {
    return input.color * source.Sample(sourceSampler, input.uv);
}
