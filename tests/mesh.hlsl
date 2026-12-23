struct Input {
    [[vk::location(0)]] float2 position : POSITION;
    [[vk::location(1)]] float4 color : COLOR0;
    [[vk::location(2)]] float2 offset : TEXCOORD0;
};

struct Varyings {
    float4 position : SV_Position;
    float4 color : COLOR0;
};

Varyings vsMain(Input input) {
    Varyings output;
    output.position = float4(input.position + input.offset, 0.0, 1.0);
    output.color = input.color;
    return output;
}

float4 psMain(Varyings input) : SV_Target0 {
    return input.color;
}
