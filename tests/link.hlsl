struct Varyings {
    float4 position : SV_Position;
    [[vk::location(0)]] float4 first : TEXCOORD0;
    [[vk::location(1)]] float2 second : TEXCOORD1;
    [[vk::location(2)]] float4 third : TEXCOORD2;
};

struct Taken {
    [[vk::location(2)]] float4 third : TEXCOORD2;
};

Varyings vsMain(uint vertex : SV_VertexID) {
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    Varyings output;
    output.position = float4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
    output.first = float4(1.0, 0.0, 0.0, 1.0);
    output.second = float2(0.0, 0.0);
    output.third = float4(0.0, 1.0, 0.0, 1.0);
    return output;
}

float4 psMain(Taken input) : SV_Target0 {
    return input.third;
}
