struct Placement {
    float4 offset;
};

struct Palette {
    float4 colors[1024];
};

[[vk::binding(0, 3)]] ConstantBuffer<Placement> placement;
[[vk::binding(5, 3)]] ConstantBuffer<Palette> palette;

float4 vsMain(uint vertex : SV_VertexID) : SV_Position {
    static const float2 corners[6] = {float2(-1, -1), float2(1, -1), float2(1, 1),
                                      float2(-1, -1), float2(1, 1),  float2(-1, 1)};
    return float4(corners[vertex] * 0.4 + placement.offset.xy, 0.0, 1.0);
}

float4 psMain() : SV_Target0 {
    return palette.colors[1023];
}
