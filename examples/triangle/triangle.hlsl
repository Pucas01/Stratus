struct Varyings {
    float4 position : SV_Position;
    float3 color : COLOR0;
};

static const float2 kPositions[3] = {
    float2(0.0, 0.6),
    float2(-0.6, -0.5),
    float2(0.6, -0.5),
};

static const float3 kColors[3] = {
    float3(1.0, 0.2, 0.2),
    float3(0.2, 1.0, 0.2),
    float3(0.2, 0.4, 1.0),
};

Varyings vsMain(uint vertex : SV_VertexID) {
    Varyings output;
    output.position = float4(kPositions[vertex], 0.0, 1.0);
    output.color = kColors[vertex];
    return output;
}

float4 psMain(Varyings input) : SV_Target0 {
    return float4(input.color, 1.0);
}
