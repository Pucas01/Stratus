struct Constants {
    float4 color;
    float depth;
};

[[vk::push_constant]] Constants constants;

float4 vsMain(uint vertex : SV_VertexID) : SV_Position {
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    return float4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, constants.depth, 1.0);
}

float4 psMain() : SV_Target0 {
    return constants.color;
}

struct Targets {
    float4 first : SV_Target0;
    float4 second : SV_Target1;
};

Targets psTwo() {
    Targets output;
    output.first = constants.color;
    output.second = constants.color.gbra;
    return output;
}
