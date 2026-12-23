struct Varyings {
    float4 position : SV_Position;
    [[vk::builtin("PointSize")]] float size : PSIZE;
};

Varyings vsMain() {
    Varyings output;
    output.position = float4(0.0, -40.0 / 128.0, 0.0, 1.0);
    output.size = 8.0;
    return output;
}

float4 psMain() : SV_Target0 {
    return float4(1.0, 1.0, 1.0, 1.0);
}
