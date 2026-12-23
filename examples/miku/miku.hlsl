struct Frame {
    float2 window;
    float2 image;
    float layer;
};

[[vk::push_constant]] Frame frame;

[[vk::binding(0, 0)]] Texture2DArray gif;
[[vk::binding(0, 1)]] SamplerState linearClamp;

float4 vsMain(uint vertex : SV_VertexID) : SV_Position {
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

float4 psMain(float4 position : SV_Position) : SV_Target0 {
    float scale = min(frame.window.x / frame.image.x, frame.window.y / frame.image.y);
    float2 uv = (position.xy - 0.5 * (frame.window - frame.image * scale)) / (frame.image * scale);
    if (any(uv < 0.0) || any(uv > 1.0))
        uv = 0.0;
    return gif.Sample(linearClamp, float3(uv, frame.layer));
}
