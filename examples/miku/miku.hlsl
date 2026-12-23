struct Frame {
    float seconds;
    float width;
    float height;
};

[[vk::push_constant]] Frame frame;

[[vk::binding(0, 0)]] StructuredBuffer<uint> gif;

static const uint kHeaderWords = 4;
static const uint kPaletteWords = 256;

float4 vsMain(uint vertex : SV_VertexID) : SV_Position {
    float2 corner = float2((vertex << 1) & 2, vertex & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

float3 texel(int2 at, uint index, uint2 size) {
    uint2 inside = uint2(clamp(at, int2(0, 0), int2(size) - 1));
    uint offset = (index * size.y + inside.y) * size.x + inside.x;
    uint word = gif[kHeaderWords + kPaletteWords + offset / 4];
    uint color = gif[kHeaderWords + ((word >> (8 * (offset % 4))) & 0xff)];
    return float3(color & 0xff, (color >> 8) & 0xff, (color >> 16) & 0xff) / 255.0;
}

float4 psMain(float4 position : SV_Position) : SV_Target0 {
    uint2 size = uint2(gif[0], gif[1]);
    if (size.x == 0)
        return float4(0.0, 0.0, 0.0, 1.0);
    uint index = uint(frame.seconds * 1000.0 / gif[3]) % gif[2];

    float2 window = float2(frame.width, frame.height);
    float scale = min(window.x / size.x, window.y / size.y);
    float2 at = (position.xy - 0.5 * (window - size * scale)) / scale;
    if (any(at < 0.0) || any(at >= float2(size)))
        return float4(texel(int2(0, 0), index, size), 1.0);

    float2 origin = floor(at - 0.5);
    float2 blend = at - 0.5 - origin;
    int2 corner = int2(origin);
    float3 top = lerp(texel(corner, index, size), texel(corner + int2(1, 0), index, size), blend.x);
    float3 bottom = lerp(texel(corner + int2(0, 1), index, size),
                         texel(corner + int2(1, 1), index, size), blend.x);
    return float4(lerp(top, bottom, blend.y), 1.0);
}
