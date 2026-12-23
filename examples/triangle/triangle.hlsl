struct Vertex {
    float4 position;
    float4 color;
};

struct Varyings {
    float4 position : SV_Position;
    float4 color : COLOR0;
};

[[vk::binding(0, 2)]] StructuredBuffer<Vertex> vertices;

Varyings vsMain(uint vertex : SV_VertexID) {
    Varyings output;
    output.position = vertices[vertex].position;
    output.color = vertices[vertex].color;
    return output;
}

float4 psMain(Varyings input) : SV_Target0 {
    return input.color;
}
