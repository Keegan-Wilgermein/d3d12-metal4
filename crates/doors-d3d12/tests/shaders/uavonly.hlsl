// UAV-only rasterization: no render or depth target, the pixel shader counts its pixels in a
// UAV. Vertex shader: vid.hlsl's.
struct VSOut { float4 pos : SV_Position; float4 color : COLOR; };
RWStructuredBuffer<uint> pixels : register(u0);

void ps_main(VSOut i)
{
    InterlockedAdd(pixels[0], 1);
}
