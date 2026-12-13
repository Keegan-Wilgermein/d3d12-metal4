// Root CBV visibility test: the pixel shader returns its b0 colour. The root signature gives
// b0 twice, for the vertex shader and for the pixel shader; the pixel shader must see its own.
cbuffer C : register(b0) { float4 color; };

float4 ps_main(float4 pos : SV_Position) : SV_Target
{
    return color;
}
