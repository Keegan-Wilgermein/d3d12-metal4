// Milestone 4 test: a vertex buffer with an input layout, interpolated colour.
struct VSIn  { float2 pos : POSITION; float4 color : COLOR; };
struct VSOut { float4 pos : SV_Position; float4 color : COLOR; };

VSOut vs_main(VSIn i)
{
    VSOut o;
    o.pos = float4(i.pos, 0.0f, 1.0f);
    o.color = i.color;
    return o;
}

float4 ps_main(VSOut i) : SV_Target
{
    return i.color;
}
