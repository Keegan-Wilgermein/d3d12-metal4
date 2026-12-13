// Milestone 4 test: depth testing. POSITION carries z.
struct VSIn  { float3 pos : POSITION; float4 color : COLOR; };
struct VSOut { float4 pos : SV_Position; float4 color : COLOR; };

VSOut vs_main(VSIn i)
{
    VSOut o;
    o.pos = float4(i.pos, 1.0f);
    o.color = i.color;
    return o;
}

float4 ps_main(VSOut i) : SV_Target
{
    return i.color;
}
