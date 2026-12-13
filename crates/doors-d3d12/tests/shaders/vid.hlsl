// Milestone 4 test: SV_VertexID leaves out StartVertexLocation / BaseVertexLocation, and
// SV_InstanceID leaves out StartInstanceLocation. No vertex buffers.
struct VSOut { float4 pos : SV_Position; float4 color : COLOR; };

static const float2 corners[6] = {
    float2(-1, -1), float2(3, -1), float2(-1, 3), // covers the screen
    float2(5, 5), float2(6, 5), float2(5, 6),     // off screen: what an ID with the base added reads
};

VSOut vs_main(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    o.pos = float4(corners[vid % 6], 0.5f, 1.0f);
    o.color = iid == 0 ? float4(0, 1, 0, 1) : float4(1, 0, 0, 1);
    return o;
}

float4 ps_main(VSOut i) : SV_Target
{
    return i.color;
}
