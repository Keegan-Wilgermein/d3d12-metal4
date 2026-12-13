// Geometry shader emulation test. The VS reads POSITION and COLOR from a vertex buffer; the GS
// re-emits each triangle with its colour's channels swapped (so a red triangle comes out blue)
// and, in gs_layer, sends it to render target array slice 1.
struct VSOut { float4 pos : SV_Position; float4 color : COLOR; };
struct GSOut { float4 pos : SV_Position; float4 color : COLOR; };
struct GSLayerOut { float4 pos : SV_Position; float4 color : COLOR; uint layer : SV_RenderTargetArrayIndex; };

VSOut vs_main(float2 pos : POSITION, float4 color : COLOR)
{
    VSOut o;
    o.pos = float4(pos, 0.0f, 1.0f);
    o.color = color;
    return o;
}

[maxvertexcount(3)]
void gs_main(triangle VSOut input[3], inout TriangleStream<GSOut> stream)
{
    for (int i = 0; i < 3; i++) {
        GSOut o;
        o.pos = input[i].pos;
        o.color = input[i].color.bgra;
        stream.Append(o);
    }
}

[maxvertexcount(3)]
void gs_layer(triangle VSOut input[3], inout TriangleStream<GSLayerOut> stream)
{
    for (int i = 0; i < 3; i++) {
        GSLayerOut o;
        o.pos = input[i].pos;
        o.color = input[i].color.bgra;
        o.layer = 1;
        stream.Append(o);
    }
}

float4 ps_main(GSOut i) : SV_Target
{
    return i.color;
}

// Geometry shader instancing: three copies of each triangle.
[instance(3)]
[maxvertexcount(3)]
void gs_inst(triangle VSOut input[3], inout TriangleStream<GSOut> stream, uint id : SV_GSInstanceID)
{
    for (int i = 0; i < 3; i++) {
        GSOut o;
        o.pos = input[i].pos;
        o.color = id < 3 ? input[i].color.bgra : 0.0f;
        stream.Append(o);
    }
}
