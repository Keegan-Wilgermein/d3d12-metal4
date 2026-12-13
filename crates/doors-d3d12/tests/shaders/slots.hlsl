// Writes only render target 3, as pipelines with unused slots before it do. gs.hlsl's vs_main
// feeds it.
float4 ps_main(float4 pos : SV_Position, float4 color : COLOR) : SV_Target3
{
    return color;
}
