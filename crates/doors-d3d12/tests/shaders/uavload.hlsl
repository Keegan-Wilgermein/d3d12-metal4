// Typed UAV loads: read and write the same texture through one UAV, in whatever format its
// view has (D3D12_FEATURE_DATA_D3D12_OPTIONS' TypedUAVLoadAdditionalFormats). Each texel
// becomes texel * 0.5 + 0.25.
#define RS "DescriptorTable(UAV(u0))"
RWTexture2D<float4> tex : register(u0);

[RootSignature(RS)]
[numthreads(4, 4, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    tex[id.xy] = tex[id.xy] * 0.5 + 0.25;
}
