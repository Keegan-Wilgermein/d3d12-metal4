// Stencil read back through an SRV, as Unreal reads custom stencil (STENCIL_COMPONENT_SWIZZLE
// is .g on D3D): D3D12's stencil views (X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT) hold
// the stencil in green, with red and blue 0 and alpha 1. Root signature as sample_rs.hlsl's.
Texture2D<uint4> stencil : register(t0);
RWStructuredBuffer<uint4> output : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    output[0] = stencil.Load(int3(2, 2, 0));  // left half: written
    output[1] = stencil.Load(int3(62, 2, 0)); // right half: cleared
}
