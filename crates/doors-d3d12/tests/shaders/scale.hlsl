// Milestone 3 test: a root UAV descriptor, as D3D12 games bind them.
#define RS "UAV(u0)"
RWStructuredBuffer<float> data : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    data[id.x] = data[id.x] * 3.0f + 1.0f;
}
