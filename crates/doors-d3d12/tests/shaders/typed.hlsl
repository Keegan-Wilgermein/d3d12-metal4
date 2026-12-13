// Typed buffer views: Buffer<float4> in, RWBuffer<float> out, both through a descriptor table.
Buffer<float4> input : register(t0);
RWBuffer<float> output : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float4 v = input[id.x];
    output[id.x] = v.x + v.w;
}
