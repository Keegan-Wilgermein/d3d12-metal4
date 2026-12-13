// Milestone 3 test: a shader with no embedded root signature; the app supplies one separately.
cbuffer Params : register(b0) { float scale; float offset; };
StructuredBuffer<float> input : register(t0);
RWStructuredBuffer<float> output : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    output[id.x] = input[id.x] * scale + offset;
}
