// Milestone 3 test: a static sampler from a separately created root signature.
Texture2D<float4> tex : register(t0);
SamplerState samp : register(s0);
RWStructuredBuffer<float4> output : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    output[0] = tex.SampleLevel(samp, float2(0.5, 0.5), 0);
    output[1] = tex.SampleLevel(samp, float2(0.25, 0.25), 0); // texel (0,0)'s centre: red
}
