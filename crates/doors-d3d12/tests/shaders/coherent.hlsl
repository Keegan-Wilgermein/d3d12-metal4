// AMD's single-pass downsampler (FidelityFX SPD, in FSR 3's frame generation) hands work between
// thread groups: each group writes its result through a globallycoherent UAV, counts itself in
// with an atomic, and the group that counts last reads every other group's result. This does
// the same with 1024 groups; output[0] holds the sum the last group saw (want 1024 * 1025 / 2).
#define RS "DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define GROUPS 1024
globallycoherent RWTexture2D<float> mid : register(u0);
globallycoherent RWStructuredBuffer<uint> counter : register(u1);
RWStructuredBuffer<float> output : register(u2);
groupshared uint ticket;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    if (index == 0)
        mid[uint2(group.x % 32, group.x / 32)] = group.x + 1;
    GroupMemoryBarrierWithGroupSync();
    if (index == 0)
        InterlockedAdd(counter[0], 1, ticket);
    GroupMemoryBarrierWithGroupSync();
    if (ticket != GROUPS - 1)
        return;
    if (index == 0) {
        float sum = 0;
        for (uint i = 0; i < GROUPS; i++)
            sum += mid[uint2(i % 32, i / 32)];
        output[0] = sum;
    }
}
