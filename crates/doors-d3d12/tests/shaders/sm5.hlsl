// The gallery's "shader model 5" scene: cs_5_1 (d3dcompiler_47) and cs_6_0 (DXC).
#define RS "RootConstants(num32BitConstants=12, b0), RootConstants(num32BitConstants=8, b1), UAV(u0), DescriptorTable(SRV(t0, numDescriptors=4), UAV(u1, numDescriptors=2)), UAV(u3), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP), StaticSampler(s1, filter=FILTER_COMPARISON_MIN_MAG_MIP_POINT, comparisonFunc=COMPARISON_LESS, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Args : register(b1) { uint4 U; float4 F; }; /* U: 5, 0, 0xffffff9c, 0x80001234; F: 0, -1.5, 2.5, 1e20 */
RWStructuredBuffer<uint> out_ : register(u0);
Texture2D<float4> tex : register(t0);       /* 4x4 RGBA8, mips */
Texture2D<float> single : register(t1);     /* 4x4 R32F */
ByteAddressBuffer raw : register(t2);       /* 16 bytes */
Buffer<uint> typed : register(t3);          /* 4 uints, from element 4 */
RWTexture2D<uint> counts : register(u1);
RWByteAddressBuffer bytes : register(u2);
RWStructuredBuffer<uint> more : register(u3);
SamplerState s : register(s0);
SamplerComparisonState sc : register(s1);
groupshared uint shared_[64];
groupshared uint total;
static const uint4 table[4] = { uint4(1, 2, 3, 4), uint4(5, 6, 7, 8), uint4(9, 10, 11, 12), uint4(13, 14, 15, 16) };
struct Wide { float3 a; uint b; };
uint q(float f) { return (uint)(int)round(f * 1000); }
[numthreads(8, 8, 1)]
void cs(uint3 id : SV_DispatchThreadID, uint i : SV_GroupIndex, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    shared_[i] = i * 3;
    InterlockedAdd(total, i);
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(counts[uint2(0, 0)], 1);
    uint before;
    InterlockedMax(more[4], i, before);
    InterlockedMin(more[5], i + 1, before);
    InterlockedCompareExchange(more[2 + (i & 1)], 0, 7, before);
    if (i == 9) bytes.Store2(4, uint2(0xabcd, 0x1234));
    AllMemoryBarrierWithGroupSync();
    if (i != 0) return;
    uint n = 0;
#define PUT(v) out_[n++] = (v)
    /* integers */
    PUT(U.x + U.z); PUT(U.x * U.w); PUT((uint)((int)U.z / 3)); PUT(U.x / max(U.y, 2)); PUT(U.z % 7); PUT((uint)((int)U.z >> 3));
    PUT(U.z >> 3); PUT(U.x << (U.x + 30)); PUT(min((int)U.z, 4)); PUT(min(U.z, 4u)); PUT(max((int)U.z, 4)); PUT(~U.x); PUT(U.x ^ U.w);
    PUT(countbits(U.w)); PUT(reversebits(U.w)); PUT(firstbithigh(U.w)); PUT(firstbithigh((int)U.z)); PUT(firstbitlow(U.w));
    PUT(firstbithigh(U.y)); PUT(firstbitlow(U.y)); PUT((uint)abs((int)U.z)); PUT((uint)sign((int)U.z)); PUT((U.w >> 4) & 0xff);
    PUT((uint)((int)(U.w << 8) >> 20)); PUT(U.x == 5 ? 1 : 2); PUT((int)U.z < 0 ? 1 : 2); PUT(U.z < 0x80000000u ? 1 : 2);
    /* floats */
    PUT(asuint(F.y + F.z)); PUT(asuint(F.y * F.z)); PUT(q(F.y / F.z)); PUT(asuint(floor(F.y))); PUT(asuint(ceil(F.y))); PUT(asuint(trunc(F.y)));
    PUT(asuint(round(F.z))); PUT(asuint(round(F.y))); PUT(asuint(frac(F.y))); PUT(asuint(saturate(F.y))); PUT(asuint(saturate(F.z)));
    PUT(q(sqrt(F.z))); PUT(q(rsqrt(F.z))); PUT(q(rcp(F.z))); PUT(q(exp2(F.z))); PUT(q(log2(F.z))); PUT(q(pow(F.z, 3))); PUT(q(sin(F.z)));
    PUT(q(cos(F.z))); PUT(q(tan(F.z))); PUT(q(atan2(F.y, F.z))); PUT(q(dot(F.yz, F.zy))); PUT(q(length(float3(F.y, F.z, 1))));
    PUT(q(lerp(F.y, F.z, 0.25))); PUT(q(mad(F.y, F.z, 1))); PUT((uint)(int)F.y); PUT((uint)F.z); PUT((uint)F.y); PUT((uint)(int)F.w);
    PUT(asuint((float)U.z)); PUT(asuint((float)(int)U.z)); PUT(asuint(abs(F.y))); PUT(asuint(-F.y)); PUT(asuint(min(F.y, F.z)));
    PUT(asuint(max(F.y, F.z))); PUT(F.y < F.z ? 1 : 2); PUT(F.y >= F.z ? 1 : 2); PUT(F.x == 0 ? 1 : 2); PUT(asuint(sign(F.y)));
    float inf = 1 / F.x, nan = sqrt(F.y);
    PUT(isinf(inf) ? 1 : 2); PUT(isnan(nan) ? 1 : 2); PUT(nan == nan ? 1 : 2); PUT(nan < 1 ? 1 : 2); PUT(asuint(min(nan, 2))); PUT(asuint(max(3, nan)));
    PUT(asuint(saturate(log2(F.y)))); PUT(nan != 1 ? 1 : 2);
    /* half, packing */
    PUT(f32tof16(F.z)); PUT(asuint(f16tof32(0x4100))); PUT(f32tof16(F.y) | (f32tof16(F.z) << 16)); PUT(f32tof16(F.w));
    /* arrays, switches, loops */
    uint4 at[4];
    for (uint k = 0; k < 4; k++) at[k] = table[(k + U.x) & 3] * (k + 1);
    PUT(at[U.x & 3].x); PUT(at[(U.x + 1) & 3].w); PUT(table[U.x - 3].z);
    uint sum = 0;
    for (uint j = 0; j < 20; j++) {
        if (j == 3) continue;
        if (j > U.x + 8) break;
        switch (j & 3) {
        case 0: sum += 1; break;
        case 1:
        case 2: sum += 10; break;
        default: sum += 100; break;
        }
    }
    PUT(sum);
    Wide w; w.a = F.xyz; w.b = U.x;
    if (U.x > 2) { w.a.yz = w.a.zy; w.b++; }
    PUT(asuint(w.a.y)); PUT(w.b);
    /* shared memory, atomics */
    PUT(total); PUT(shared_[U.x + 20]); PUT(counts[uint2(0, 0)]); 
#ifdef WINE
#define LOAD(b, at) 0
#else
#define LOAD(b, at) b.Load(at)
#endif
    PUT(LOAD(bytes, 4)); PUT(LOAD(bytes, 8)); PUT(more[2]); PUT(more[3]); PUT(more[4]); PUT(more[5]);
    /* buffers: raw, past the end, typed */
    PUT(raw.Load(4)); PUT(raw.Load2(8).y); PUT(raw.Load(64)); PUT(typed[2]);
    uint size, stride, bw, bh, bl;
#ifndef WINE
    raw.GetDimensions(size); PUT(size);
    out_.GetDimensions(size, stride); PUT(stride);
#endif
    /* textures */
    tex.GetDimensions(1, bw, bh, bl); PUT(bw * 100 + bh * 10 + bl);
    PUT(q(tex.Load(int3(1, 2, 0)).g)); PUT(q(tex.Load(int3(0, 0, 0), int2(2, 1)).r)); PUT(q(tex.Load(int3(1, 1, 1)).r));
    PUT(q(tex.SampleLevel(s, float2(0.4, 0.6), 0).r)); PUT(q(tex.SampleLevel(s, float2(0.4, 0.6), 0.5).g));
    PUT(q(tex.SampleLevel(s, float2(0.3, 0.3), 0, int2(1, 0)).r)); PUT(q(tex.SampleGrad(s, float2(0.5, 0.5), float2(0.5, 0), float2(0, 0.5)).r));
    float4 g4 = tex.GatherRed(s, float2(0.5, 0.5)); PUT(q(g4.x)); PUT(q(g4.y)); PUT(q(g4.z)); PUT(q(g4.w));
    g4 = tex.GatherGreen(s, float2(0.5, 0.5), int2(-1, 1)); PUT(q(g4.x)); PUT(q(g4.w));
    g4 = single.Gather(s, float2(0.5, 0.5)); PUT(q(g4.x)); PUT(q(g4.z));
    PUT(q(single.SampleCmpLevelZero(sc, float2(0.3, 0.3), 0.1))); PUT(q(single.SampleCmpLevelZero(sc, float2(0.9, 0.9), 2)));
    g4 = single.GatherCmp(sc, float2(0.5, 0.5), 0.4); PUT(q(g4.x)); PUT(q(g4.y)); PUT(q(g4.z)); PUT(q(g4.w));
    PUT(q(tex[uint2(3, 3)].bgra.x));
    out_[255] = n;
}
