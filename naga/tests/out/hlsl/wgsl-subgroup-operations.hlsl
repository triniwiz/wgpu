struct Structure {
    uint num_subgroups;
    uint subgroup_size;
};

struct ComputeInput_main {
    uint local_invocation_index : SV_GroupIndex;
};

[numthreads(1, 1, 1)]
void main(ComputeInput_main computeinput_main)
{
    Structure sizes = { (1u + WaveGetLaneCount() - 1u) / WaveGetLaneCount(), WaveGetLaneCount() };
    uint subgroup_id = computeinput_main.local_invocation_index / WaveGetLaneCount();
    uint subgroup_invocation_id = WaveGetLaneIndex();
    const uint4 _e7 = WaveActiveBallot(((subgroup_invocation_id & 1u) == 1u));
    const uint4 _e9 = WaveActiveBallot(true);
    const uint _e11 = WavePrefixSum(1u);
    bool phony = (_e11 == 0u);
    const bool _e16 = WaveActiveAllTrue((subgroup_invocation_id != 0u));
    const bool _e19 = WaveActiveAnyTrue((subgroup_invocation_id == 0u));
    const uint _e20 = WaveActiveSum(subgroup_invocation_id);
    const uint _e21 = WaveActiveProduct(subgroup_invocation_id);
    const uint _e22 = WaveActiveMin(subgroup_invocation_id);
    const uint _e23 = WaveActiveMax(subgroup_invocation_id);
    const uint _e24 = WaveActiveBitAnd(subgroup_invocation_id);
    const uint _e25 = WaveActiveBitOr(subgroup_invocation_id);
    const uint _e26 = WaveActiveBitXor(subgroup_invocation_id);
    const uint _e27 = WavePrefixSum(subgroup_invocation_id);
    const uint _e28 = WavePrefixProduct(subgroup_invocation_id);
    const uint _e29 = subgroup_invocation_id + WavePrefixSum(subgroup_invocation_id);
    const uint _e30 = subgroup_invocation_id * WavePrefixProduct(subgroup_invocation_id);
    const uint _e31 = WaveReadLaneFirst(subgroup_invocation_id);
    const uint _e33 = WaveReadLaneAt(subgroup_invocation_id, 4u);
    const uint _e38 = WaveReadLaneAt(subgroup_invocation_id, ((sizes.subgroup_size - 1u) - subgroup_invocation_id));
    const uint _e40 = WaveReadLaneAt(subgroup_invocation_id, WaveGetLaneIndex() + 1u);
    const uint _e42 = WaveReadLaneAt(subgroup_invocation_id, WaveGetLaneIndex() - 1u);
    const uint _e46 = WaveReadLaneAt(subgroup_invocation_id, WaveGetLaneIndex() ^ (sizes.subgroup_size - 1u));
    const uint _e48 = QuadReadLaneAt(subgroup_invocation_id, 4u);
    const uint _e49 = QuadReadAcrossX(subgroup_invocation_id);
    const uint _e50 = QuadReadAcrossY(subgroup_invocation_id);
    const uint _e51 = QuadReadAcrossDiagonal(subgroup_invocation_id);
    return;
}
