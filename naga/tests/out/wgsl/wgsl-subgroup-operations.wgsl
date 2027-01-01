enable subgroups;

struct Structure {
    @builtin(num_subgroups) num_subgroups: u32,
    @builtin(subgroup_size) subgroup_size: u32,
}

@compute @workgroup_size(1, 1, 1)
fn main(sizes: Structure, @builtin(subgroup_id) subgroup_id: u32, @builtin(subgroup_invocation_id) subgroup_invocation_id: u32) {
    let _e7 = subgroupBallot(((subgroup_invocation_id & 1u) == 1u));
    let _e9 = subgroupBallot(true);
    let _e11 = subgroupExclusiveAdd(1u);
    let phony = (_e11 == 0u);
    let _e16 = subgroupAll((subgroup_invocation_id != 0u));
    let _e19 = subgroupAny((subgroup_invocation_id == 0u));
    let _e20 = subgroupAdd(subgroup_invocation_id);
    let _e21 = subgroupMul(subgroup_invocation_id);
    let _e22 = subgroupMin(subgroup_invocation_id);
    let _e23 = subgroupMax(subgroup_invocation_id);
    let _e24 = subgroupAnd(subgroup_invocation_id);
    let _e25 = subgroupOr(subgroup_invocation_id);
    let _e26 = subgroupXor(subgroup_invocation_id);
    let _e27 = subgroupExclusiveAdd(subgroup_invocation_id);
    let _e28 = subgroupExclusiveMul(subgroup_invocation_id);
    let _e29 = subgroupInclusiveAdd(subgroup_invocation_id);
    let _e30 = subgroupInclusiveMul(subgroup_invocation_id);
    let _e31 = subgroupBroadcastFirst(subgroup_invocation_id);
    let _e33 = subgroupBroadcast(subgroup_invocation_id, 4u);
    let _e38 = subgroupShuffle(subgroup_invocation_id, ((sizes.subgroup_size - 1u) - subgroup_invocation_id));
    let _e40 = subgroupShuffleDown(subgroup_invocation_id, 1u);
    let _e42 = subgroupShuffleUp(subgroup_invocation_id, 1u);
    let _e46 = subgroupShuffleXor(subgroup_invocation_id, (sizes.subgroup_size - 1u));
    let _e48 = quadBroadcast(subgroup_invocation_id, 4u);
    let _e49 = quadSwapX(subgroup_invocation_id);
    let _e50 = quadSwapY(subgroup_invocation_id);
    let _e51 = quadSwapDiagonal(subgroup_invocation_id);
    return;
}
