//! GLM's external drafter keeps lane verification while the unused target MTP layer has no device state.
const std = @import("std");
const glm = @import("cuda.zig");
const cuda = @import("cuda");
const state = @import("cuda_state.zig");
const t = std.testing;

test "GLM draft heads: an external drafter without target MTP keeps shared verification" {
    var e: glm.engine.Engine = undefined;
    var drafter: glm.dflash.Drafter = undefined;
    e.mtp = false;
    e.drafter = &drafter;
    var lanes: glm.lanes.Lanes = .{ .x = .{ .e = &e, .link = undefined } };
    const block = lanes.factsWithCopies(true);
    try t.expect(block.mtp and block.speculate and block.draft_streams);
    try t.expect(block.hidden_rows and block.max_streams >= 4 and block.exact_width > 1);
    e.drafter = null;
    const plain = lanes.facts();
    try t.expect(!plain.speculate and plain.exact_width == 1);
    e.mtp = true;
    const mtp = lanes.facts();
    try t.expect(mtp.speculate and !mtp.draft_streams and mtp.exact_width > 1);
}

const SizeOnly = struct {
    fn alloc(out: *u64, _: usize) callconv(.c) cuda.abi.Result {
        out.* = 1 << 30;
        return 0;
    }
    fn free(_: u64) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn fill(_: u64, _: u8, _: usize) callconv(.c) cuda.abi.Result {
        return 0;
    }
};

test "GLM draft heads: allocated windows and BF16 pages omit only the absent MTP layer" {
    var driver: cuda.Driver = undefined;
    driver.api.cuMemAlloc_v2 = SizeOnly.alloc;
    driver.api.cuMemFree_v2 = SizeOnly.free;
    driver.api.cuMemsetD8_v2 = SizeOnly.fill;
    const c: glm.config.Config = .{};
    var layers: [2]glm.weights.Layer = undefined;
    layers[0].mixer = .{ .kda = undefined };
    layers[1].mixer = .{ .mla = undefined };
    const weights: glm.weights.Weights = .{ .gpa = t.allocator, .config = c, .share = try glm.shard.Share.of(&c, 0, 2), .layers = &layers };
    var headed = weights;
    headed.mtp = @as(glm.weights.Mtp, undefined);
    const capacity = 131072;
    const at = 8192;
    for ([_]bool{ false, true }) |kv8| {
        var with = try glm.forward.State.initFormat(t.allocator, &driver, &headed, capacity, kv8);
        defer with.deinit();
        var without = try glm.forward.State.initFormat(t.allocator, &driver, &weights, capacity, kv8);
        defer without.deinit();
        const latent = try glm.latent.cacheBytes(capacity, c.kv_lora, kv8);
        const ring = @min(capacity, state.index_ring) * c.i_dim * 2;
        const pooled = (capacity / glm.sparse.pool + 2) * c.i_dim * 2;
        const bytes = aligned(latent) + 2 * aligned(ring) + aligned(pooled);
        try t.expectEqual(bytes, with.arena.buf.len - without.arena.buf.len);
        const plan = glm.snapshots.layout.Plan;
        const original = try plan.init(&with, &c, at, at, 0);
        const smaller = try plan.init(&without, &c, at, null, 0);
        try t.expect(smaller.len < original.len);
    }
    const page = state.pageBytes(&weights);
    const keys = state.pkPageBytes(&weights);
    try t.expectEqual(@as(u64, state.page_rows * c.kv_lora * 2) + keys, page);
    try t.expectEqual(2 * page, state.pageBytes(&headed));
    try t.expectEqual(2 * keys, state.pkPageBytes(&headed));
    const table = glm.pages.tableLen(capacity);
    var st = try glm.forward.State.initPaged(t.allocator, &driver, &weights, capacity, .{
        .kv = 1 << 35,
        .pages = table,
        .page_bytes = page,
    });
    defer st.deinit();
    try t.expectEqual(2 * st.caches.len, st.rings.len);
    try t.expectEqual(st.arena.buf.len, try glm.forward.State.pagedBytes(t.allocator, &weights, capacity, table));
}

fn aligned(bytes: usize) usize {
    return std.mem.alignForward(usize, bytes, 256);
}
