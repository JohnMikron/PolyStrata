#include "strata/poly/vram_budget.hpp"
#include "vram_kv_fallback.hpp"
#include "vram_physical.hpp"
#include "wddm_runtime_floor.hpp"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

void test_wddm_floor_and_reserve() {
    VramBudgetConfig wddm_cfg{};
    wddm_cfg.wddm_active = true;
    wddm_cfg.reserve_bytes = 256 * MiB;
    wddm_cfg.wddm_floor_bytes = 1 * GiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 7500 * MiB;
    snap.dxgi_usage_bytes = 6600 * MiB;   // only 900 MiB under budget (< 1 GiB WDDM floor)
    snap.cuda_free_bytes = 1200 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(wddm_cfg, snap);
    CHECK(d1.effective_margin_bytes == 1 * GiB);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(d1.shrink_target_bytes == 124 * MiB);   // 6600 + 1024 - 7500 = 124 MiB

    // Non-WDDM honors lower 256 MiB reserve without 1 GiB floor.
    VramBudgetConfig linux_cfg = wddm_cfg;
    linux_cfg.wddm_active = false;
    const VramPressureDecision d2 = evaluate_vram_budget(linux_cfg, snap);
    CHECK(d2.effective_margin_bytes == 256 * MiB);
    CHECK(d2.action == VramPressureAction::GrowCache);

    // Explicit reserve above 1 GiB is honored on WDDM.
    VramBudgetConfig large_cfg = wddm_cfg;
    large_cfg.reserve_bytes = 2560 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(large_cfg, snap);
    CHECK(d3.effective_margin_bytes == 2560 * MiB);
    CHECK(d3.action == VramPressureAction::ShrinkAndFree);
    CHECK(d3.shrink_target_bytes == 1660 * MiB);  // 6600 + 2560 - 7500 = 1660 MiB
}

void test_dual_dxgi_and_cuda_constraints_with_vpool() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1 * GiB;
    cfg.wddm_floor_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    // Case 1: DXGI looks fine, but unmapped vpool_ + external alloc pushed cuda_free below 1 GiB.
    VramBudgetSnapshot s1{};
    s1.dxgi_valid = true;
    s1.dxgi_budget_bytes = 7500 * MiB;
    s1.dxgi_usage_bytes = 5500 * MiB;
    s1.cuda_free_bytes = 800 * MiB;
    s1.vpool_bytes = 300 * MiB;
    s1.kv_step_bytes = 32 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(d1.shrink_target_bytes == 224 * MiB);    // 1024 - 800
    CHECK(d1.vpool_release_bytes == 224 * MiB);    // idle vpool handles cover the whole release

    // Case 2: External hog drops dxgi_budget_bytes below dxgi_usage + 1 GiB while vpool_ is empty.
    VramBudgetSnapshot s2{};
    s2.dxgi_valid = true;
    s2.dxgi_budget_bytes = 5900 * MiB;
    s2.dxgi_usage_bytes = 5200 * MiB;
    s2.cuda_free_bytes = 1100 * MiB;
    s2.vpool_bytes = 0;

    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 324 * MiB);    // 5200 + 1024 - 5900 = 324 MiB
    CHECK(d2.vpool_release_bytes == 0);

    // Case 3: cover() extra_need_bytes satisfied by vpool_ without hitting CUDA, while DXGI stays within budget.
    VramBudgetSnapshot s3{};
    s3.dxgi_valid = true;
    s3.dxgi_budget_bytes = 7500 * MiB;
    s3.dxgi_usage_bytes = 6000 * MiB;
    s3.cuda_free_bytes = 1024 * MiB;   // right at 1 GiB floor
    s3.vpool_bytes = 128 * MiB;
    s3.extra_need_bytes = 64 * MiB;

    const VramPressureDecision d3 = evaluate_vram_budget(cfg, s3);
    CHECK(d3.can_cover_need);
    CHECK(d3.action != VramPressureAction::ShrinkAndFree);

    // Case 4: cover() extra_need_bytes breaches DXGI budget even though vpool_ has handles.
    VramBudgetSnapshot s4 = s3;
    s4.dxgi_usage_bytes = 6450 * MiB;  // 6450 + 1024 + 64 = 7538 > 7500
    const VramPressureDecision d4 = evaluate_vram_budget(cfg, s4);
    CHECK(!d4.can_cover_need);
    CHECK(d4.action == VramPressureAction::ShrinkAndFree);
    CHECK(d4.shrink_target_bytes == 38 * MiB);
    CHECK(d4.vpool_release_bytes == 38 * MiB);     // preserves 64 MiB in vpool_ for extra_need_bytes
}

void test_hysteresis_hold_and_grow() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 8000 * MiB;
    snap.dxgi_usage_bytes = 6000 * MiB;
    snap.kv_step_bytes = 32 * MiB;  // slack = 64 MiB
    // keep_with_slack = 1024 + 64 = 1088 MiB
    // With cuda_free = 1120 MiB -> headroom = 32 MiB < 64 MiB hysteresis -> Hold.
    snap.cuda_free_bytes = 1120 * MiB;
    const VramPressureDecision hold = evaluate_vram_budget(cfg, snap);
    CHECK(hold.action == VramPressureAction::Hold);
    CHECK(hold.grow_budget_bytes == 0);

    // With cuda_free = 1200 MiB -> cuda_headroom = 112 MiB, dxgi_headroom = 912 MiB -> GrowCache 112 MiB.
    snap.cuda_free_bytes = 1200 * MiB;
    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.grow_budget_bytes == 112 * MiB);
}

void test_rate_limiter() {
    VramBudgetRateLimiter lim(120);
    CHECK(lim.should_poll(0, 64 * MiB, false));
    VramBudgetSnapshot s{};
    s.cuda_free_bytes = 1500 * MiB;
    lim.record_poll(100, 64 * MiB, s);

    CHECK(!lim.should_poll(150, 64 * MiB, false));   // within 120 ms and same kv_step
    CHECK(lim.should_poll(220, 64 * MiB, false));    // elapsed == 120 ms
    CHECK(lim.should_poll(150, 96 * MiB, false));    // kv_step grew (new batch sequence joined)
    CHECK(lim.should_poll(150, 64 * MiB, true));     // forced poll
    // a cut of the attention cache shrinks the step and can come within the interval of the poll that found the card full: the
    // engine resets the limiter then (Engine::demote_kv()), and the next poll must go through
    lim.record_poll(1000, 96 * MiB, s);
    CHECK(!lim.should_poll(1050, 64 * MiB, false));  // the step shrank: no new poll within the interval
    lim.reset();
    CHECK(lim.should_poll(1050, 64 * MiB, false));   // after a reset, always
}

void test_kv_step_and_overflow_safety() {
    // Non-pool mode (pg_ == 0): caller passes grain_ (e.g. 2 MiB); unit fallback must never divide by zero.
    const std::vector<KvStepEntry> entries = {
        {256 * 1024, 1},   // seq 0 K
        {256 * 1024, 1},   // seq 0 V
        {256 * 1024, 1},   // seq 1 K
        {256 * 1024, 1},   // seq 1 V
    };
    const size_t step = compute_kv_step_bytes(128, 2 * 1024 * 1024, entries);
    // Each entry: 128 * 256 KiB = 32 MiB -> total across 2 sequences = 128 MiB.
    CHECK(step == 128 * 1024 * 1024);
    CHECK(compute_kv_step_bytes(128, 0, {{1024, 1}}) == 128 * 1024);

    // Saturating math near UINT64_MAX must not wrap.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = std::numeric_limits<uint64_t>::max() - 1024;
    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = std::numeric_limits<uint64_t>::max() - 512;
    snap.dxgi_usage_bytes = std::numeric_limits<uint64_t>::max() - 4096;
    snap.cuda_free_bytes = 100 * MiB;
    snap.extra_need_bytes = 4096;
    const VramPressureDecision ov = evaluate_vram_budget(cfg, snap);
    CHECK(ov.action == VramPressureAction::ShrinkAndFree);
    CHECK(!ov.can_cover_need);
    CHECK(ov.shrink_target_bytes > 0);

    // INT64_MAX rows with per=2 must not overflow signed int64_t addition in ceiling division.
    const size_t huge_kv = compute_kv_step_bytes(std::numeric_limits<int64_t>::max(), 1, {KvStepEntry{1, 2}});
    CHECK(huge_kv == (size_t(1) << 62));
}

void test_separate_grow_reserve_honored_over_shrink_cap() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1024 * MiB;        // ShrinkAndFree floor (e.g. kPoolRuntimeCapMib)
    cfg.grow_reserve_bytes = 2560 * MiB;   // Explicit --vram-reserve-mib 2560
    cfg.wddm_floor_bytes = 1024 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    // 1800 MiB free: above 1024 MiB shrink floor, below 2560 MiB grow reserve -> Hold (must NOT steal reserve).
    VramBudgetSnapshot s1{};
    s1.dxgi_valid = true;
    s1.dxgi_budget_bytes = 7500 * MiB;
    s1.dxgi_usage_bytes = 4600 * MiB;  // 2900 MiB DXGI room
    s1.cuda_free_bytes = 1800 * MiB;
    s1.kv_step_bytes = 32 * MiB;
    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.effective_margin_bytes == 1024 * MiB);
    CHECK(d1.grow_margin_bytes == 2560 * MiB);
    CHECK(d1.action == VramPressureAction::Hold);
    CHECK(d1.grow_budget_bytes == 0);

    // 900 MiB free: below 1024 MiB shrink floor -> ShrinkAndFree by 124 MiB.
    VramBudgetSnapshot s2 = s1;
    s2.cuda_free_bytes = 900 * MiB;
    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 124 * MiB);

    // 3000 MiB free and 2900 MiB DXGI room: above 2560 + 64 = 2624 -> GrowCache bounded by min(dxgi, cuda) headroom.
    VramBudgetSnapshot s3 = s1;
    s3.cuda_free_bytes = 3000 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(cfg, s3);
    CHECK(d3.action == VramPressureAction::GrowCache);
    CHECK(d3.grow_margin_bytes == 2560 * MiB);
    CHECK(d3.grow_budget_bytes == 276 * MiB);  // 7500 - 4600 - 2624 = 276 MiB
}

void test_small_card_deadband_avoids_false_panic_shrink() {
    // 8 GB GPU (Linux or Windows) with default 256 MiB load reserve -> keep = 128 MiB, shrink floor = 64 MiB.
    // Post-load CUDA graph captures + cuBLAS workspace (~180 MiB) leave ~76 MiB free: must Hold, not ShrinkAndFree.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 64 * MiB;
    cfg.grow_reserve_bytes = 128 * MiB;
    cfg.wddm_floor_bytes = 64 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot post_graphs{};
    post_graphs.dxgi_valid = true;
    post_graphs.dxgi_budget_bytes = 7200 * MiB;
    post_graphs.dxgi_usage_bytes = 7100 * MiB;   // 100 MiB DXGI room >= 64 MiB floor
    post_graphs.cuda_free_bytes = 76 * MiB;      // 76 MiB >= 64 MiB floor, < 128 + 64 MiB grow
    post_graphs.kv_step_bytes = 16 * MiB;
    const VramPressureDecision d_hold = evaluate_vram_budget(cfg, post_graphs);
    CHECK(d_hold.action == VramPressureAction::Hold);
    CHECK(d_hold.can_cover_need);

    // Genuine external VRAM hog drops cuda_free to 30 MiB -> ShrinkAndFree must still fire immediately.
    VramBudgetSnapshot hog = post_graphs;
    hog.cuda_free_bytes = 30 * MiB;
    const VramPressureDecision d_shrink = evaluate_vram_budget(cfg, hog);
    CHECK(d_shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_shrink.shrink_target_bytes == 34 * MiB);

    // Genuine WDDM DXGI pressure (usage within 20 MiB of budget) -> ShrinkAndFree must still fire before spill.
    VramBudgetSnapshot wddm_hog = post_graphs;
    wddm_hog.dxgi_usage_bytes = 7180 * MiB;
    const VramPressureDecision d_wddm = evaluate_vram_budget(cfg, wddm_hog);
    CHECK(d_wddm.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_wddm.shrink_target_bytes == 44 * MiB);

    // After external hog exits (300 MiB free and DXGI room) -> GrowCache recovers experts.
    VramBudgetSnapshot recovered = post_graphs;
    recovered.dxgi_usage_bytes = 6800 * MiB;
    recovered.cuda_free_bytes = 300 * MiB;
    const VramPressureDecision d_grow = evaluate_vram_budget(cfg, recovered);
    CHECK(d_grow.action == VramPressureAction::GrowCache);
    CHECK(d_grow.grow_budget_bytes == 140 * MiB);   // 300 - (128 + 2*16) = 140 MiB
}

void test_vpool_claim_step_dxgi_vs_physical() {
    // Issue #534 scenario: 8188 MiB display-less dGPU (e.g. RTX 4060 Laptop with display on iGPU).
    // Windows DXGI reports a 7188 MiB budget; model + dense weights already occupy 3260 MiB (cuda_free = 4928 MiB).
    // With reserve = 256 MiB, default DXGI budget stops at 7188 - 3260 - 256 = 3672 MiB;
    // opt-in physical mode claims up to 4928 - 256 = 4672 MiB (+1000 MiB) while strictly keeping 256 MiB free.
    auto simulate_claim = [](bool ignore_dxgi, uint64_t initial_cuda_free, uint64_t dxgi_budget,
                             uint64_t initial_dxgi_usage, uint64_t margin, uint64_t limit) -> uint64_t {
        constexpr uint64_t kPage = 2 * MiB;
        constexpr uint64_t kStep = 256 * MiB;
        uint64_t pool = 0;
        uint64_t cuda_free = initial_cuda_free;
        uint64_t dxgi_usage = initial_dxgi_usage;
        for (int iter = 0; iter < 128; ++iter) {
            VpoolClaimStepInput in{};
            in.ignore_dxgi_budget = ignore_dxgi;
            in.dxgi_valid = true;
            in.dxgi_budget_bytes = dxgi_budget;
            in.dxgi_usage_bytes = dxgi_usage;
            in.cuda_free_bytes = cuda_free;
            in.margin_bytes = margin;
            in.page_bytes = kPage;
            in.step_bytes = kStep;
            in.current_pool_bytes = pool;
            in.limit_bytes = limit;
            const uint64_t room = compute_vpool_claim_step(in);
            if (room == 0) break;
            CHECK(room <= kStep);
            const uint64_t got = (room / kPage) * kPage;
            CHECK(got >= kPage);
            CHECK(got <= cuda_free);
            pool += got;
            cuda_free -= got;
            dxgi_usage += got;
        }
        // Physical margin invariant must ALWAYS hold in both modes.
        CHECK(cuda_free >= margin);
        CHECK(pool <= limit);
        return pool;
    };

    const uint64_t model_limit = 19374 * MiB;
    const uint64_t dxgi_claimed =
        simulate_claim(/*ignore_dxgi=*/false, 4928 * MiB, 7188 * MiB, 3260 * MiB, 256 * MiB, model_limit);
    // Exact match to Issue #534 log: 7188 - 3260 - 256 = 3672 MiB claimed under DXGI budget.
    CHECK(dxgi_claimed == 3672 * MiB);

    const uint64_t phys_claimed =
        simulate_claim(/*ignore_dxgi=*/true, 4928 * MiB, 7188 * MiB, 3260 * MiB, 256 * MiB, model_limit);
    // Physical mode claims 4928 - 256 = 4672 MiB (+1000 MiB over DXGI), leaving exact 256 MiB physical margin.
    CHECK(phys_claimed == 4672 * MiB);
    CHECK(phys_claimed == dxgi_claimed + 1000 * MiB);

    // Model limit smaller than physical free caps the claim even in physical mode.
    const uint64_t capped_claimed =
        simulate_claim(/*ignore_dxgi=*/true, 4928 * MiB, 7188 * MiB, 3260 * MiB, 256 * MiB, 1024 * MiB);
    CHECK(capped_claimed == 1024 * MiB);

    // Exact page boundary: cuda_free == margin + page returns 0; margin + 2*page returns 2*page.
    VpoolClaimStepInput edge{};
    edge.ignore_dxgi_budget = true;
    edge.cuda_free_bytes = 258 * MiB;   // == margin (256) + page (2)
    edge.margin_bytes = 256 * MiB;
    edge.page_bytes = 2 * MiB;
    edge.step_bytes = 256 * MiB;
    edge.limit_bytes = 4096 * MiB;
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.cuda_free_bytes = 260 * MiB;   // margin (256) + 4 MiB -> claims 4 MiB, leaves 256 MiB
    CHECK(compute_vpool_claim_step(edge) == 4 * MiB);

    edge.cuda_free_bytes = 256 * MiB;
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.cuda_free_bytes = 100 * MiB;   // below margin
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.cuda_free_bytes = 2000 * MiB;
    edge.margin_bytes = std::numeric_limits<uint64_t>::max() - MiB;
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.margin_bytes = 256 * MiB;
    edge.page_bytes = 0;
    CHECK(compute_vpool_claim_step(edge) == 0);
}

void test_evaluate_vram_budget_ignore_dxgi_physical_mode() {
    // Issue #534 runtime guard: once physical pool fills above DXGI budget (7930 MiB > 7188 MiB),
    // default mode would immediately ShrinkAndFree back to DXGI budget; opt-in physical mode holds
    // while physical cuda_free stays above margin, still shrinks on real physical VRAM pressure,
    // and recovers when physical cuda_free returns.
    VramBudgetConfig default_cfg{};
    default_cfg.wddm_active = true;
    default_cfg.reserve_bytes = 128 * MiB;
    default_cfg.grow_reserve_bytes = 256 * MiB;
    default_cfg.wddm_floor_bytes = 128 * MiB;
    default_cfg.arena_hysteresis_bytes = 64 * MiB;
    default_cfg.ignore_dxgi_budget = false;

    VramBudgetConfig phys_cfg = default_cfg;
    phys_cfg.ignore_dxgi_budget = true;

    VramBudgetSnapshot over_dxgi{};
    over_dxgi.dxgi_valid = true;
    over_dxgi.dxgi_budget_bytes = 7188 * MiB;
    over_dxgi.dxgi_usage_bytes = 7930 * MiB;   // 742 MiB over DXGI budget
    over_dxgi.cuda_free_bytes = 200 * MiB;     // healthy physical headroom (>= 128 MiB shrink floor)
    over_dxgi.kv_step_bytes = 16 * MiB;

    const VramPressureDecision d_def = evaluate_vram_budget(default_cfg, over_dxgi);
    CHECK(d_def.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d_def.can_cover_need);
    CHECK(d_def.shrink_target_bytes == 870 * MiB);   // 7930 + 128 - 7188

    const VramPressureDecision d_phys_hold = evaluate_vram_budget(phys_cfg, over_dxgi);
    CHECK(d_phys_hold.action == VramPressureAction::Hold);
    CHECK(d_phys_hold.can_cover_need);

    // Real physical VRAM pressure (another process takes 120 MiB on the dGPU) still triggers ShrinkAndFree.
    VramBudgetSnapshot phys_pressure = over_dxgi;
    phys_pressure.cuda_free_bytes = 80 * MiB;   // below 128 MiB floor
    const VramPressureDecision d_phys_shrink = evaluate_vram_budget(phys_cfg, phys_pressure);
    CHECK(d_phys_shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d_phys_shrink.can_cover_need);
    CHECK(d_phys_shrink.shrink_target_bytes == 48 * MiB);   // 128 - 80

    // KV growth covered from vpool_ handles succeeds in physical mode even while dxgi_usage > dxgi_budget.
    VramBudgetSnapshot kv_from_pool = over_dxgi;
    kv_from_pool.vpool_bytes = 128 * MiB;
    kv_from_pool.extra_need_bytes = 64 * MiB;
    const VramPressureDecision d_kv_def = evaluate_vram_budget(default_cfg, kv_from_pool);
    CHECK(!d_kv_def.can_cover_need);
    const VramPressureDecision d_kv_phys = evaluate_vram_budget(phys_cfg, kv_from_pool);
    CHECK(d_kv_phys.can_cover_need);
    CHECK(d_kv_phys.action != VramPressureAction::ShrinkAndFree);

    // Physical headroom recovery allows GrowCache even while dxgi_usage remains above dxgi_budget.
    VramBudgetSnapshot phys_recover = over_dxgi;
    phys_recover.cuda_free_bytes = 400 * MiB;   // > 256 + 2*16 + 64 = 352 MiB
    const VramPressureDecision d_phys_grow = evaluate_vram_budget(phys_cfg, phys_recover);
    CHECK(d_phys_grow.action == VramPressureAction::GrowCache);
    CHECK(d_phys_grow.grow_budget_bytes == 112 * MiB);   // 400 - (256 + 32)
}

void test_wddm_vpool_kv_growth_no_dxgi_double_count() {
    // Windows 11 8 GB WDDM scenario (7,131 MiB DXGI budget, 6,620 MiB DXGI usage including 386 MiB of arena_ handles
    // just unmapped into vpool_ without cuMemRelease, 256 MiB runtime shrink reserve, growing KV by 384 MiB):
    // subtracting from_pool = min(386, 384) = 384 MiB leaves ext_more = 0 and spare vpool = 2 MiB -> satisfies
    // can_cover_need without false KvFull, whereas genuine external shortfall (only 128 MiB in vpool_, ext_more =
    // 256 MiB -> 6620 + 256 + 256 = 7132 > 7131) still triggers ShrinkAndFree.
    VramBudgetConfig wcfg{};
    wcfg.wddm_active = true;
    wcfg.reserve_bytes = 256 * MiB;
    wcfg.grow_reserve_bytes = 512 * MiB;
    wcfg.wddm_floor_bytes = 256 * MiB;
    wcfg.arena_hysteresis_bytes = 64 * MiB;

    const uint64_t more_b = 384 * MiB;
    const uint64_t have_b = 386 * MiB;
    const uint64_t from_pool_b = std::min(have_b, more_b);
    VramBudgetSnapshot s_covered{};
    s_covered.dxgi_valid = true;
    s_covered.dxgi_budget_bytes = 7131 * MiB;
    s_covered.dxgi_usage_bytes = 6620 * MiB;
    s_covered.cuda_free_bytes = 1100 * MiB;
    s_covered.vpool_bytes = have_b - from_pool_b;
    s_covered.extra_need_bytes = more_b - from_pool_b;
    const VramPressureDecision d_covered = evaluate_vram_budget(wcfg, s_covered);
    CHECK(d_covered.can_cover_need);
    CHECK(d_covered.action != VramPressureAction::ShrinkAndFree);

    const uint64_t short_have_b = 128 * MiB;
    const uint64_t short_from_b = std::min(short_have_b, more_b);
    VramBudgetSnapshot s_short = s_covered;
    s_short.vpool_bytes = short_have_b - short_from_b;
    s_short.extra_need_bytes = more_b - short_from_b;
    const VramPressureDecision d_short = evaluate_vram_budget(wcfg, s_short);
    CHECK(!d_short.can_cover_need);
    CHECK(d_short.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_short.shrink_target_bytes == 1 * MiB);   // 6620 + 256 + 256 - 7131 = 1 MiB
}

// Issue #579: --vram-pool-physical changed nothing because, under WDDM, cudaMemGetInfo's free figure is capped by the
// DXGI budget too (dxgi_used + cuda_free == 7188 MiB in every log line).  On that RTX 4060 Laptop 8 GB with 3260 MiB
// used, CUDA reads 7188 - 3260 = 3928 MiB free while the card (NVML) has 8188 - 3260 = 4928 MiB.
void test_vram_physical_sizing_free_579() {
    // the switch off (default): sizing_free_bytes() returns CUDA's figure untouched, whatever a reader would say
    CHECK(!vram_physical_on());
    CHECK(sizing_free_bytes(3928 * MiB) == 3928 * MiB);
    CHECK(pick_sizing_free(false, true, 4928 * MiB, 3928 * MiB) == 3928 * MiB);
    // on, and the card answered: its figure; on, but it did not answer: CUDA's
    CHECK(pick_sizing_free(true, true, 4928 * MiB, 3928 * MiB) == 4928 * MiB);
    CHECK(pick_sizing_free(true, false, 0, 3928 * MiB) == 3928 * MiB);

    static bool answer = true;
    vram_physical_reader().store(+[](size_t& f) {
        f = (size_t) (4928 * MiB);
        return answer;
    });
    CHECK(vram_physical_on());
    CHECK(sizing_free_bytes(3928 * MiB) == 4928 * MiB);
    answer = false;
    CHECK(sizing_free_bytes(3928 * MiB) == 3928 * MiB);
    vram_physical_reader().store(nullptr);
    CHECK(!vram_physical_on());

    // The pool's claim with DXGI ignored, fed CUDA's capped figure (the #579 bug) and the card's (the fix).
    auto claim = [](uint64_t free_now) {
        uint64_t pool = 0;
        for (int i = 0; i < 128; ++i) {
            VpoolClaimStepInput in{};
            in.ignore_dxgi_budget = true;
            in.dxgi_valid = true;
            in.dxgi_budget_bytes = 7188 * MiB;
            in.dxgi_usage_bytes = 3260 * MiB + pool;
            in.cuda_free_bytes = free_now - pool;
            in.margin_bytes = 256 * MiB;
            in.page_bytes = 2 * MiB;
            in.step_bytes = 256 * MiB;
            in.current_pool_bytes = pool;
            in.limit_bytes = 19374 * MiB;
            const uint64_t room = compute_vpool_claim_step(in) / (2 * MiB) * (2 * MiB);
            if (room == 0) break;
            pool += room;
        }
        return pool;
    };
    CHECK(claim(3928 * MiB) == 3672 * MiB);   // the #579 log: the same 3672 MiB as under the budget
    CHECK(claim(4928 * MiB) == 4672 * MiB);   // the card's figure: +1000 MiB, 256 MiB still kept free

    // The runtime guard once the cache sits past the budget: CUDA's figure reads ~0 there and would shrink it back;
    // the card's figure (300 MiB really free) holds.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 128 * MiB;
    cfg.grow_reserve_bytes = 256 * MiB;
    cfg.wddm_floor_bytes = 128 * MiB;
    cfg.ignore_dxgi_budget = true;
    VramBudgetSnapshot past{};
    past.dxgi_valid = true;
    past.dxgi_budget_bytes = 7188 * MiB;
    past.dxgi_usage_bytes = 7888 * MiB;
    past.cuda_free_bytes = 0;   // CUDA's figure past the budget
    CHECK(evaluate_vram_budget(cfg, past).action == VramPressureAction::ShrinkAndFree);
    past.cuda_free_bytes = 300 * MiB;   // the card's
    CHECK(evaluate_vram_budget(cfg, past).action == VramPressureAction::Hold);
}

void test_wddm_margin_env_parsing() {
    CHECK(parse_wddm_vram_floor_bytes(nullptr) == kDefaultWddmVramFloorBytes);
    CHECK(parse_wddm_vram_floor_bytes("") == kDefaultWddmVramFloorBytes);
    CHECK(parse_wddm_vram_floor_bytes("512") == 512 * MiB);
    CHECK(parse_wddm_vram_floor_bytes("1024") == 1 * GiB);
    CHECK(parse_wddm_vram_floor_bytes("0") == 0);
    CHECK(parse_wddm_vram_floor_bytes("-128") == 0);
}

void test_stale_dxgi_reclaim_stops_shrink_spiral() {
    // Reproduces WDDM HIP sawtooth (e.g. RX 7800 XT #509 / RX 9070 XT): after vmm_unmap frees 192 MiB,
    // cuda_free increases immediately while DXGI CurrentUsage stays stale at 12042 MiB.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1280 * MiB;
    cfg.wddm_floor_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    DxgiReclaimTracker tracker;

    VramBudgetSnapshot s0{};
    s0.dxgi_valid = true;
    s0.dxgi_budget_bytes = 13183 * MiB;
    s0.dxgi_usage_bytes = 12042 * MiB;
    s0.cuda_free_bytes = 1361 * MiB;
    s0.pending_dxgi_reclaim_bytes = tracker.observe(s0.dxgi_valid, s0.dxgi_usage_bytes);
    const VramPressureDecision d0 = evaluate_vram_budget(cfg, s0);
    CHECK(d0.action == VramPressureAction::ShrinkAndFree);
    CHECK(d0.shrink_target_bytes == 139 * MiB);  // 12042 + 1280 - 13183

    // Engine shrinks one 192 MiB arena piece.
    tracker.note_reclaim(s0.dxgi_valid, s0.dxgi_usage_bytes, 192 * MiB);

    // Next poll: DXGI stays frozen at 12042 MiB while cuda_free rose to 1553 MiB.
    // Must Hold (no repeat ShrinkAndFree, and no GrowCache while raw DXGI still shows tight usage).
    VramBudgetSnapshot s1 = s0;
    s1.cuda_free_bytes = 1553 * MiB;
    s1.pending_dxgi_reclaim_bytes = tracker.observe(s1.dxgi_valid, s1.dxgi_usage_bytes);
    CHECK(s1.pending_dxgi_reclaim_bytes == 192 * MiB);
    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.action == VramPressureAction::Hold);

    // Real external pressure drops DXGI budget further: must still ShrinkAndFree immediately.
    VramBudgetSnapshot s2 = s1;
    s2.dxgi_budget_bytes = 12900 * MiB;
    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 230 * MiB);  // (12042 - 192) + 1280 - 12900

    // Partial DXGI drop retires reflected portion cleanly.
    CHECK(tracker.observe(true, 11942 * MiB) == 92 * MiB);
    // Full drop retires remaining credit.
    CHECK(tracker.observe(true, 11850 * MiB) == 0);

    // Any DXGI increase resets stale credit immediately so new usage is never masked.
    tracker.note_reclaim(true, 12000 * MiB, 256 * MiB);
    CHECK(tracker.observe(true, 12010 * MiB) == 0);

    // Subsequent engine growth deducts pending credit.
    tracker.note_reclaim(true, 12000 * MiB, 256 * MiB);
    tracker.note_alloc(128 * MiB);
    CHECK(tracker.pending_bytes() == 128 * MiB);
    tracker.note_alloc(128 * MiB);
    CHECK(tracker.pending_bytes() == 0);

    // Reclaim 512 MiB then allocate 256 MiB (e.g. cover()/take_prompt()) -> once DXGI drops 256 MiB, pending == 0.
    tracker.reset();
    tracker.note_reclaim(true, 12000 * MiB, 512 * MiB);
    tracker.note_alloc(256 * MiB);
    CHECK(tracker.pending_bytes() == 256 * MiB);
    CHECK(tracker.observe(true, 11744 * MiB) == 0);
}

void test_wddm_margin_override_changes_vmm_decisions() {
    // Explicit STRATA_WDDM_MARGIN_MIB=0 must relax DXGI floor below reserve_bytes on VMM, while
    // explicit STRATA_WDDM_MARGIN_MIB=2048 must enforce a 2048 MiB DXGI floor above reserve_bytes.
    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 8000 * MiB;
    snap.dxgi_usage_bytes = 7850 * MiB;  // dxgi_free = 150 MiB
    snap.cuda_free_bytes = 2500 * MiB;   // cuda_free plenty

    // Default (unset): reserve = 512 MiB -> DXGI 150 < 512 => ShrinkAndFree.
    VramBudgetConfig cfg_def{};
    cfg_def.wddm_active = true;
    cfg_def.reserve_bytes = 512 * MiB;
    cfg_def.grow_reserve_bytes = 1024 * MiB;
    cfg_def.wddm_floor_bytes = 512 * MiB;
    CHECK(evaluate_vram_budget(cfg_def, snap).action == VramPressureAction::ShrinkAndFree);
    CHECK(reclaimable_cache_headroom_bytes(cfg_def, snap, 64 * MiB) == 0);

    // Explicit STRATA_WDDM_MARGIN_MIB=0: relaxes DXGI floor to 0 while keeping CUDA effective/grow margins intact.
    VramBudgetConfig cfg_zero = cfg_def;
    cfg_zero.wddm_floor_override = true;
    cfg_zero.wddm_floor_bytes = parse_wddm_vram_floor_bytes("0");
    const VramPressureDecision d_zero = evaluate_vram_budget(cfg_zero, snap);
    CHECK(d_zero.action == VramPressureAction::GrowCache);
    CHECK(d_zero.effective_margin_bytes == 512 * MiB);
    CHECK(d_zero.grow_margin_bytes == 1024 * MiB);
    CHECK(reclaimable_cache_headroom_bytes(cfg_zero, snap, 64 * MiB) == 86 * MiB);

    // Explicit STRATA_WDDM_MARGIN_MIB=2048: DXGI floor becomes 2048 MiB even when reserve_bytes=512 MiB.
    VramBudgetSnapshot snap_hi{};
    snap_hi.dxgi_valid = true;
    snap_hi.dxgi_budget_bytes = 10000 * MiB;
    snap_hi.dxgi_usage_bytes = 8500 * MiB;  // dxgi_free = 1500 MiB (> 1024 grow_reserve, < 2048 override)
    snap_hi.cuda_free_bytes = 3000 * MiB;
    VramBudgetConfig cfg_hi = cfg_def;
    cfg_hi.wddm_floor_override = true;
    cfg_hi.wddm_floor_bytes = parse_wddm_vram_floor_bytes("2048");
    const VramPressureDecision d_hi = evaluate_vram_budget(cfg_hi, snap_hi);
    CHECK(d_hi.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_hi.shrink_target_bytes == 548 * MiB);  // 8500 + 2048 - 10000
    CHECK(d_hi.effective_margin_bytes == 512 * MiB);
    CHECK(reclaimable_cache_headroom_bytes(cfg_hi, snap_hi, 64 * MiB) == 0);
}

void test_plan_vpool_resize_pre_unmap_and_bounded_reclaim() {
    // 2B: Pre-unmap WDDM snapshot (arena still committed in DXGI CurrentUsage) detects shortfall when raising reserve
    // for elastic vision, whereas an inflated post-unmap DXGI usage would have falsely seen surplus.
    VramBudgetSnapshot pre_unmap{};
    pre_unmap.dxgi_valid = true;
    pre_unmap.dxgi_budget_bytes = 7100 * MiB;
    pre_unmap.dxgi_usage_bytes = 6600 * MiB;  // dxgi_room = 500 MiB (arena committed)
    pre_unmap.cuda_free_bytes = 900 * MiB;
    const VpoolResizePlan p_shrink = plan_vpool_resize(pre_unmap, /*ignore_dxgi=*/false, 1700 * MiB, 2 * MiB, 15000 * MiB);
    CHECK(p_shrink.release_bytes == 1200 * MiB);
    CHECK(p_shrink.claim_cap_bytes == 0);

    // 2A: Lowering reserve back down after vision exits bounds reclaim cap to raw (dxgi_room - target_reserve),
    // ignoring stale pending_dxgi_reclaim_bytes and never passing an uncapped 15 GiB room_cap into WDDM cuMemCreate.
    VramBudgetSnapshot after_vision{};
    after_vision.dxgi_valid = true;
    after_vision.dxgi_budget_bytes = 7100 * MiB;
    after_vision.dxgi_usage_bytes = 5400 * MiB;  // raw dxgi_room = 1700 MiB
    after_vision.pending_dxgi_reclaim_bytes = 600 * MiB;  // stale credit must NOT inflate reclaim cap
    after_vision.cuda_free_bytes = 2500 * MiB;
    const VpoolResizePlan p_reclaim =
        plan_vpool_resize(after_vision, /*ignore_dxgi=*/false, 500 * MiB, 2 * MiB, 15000 * MiB);
    CHECK(p_reclaim.release_bytes == 0);
    CHECK(p_reclaim.claim_cap_bytes == 1200 * MiB);  // min(15000, 1700 - 500)

    // Physical mode (--vram-physical): ignores DXGI and bounds reclaim by cuda_free - target_reserve.
    const VpoolResizePlan p_phys =
        plan_vpool_resize(after_vision, /*ignore_dxgi=*/true, 500 * MiB, 2 * MiB, 15000 * MiB);
    CHECK(p_phys.release_bytes == 0);
    CHECK(p_phys.claim_cap_bytes == 2000 * MiB);  // min(15000, 2500 - 500)
}

void test_reclaimable_headroom_honors_grow_reserve_and_raw_dxgi() {
    // Reproduces #597 hysteresis re-grow churn: pool_on_ shrink floor = 1024 MiB, grow floor = 2048 MiB,
    // free VRAM = 1800 MiB (between 1024 and 2048). Reclaimable headroom for end_read/narrow_stage must be 0,
    // even when stale pending_dxgi_reclaim_bytes is non-zero.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1024 * MiB;
    cfg.grow_reserve_bytes = 2048 * MiB;
    cfg.wddm_floor_bytes = 1024 * MiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 15000 * MiB;
    snap.dxgi_usage_bytes = 13200 * MiB;
    snap.cuda_free_bytes = 1800 * MiB;
    snap.pending_dxgi_reclaim_bytes = 512 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 64 * MiB) == 0);

    // Above grow_reserve_bytes + slack (2048 + 64 = 2112 MiB), only raw headroom above 2112 MiB is reclaimable.
    snap.cuda_free_bytes = 2500 * MiB;
    snap.dxgi_usage_bytes = 12700 * MiB;  // dxgi_free = 2300 MiB -> min(388, 188) = 188 MiB
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 64 * MiB) == 188 * MiB);
}

void test_vpool_post_prompt_expert_cache_recovery_677() {
    // Issue #677 exact Windows RTX 4060 8 GB --vram-pool trace:
    // After a 67K prompt unmaps prompt/stage/carry buffers into vpool_, vpool_ holds 3244 MiB idle while
    // dxgi=6186/6303 MiB and cuda_free=117 MiB (11 MiB below 128 MiB shrink floor).
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 128 * MiB;
    cfg.grow_reserve_bytes = 256 * MiB;
    cfg.wddm_floor_bytes = 128 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot s_end_read{};
    s_end_read.dxgi_valid = true;
    s_end_read.dxgi_budget_bytes = 6303 * MiB;
    s_end_read.dxgi_usage_bytes = 6186 * MiB;  // includes 3244 MiB idle vpool_
    s_end_read.cuda_free_bytes = 117 * MiB;    // 11 MiB below 128 MiB reserve
    s_end_read.vpool_bytes = 3244 * MiB;
    s_end_read.kv_step_bytes = 16 * MiB;

    // 1. plan_pool_reclaim_headroom() releases only the 11 MiB deficit from idle vpool_ and reclaims the rest.
    const VpoolReclaimPlan p1 = plan_pool_reclaim_headroom(cfg, s_end_read, 64 * MiB);
    CHECK(p1.release_bytes == 11 * MiB);
    CHECK(p1.reclaim_bytes == 3169 * MiB);  // 3244 - 11 - 64

    // 2. Once 12 MiB (2 MiB page-rounded) is released from vpool_, evaluate_vram_budget() must return GrowCache
    //    (not Hold) without double-counting idle vpool_ in dxgi_usage_bytes.
    VramBudgetSnapshot s_after_rel = s_end_read;
    s_after_rel.dxgi_usage_bytes -= 12 * MiB;  // 6174 MiB
    s_after_rel.cuda_free_bytes += 12 * MiB;   // 129 MiB
    s_after_rel.vpool_bytes -= 12 * MiB;       // 3232 MiB
    const VramPressureDecision d_grow = evaluate_vram_budget(cfg, s_after_rel);
    CHECK(d_grow.action == VramPressureAction::GrowCache);
    CHECK(d_grow.grow_budget_bytes == 3073 * MiB);  // (129 + 3232) - (256 + 32) = 3073 MiB

    // 3. After trim_kv() returns another 1055 MiB to vpool_, dxgi_usage stays 6174 MiB but GrowCache sees it.
    VramBudgetSnapshot s_after_trim = s_after_rel;
    s_after_trim.vpool_bytes += 1055 * MiB;    // 4287 MiB
    const VramPressureDecision d_trim = evaluate_vram_budget(cfg, s_after_trim);
    CHECK(d_trim.action == VramPressureAction::GrowCache);
    CHECK(d_trim.grow_budget_bytes == 4128 * MiB);  // (129 + 4287) - (256 + 32) = 4128 MiB

    // 4. After grow_cache() remaps 3073 MiB out of vpool_ into arena_ (vpool=159 MiB, dxgi unchanged),
    //    evaluate_vram_budget() settles at Hold (stable fixed point, zero oscillation).
    VramBudgetSnapshot s_settled = s_after_rel;
    s_settled.vpool_bytes -= 3073 * MiB;       // 159 MiB
    const VramPressureDecision d_settled = evaluate_vram_budget(cfg, s_settled);
    CHECK(d_settled.action == VramPressureAction::Hold);

    // 5. #597 non-regression: severe external DXGI pressure exceeding idle vpool_ returns {0, 0} from
    //    plan_pool_reclaim_headroom() and still triggers ShrinkAndFree in evaluate_vram_budget().
    VramBudgetSnapshot s_severe{};
    s_severe.dxgi_valid = true;
    s_severe.dxgi_budget_bytes = 6303 * MiB;
    s_severe.dxgi_usage_bytes = 6675 * MiB;    // 6675 + 128 - 6303 = 500 MiB over budget
    s_severe.cuda_free_bytes = 200 * MiB;
    s_severe.vpool_bytes = 100 * MiB;          // idle pool cannot cover 500 MiB deficit
    const VpoolReclaimPlan p_severe = plan_pool_reclaim_headroom(cfg, s_severe, 64 * MiB);
    CHECK(p_severe.release_bytes == 0);
    CHECK(p_severe.reclaim_bytes == 0);
    const VramPressureDecision d_severe = evaluate_vram_budget(cfg, s_severe);
    CHECK(d_severe.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_severe.shrink_target_bytes == 500 * MiB);

    // 6. Small pool where releasing deficit leaves <= slack avoids pointless release.
    VramBudgetSnapshot s_tiny = s_end_read;
    s_tiny.vpool_bytes = 50 * MiB;             // 50 - 11 = 39 <= 64 MiB slack
    const VpoolReclaimPlan p_tiny = plan_pool_reclaim_headroom(cfg, s_tiny, 64 * MiB);
    CHECK(p_tiny.release_bytes == 0);
    CHECK(p_tiny.reclaim_bytes == 0);

    // 7. Stale DXGI overrun (raw dxgi_usage > dxgi_budget, cleared only by pending_dxgi_reclaim_bytes) still
    //    subtracts the raw overrun from dxgi_headroom instead of clamping it to 0.
    VramBudgetSnapshot s_stale{};
    s_stale.dxgi_valid = true;
    s_stale.dxgi_budget_bytes = 7000 * MiB;
    s_stale.dxgi_usage_bytes = 7050 * MiB;     // 50 MiB raw overrun
    s_stale.pending_dxgi_reclaim_bytes = 200 * MiB;
    s_stale.cuda_free_bytes = 500 * MiB;
    s_stale.vpool_bytes = 500 * MiB;
    s_stale.kv_step_bytes = 16 * MiB;          // keep_with_slack = 288 MiB
    const VramPressureDecision d_stale = evaluate_vram_budget(cfg, s_stale);
    CHECK(d_stale.action == VramPressureAction::GrowCache);
    // dxgi_effective_grow_usage = 7050 - 500 = 6550; dxgi_headroom = 7000 - (6550 + 288) = 162 MiB.
    CHECK(d_stale.grow_budget_bytes == 162 * MiB);
}

void test_kv_growth_fallback_low_vram_742() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 256 * MiB;
    cfg.wddm_floor_bytes = 512 * MiB;

    // 1. --vram-pool holds all `more` bytes (132 MiB needed, 132 MiB already in pool -> ext_more == 0):
    //    mapping already-allocated pool handles takes 0 new VRAM and must succeed even under tight WDDM DXGI.
    VramBudgetSnapshot s_pool{};
    s_pool.dxgi_valid = true;
    s_pool.dxgi_budget_bytes = 3600 * MiB;
    s_pool.dxgi_usage_bytes = 3520 * MiB;   // only 80 MiB below budget (< 256 MiB hard floor)
    s_pool.cuda_free_bytes = 40 * MiB;      // below 64 MiB floor
    s_pool.vpool_bytes = 0;                 // remaining pool after subtracting from_pool
    const VramPressureDecision d_pool = evaluate_vram_budget(cfg, s_pool);
    CHECK(!d_pool.can_cover_need);
    CHECK(kv_growth_fallback_fits(cfg, s_pool, d_pool, 132 * MiB, 132 * MiB, /*pool_on=*/true));
    // Partial pool coverage (ext_more = 44 MiB) still enforces DXGI/CUDA headroom and rejects when tight.
    CHECK(!kv_growth_fallback_fits(cfg, s_pool, d_pool, 132 * MiB, 88 * MiB, /*pool_on=*/true));

    // 2. Non-pool shrink_cache() just freed 300 MiB of experts, but WDDM DXGI usage lags by 300 MiB:
    //    deducting pending_dxgi_reclaim_bytes allows the 88 MiB KV growth instead of false KvFull.
    VramBudgetSnapshot s_lag{};
    s_lag.dxgi_valid = true;
    s_lag.dxgi_budget_bytes = 3600 * MiB;
    s_lag.dxgi_usage_bytes = 3500 * MiB;    // raw DXGI stale: 3500 + 256 + 88 > 3600
    s_lag.pending_dxgi_reclaim_bytes = 300 * MiB;  // effective usage = 3200; 3200 + 256 + 88 = 3544 <= 3600
    s_lag.cuda_free_bytes = 380 * MiB;      // 380 >= 88 + 64
    s_lag.extra_need_bytes = 88 * MiB;
    const VramPressureDecision d_lag = evaluate_vram_budget(cfg, s_lag);
    CHECK(!d_lag.can_cover_need);
    CHECK(kv_growth_fallback_fits(cfg, s_lag, d_lag, 88 * MiB, 0, /*pool_on=*/false));

    // 3. Genuine OOM (even after pending reclaim, effective DXGI exceeds budget): must still reject.
    VramBudgetSnapshot s_oom = s_lag;
    s_oom.pending_dxgi_reclaim_bytes = 50 * MiB;   // effective usage = 3450; 3450 + 256 + 88 > 3600
    CHECK(!kv_growth_fallback_fits(cfg, s_oom, d_lag, 88 * MiB, 0, /*pool_on=*/false));
}

void test_max_vram_disabled_identical_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 1024 * MiB;
    cfg.grow_reserve_bytes = 1024 * MiB;
    cfg.max_vram_bytes = 0;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 4096 * MiB;
    snap.engine_used_bytes = 8192 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.can_cover_need);
    CHECK(grow.grow_budget_bytes == 2944 * MiB);

    snap.extra_need_bytes = 3500 * MiB;
    const VramPressureDecision shrink = evaluate_vram_budget(cfg, snap);
    CHECK(shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(!shrink.can_cover_need);
    CHECK(shrink.shrink_target_bytes == 428 * MiB);

    snap.extra_need_bytes = 0;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 256 * MiB) == 2816 * MiB);
}

void test_max_vram_tighter_than_reserve_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 1024 * MiB;
    cfg.grow_reserve_bytes = 1024 * MiB;
    cfg.max_vram_bytes = 6144 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 6000 * MiB;
    snap.engine_used_bytes = 5600 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.can_cover_need);
    CHECK(grow.grow_budget_bytes == 416 * MiB);

    snap.engine_used_bytes = 6400 * MiB;
    const VramPressureDecision shrink = evaluate_vram_budget(cfg, snap);
    CHECK(shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(!shrink.can_cover_need);
    CHECK(shrink.shrink_target_bytes == 256 * MiB);
}

void test_reserve_tighter_than_max_vram_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 2048 * MiB;
    cfg.grow_reserve_bytes = 2048 * MiB;
    cfg.max_vram_bytes = 10240 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 2500 * MiB;
    snap.engine_used_bytes = 4096 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.grow_budget_bytes == 324 * MiB);

    snap.extra_need_bytes = 1000 * MiB;
    const VramPressureDecision shrink = evaluate_vram_budget(cfg, snap);
    CHECK(shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(shrink.shrink_target_bytes == 548 * MiB);
}

void test_mandatory_footprint_exceeds_max_vram_758() {
    const MaxVramCacheCapResult over = clamp_cache_budget_to_max_vram(
        3072 * MiB, 4096 * MiB, 3800 * MiB, 700 * MiB, 0);
    CHECK(over.capped_cache_bytes == 0);
    CHECK(over.mandatory_bytes == 4500 * MiB);
    CHECK(over.clamped);
    CHECK(over.mandatory_exceeds_cap);

    const MaxVramCacheCapResult exact = clamp_cache_budget_to_max_vram(
        1024 * MiB, 4096 * MiB, 3096 * MiB, 1000 * MiB, 0);
    CHECK(exact.capped_cache_bytes == 0);
    CHECK(exact.clamped);
    CHECK(!exact.mandatory_exceeds_cap);

    const MaxVramCacheCapResult sat = clamp_cache_budget_to_max_vram(
        1024 * MiB, 8192 * MiB, std::numeric_limits<uint64_t>::max() - 100, 1000 * MiB, 0);
    CHECK(sat.capped_cache_bytes == 0);
    CHECK(sat.mandatory_bytes == std::numeric_limits<uint64_t>::max());
    CHECK(sat.mandatory_exceeds_cap);

    const MaxVramCacheCapResult pooled = clamp_cache_budget_to_max_vram(
        2048 * MiB, 8192 * MiB, 8192 * MiB, 500 * MiB, 2692 * MiB);
    CHECK(pooled.capped_cache_bytes == 2048 * MiB);
    CHECK(!pooled.clamped);
    CHECK(!pooled.mandatory_exceeds_cap);
}

void test_dynamic_kv_growth_and_vpool_max_vram_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 512 * MiB;
    cfg.grow_reserve_bytes = 512 * MiB;
    cfg.max_vram_bytes = 8192 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 4096 * MiB;
    snap.engine_used_bytes = 8000 * MiB;
    snap.extra_need_bytes = 320 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(cfg, snap);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d1.can_cover_need);
    CHECK(d1.shrink_target_bytes == 128 * MiB);
    CHECK(d1.vpool_release_bytes == 0);

    VramBudgetSnapshot pool_snap{};
    pool_snap.cuda_free_bytes = 4096 * MiB;
    pool_snap.engine_used_bytes = 8192 * MiB;
    pool_snap.vpool_bytes = 512 * MiB;
    pool_snap.extra_need_bytes = 256 * MiB;
    pool_snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision d2 = evaluate_vram_budget(cfg, pool_snap);
    CHECK(d2.can_cover_need);
    CHECK(d2.action == VramPressureAction::GrowCache);
    CHECK(d2.grow_budget_bytes == 384 * MiB);

    pool_snap.extra_need_bytes = 600 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(cfg, pool_snap);
    CHECK(d3.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d3.can_cover_need);
    CHECK(d3.shrink_target_bytes == 88 * MiB);
    CHECK(d3.vpool_release_bytes == 0);
}

void test_reclaimable_cache_headroom_max_vram_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 512 * MiB;
    cfg.grow_reserve_bytes = 512 * MiB;
    cfg.max_vram_bytes = 6144 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 6000 * MiB;
    snap.engine_used_bytes = 5500 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 128 * MiB) == 516 * MiB);

    snap.engine_used_bytes = 7000 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 128 * MiB) == 0);

    snap.engine_used_bytes = 2000 * MiB;
    snap.cuda_free_bytes = 900 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 128 * MiB) == 260 * MiB);
}

void test_parse_max_vram_mib_strict_758() {
    int out = -1;
    CHECK(parse_max_vram_mib("0", out) && out == 0);
    CHECK(parse_max_vram_mib("8192", out) && out == 8192);
    CHECK(max_vram_mib_to_bytes(8192) == 8192 * MiB);
    CHECK(max_vram_mib_to_bytes(0) == 0);
    CHECK(max_vram_mib_to_bytes(-1) == 0);

    CHECK(!parse_max_vram_mib(nullptr, out));
    CHECK(!parse_max_vram_mib("", out));
    CHECK(!parse_max_vram_mib("-1", out));
    CHECK(!parse_max_vram_mib("-8192", out));
    CHECK(!parse_max_vram_mib("+8192", out));
    CHECK(!parse_max_vram_mib(" 8192", out));
    CHECK(!parse_max_vram_mib("8192mib", out));
    CHECK(!parse_max_vram_mib("abc", out));
    CHECK(!parse_max_vram_mib("99999999999999999999999", out));
}

void test_wddm_8gb_secondary_request_floor_guard() {
    // Unclamped 8 GB WDDM solo (reserve=384 MiB): secondary requests must NOT halve keep/shrink to 192/96 MiB.
    WddmRuntimeMarginInput solo{};
    solo.wddm_small_gpu = true;
    solo.reserve_mib = 384;
    const WddmRuntimeMargins m_solo = compute_wddm_runtime_margins(solo);
    CHECK(m_solo.keep_mib == 384);
    CHECK(m_solo.shrink_mib == 256);

    // Unclamped 8 GB WDDM --batch (reserve=512 MiB): hold 512 keep / 384 shrink floor (128 MiB deadband).
    WddmRuntimeMarginInput batch = solo;
    batch.batch_on = true;
    batch.reserve_mib = 512;
    const WddmRuntimeMargins m_batch = compute_wddm_runtime_margins(batch);
    CHECK(m_batch.keep_mib == 512);
    CHECK(m_batch.shrink_mib == 384);

    // Cliff-clamped 8 GB WDDM (wddm_cliff_cap > 0, already well below raw DXGI budget): compact margin below cliff.
    WddmRuntimeMarginInput cliff_solo = solo;
    cliff_solo.wddm_cliff_cap = 5500 * MiB;
    const WddmRuntimeMargins m_cliff_solo = compute_wddm_runtime_margins(cliff_solo);
    CHECK(m_cliff_solo.keep_mib == 128);
    CHECK(m_cliff_solo.shrink_mib == 96);

    WddmRuntimeMarginInput cliff_batch = batch;
    cliff_batch.wddm_cliff_cap = 5500 * MiB;
    const WddmRuntimeMargins m_cliff_batch = compute_wddm_runtime_margins(cliff_batch);
    CHECK(m_cliff_batch.keep_mib == 192);
    CHECK(m_cliff_batch.shrink_mib == 128);

    // Non-WDDM 8 GB card preserves existing half-reserve deadband (128 keep / 64 shrink).
    WddmRuntimeMarginInput linux_8g{};
    linux_8g.wddm_small_gpu = false;
    linux_8g.reserve_mib = 256;
    const WddmRuntimeMargins m_linux = compute_wddm_runtime_margins(linux_8g);
    CHECK(m_linux.keep_mib == 128);
    CHECK(m_linux.shrink_mib == 64);
}

void test_wait_with_periodic_kick() {
    // 1. Fast path: already done -> 0 ticks, immediate return.
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{true};
        int ticks = 0;
        wait_with_periodic_kick(mtx, cv, done, std::chrono::milliseconds(2), [&]() -> KickTick {
            ++ticks;
            return KickTick::Continue;
        });
        CHECK(ticks == 0);
    }

    // 2. Slow path: ticks run outside mtx while waiting, then stop polling on KickTick::Done.
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        std::atomic<int> ticks{0};
        bool lock_free_in_tick = true;
        std::thread producer([&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (ticks.load(std::memory_order_acquire) < 2 && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                done.store(true, std::memory_order_release);
            }
            cv.notify_all();
        });
        wait_with_periodic_kick(mtx, cv, done, std::chrono::milliseconds(2), [&]() -> KickTick {
            std::unique_lock<std::mutex> probe(mtx, std::try_to_lock);
            if (!probe.owns_lock()) lock_free_in_tick = false;
            const int n = ticks.fetch_add(1, std::memory_order_acq_rel) + 1;
            return n >= 2 ? KickTick::Done : KickTick::Continue;
        });
        producer.join();
        CHECK(lock_free_in_tick);
        CHECK(ticks.load() == 2);
    }

    // 3. Fault path: exception from on_tick aborts wait immediately with mtx unlocked.
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        bool threw = false;
        try {
            wait_with_periodic_kick(mtx, cv, done, std::chrono::milliseconds(2), [&]() -> KickTick {
                throw std::runtime_error("async gpu fault");
            });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        std::unique_lock<std::mutex> check_unlocked(mtx, std::try_to_lock);
        CHECK(check_unlocked.owns_lock());
    }
}

void test_engine_ledger_includes_subsystem_vram_794() {
    constexpr uint64_t kM = uint64_t(1) << 20;
    // Zero subsystem bytes matches existing ledger exactly.
    CHECK(compute_engine_ledger_vram_bytes(3000 * kM, 1000 * kM) == 4000 * kM);
    CHECK(compute_engine_ledger_vram_bytes(3000 * kM, 1000 * kM, 0) == 4000 * kM);

    // Subsystem bytes (BasinKV + DFlash2/DMTP) are included in the ledger and clamp/evaluate on non-DXGI hosts.
    const uint64_t used = compute_engine_ledger_vram_bytes(3000 * kM, 500 * kM, 700 * kM);
    CHECK(used == 4200 * kM);

    const MaxVramCacheCapResult cap = clamp_cache_budget_to_max_vram(
        /*requested_cache_bytes=*/4096 * kM,
        /*max_vram_bytes=*/6144 * kM,
        /*engine_used_bytes=*/used,
        /*post_cache_bytes=*/256 * kM,
        /*vpool_bytes=*/500 * kM);
    // active_used = 4200 - 500 = 3700; mandatory = 3700 + 256 = 3956; room = 6144 - 3956 = 2188 MiB.
    CHECK(cap.mandatory_bytes == 3956 * kM);
    CHECK(cap.capped_cache_bytes == 2188 * kM);
    CHECK(cap.clamped);
    CHECK(!cap.mandatory_exceeds_cap);

    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 512 * kM;
    cfg.grow_reserve_bytes = 512 * kM;
    cfg.max_vram_bytes = 6144 * kM;
    VramBudgetSnapshot snap{};
    snap.dxgi_valid = false;
    snap.cuda_free_bytes = 12000 * kM;
    snap.engine_used_bytes = compute_engine_ledger_vram_bytes(4500 * kM, 0, 1200 * kM);
    snap.extra_need_bytes = 600 * kM;  // 5700 + 600 = 6300 > 6144 by 156 MiB
    const VramPressureDecision d = evaluate_vram_budget(cfg, snap);
    CHECK(d.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d.can_cover_need);
    CHECK(d.shrink_target_bytes == 156 * kM);

    // Saturation check: no wrap-around near UINT64_MAX.
    CHECK(compute_engine_ledger_vram_bytes(std::numeric_limits<uint64_t>::max() - 10, 5, 100) ==
          std::numeric_limits<uint64_t>::max());
}

}  // namespace

int main() {
    test_wddm_floor_and_reserve();
    test_dual_dxgi_and_cuda_constraints_with_vpool();
    test_hysteresis_hold_and_grow();
    test_rate_limiter();
    test_kv_step_and_overflow_safety();
    test_separate_grow_reserve_honored_over_shrink_cap();
    test_small_card_deadband_avoids_false_panic_shrink();
    test_vpool_claim_step_dxgi_vs_physical();
    test_evaluate_vram_budget_ignore_dxgi_physical_mode();
    test_wddm_vpool_kv_growth_no_dxgi_double_count();
    test_vram_physical_sizing_free_579();
    test_wddm_margin_env_parsing();
    test_stale_dxgi_reclaim_stops_shrink_spiral();
    test_wddm_margin_override_changes_vmm_decisions();
    test_plan_vpool_resize_pre_unmap_and_bounded_reclaim();
    test_reclaimable_headroom_honors_grow_reserve_and_raw_dxgi();
    test_vpool_post_prompt_expert_cache_recovery_677();
    test_kv_growth_fallback_low_vram_742();
    test_max_vram_disabled_identical_758();
    test_max_vram_tighter_than_reserve_758();
    test_reserve_tighter_than_max_vram_758();
    test_mandatory_footprint_exceeds_max_vram_758();
    test_dynamic_kv_growth_and_vpool_max_vram_758();
    test_reclaimable_cache_headroom_max_vram_758();
    test_parse_max_vram_mib_strict_758();
    test_engine_ledger_includes_subsystem_vram_794();
    test_wddm_8gb_secondary_request_floor_guard();
    test_wait_with_periodic_kick();
    if (failed) {
        std::fprintf(stderr, "poly_vram_budget_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_vram_budget_test: ok\n");
    return 0;
}
