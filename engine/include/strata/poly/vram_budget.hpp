#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <vector>

namespace strata::poly {

inline constexpr uint64_t kDefaultWddmVramFloorBytes = uint64_t(1) << 30;      // 1 GiB WDDM safety floor
inline constexpr uint64_t kDefaultArenaHysteresisBytes = uint64_t(64) << 20;  // 64 MiB hysteresis band
inline constexpr int64_t kDefaultVramPollIntervalMs = 120;                    // rate-limit DXGI/CUDA polls

// Match src/core/device.cu's STRATA_WDDM_MARGIN_MIB parsing so startup sizing and runtime guard enforce the same floor.
inline uint64_t parse_wddm_vram_floor_bytes(const char* env_value) {
    if (env_value == nullptr || *env_value == '\0') return kDefaultWddmVramFloorBytes;
    const int mib = std::atoi(env_value);
    return mib > 0 ? (static_cast<uint64_t>(mib) << 20) : 0;
}

inline bool parse_max_vram_mib(const char* value, int& out_mib) {
    if (value == nullptr || *value == '\0') return false;
    if (value[0] < '0' || value[0] > '9') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (errno == ERANGE || end == value || *end != '\0') return false;
    if (parsed > static_cast<unsigned long long>(std::numeric_limits<int>::max())) return false;
    out_mib = static_cast<int>(parsed);
    return true;
}

inline uint64_t max_vram_mib_to_bytes(int mib) {
    return mib > 0 ? (static_cast<uint64_t>(mib) << 20) : 0;
}

inline uint64_t vram_saturating_add(uint64_t a, uint64_t b) {
    return std::numeric_limits<uint64_t>::max() - a < b ? std::numeric_limits<uint64_t>::max() : a + b;
}

inline uint64_t vram_saturating_sub(uint64_t a, uint64_t b) {
    return a > b ? (a - b) : 0;
}

inline uint64_t vram_saturating_mul(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    return a > std::numeric_limits<uint64_t>::max() / b ? std::numeric_limits<uint64_t>::max() : a * b;
}

inline uint64_t compute_engine_ledger_vram_bytes(uint64_t dev_alloc_bytes,
                                                 uint64_t pool_bytes,
                                                 uint64_t subsystem_bytes = 0) {
    return vram_saturating_add(vram_saturating_add(dev_alloc_bytes, pool_bytes), subsystem_bytes);
}

struct VramBudgetConfig {
    uint64_t reserve_bytes = 0;       // ShrinkAndFree / cover() minimum margin
    uint64_t grow_reserve_bytes = 0;  // GrowCache target margin (0 => falls back to reserve_bytes)
    uint64_t max_vram_bytes = 0;      // opt-in (--max-vram-mib / STRATA_MAX_VRAM_MIB): per-model ceiling (0 => disabled)
    uint64_t wddm_floor_bytes = kDefaultWddmVramFloorBytes;
    uint64_t arena_hysteresis_bytes = kDefaultArenaHysteresisBytes;
    int64_t poll_interval_ms = kDefaultVramPollIntervalMs;
    bool wddm_active = false;
    bool wddm_floor_override = false; // explicit STRATA_WDDM_MARGIN_MIB: overrides DXGI margin directly
    bool ignore_dxgi_budget = false;  // opt-in (--vram-pool-physical / STRATA_VRAM_POOL_PHYSICAL=1): ignore DXGI budget
};

struct VramBudgetSnapshot {
    bool dxgi_valid = false;
    uint64_t dxgi_budget_bytes = 0;
    uint64_t dxgi_usage_bytes = 0;
    uint64_t cuda_free_bytes = 0;
    uint64_t engine_used_bytes = 0;   // this process's total committed VRAM (includes vpool_bytes)
    uint64_t vpool_bytes = 0;
    uint64_t kv_step_bytes = 0;
    uint64_t extra_need_bytes = 0;
    // VRAM already freed by recent shrinks that Windows WDDM/HIP DXGI CurrentUsage has not yet reflected.
    // Credited against ShrinkAndFree only (never GrowCache) so stale DXGI does not trigger runaway re-shrinking.
    uint64_t pending_dxgi_reclaim_bytes = 0;
};

enum class VramPressureAction {
    None,
    Hold,
    ShrinkAndFree,
    GrowCache,
};

struct VramPressureDecision {
    VramPressureAction action = VramPressureAction::None;
    uint64_t effective_margin_bytes = 0;
    uint64_t grow_margin_bytes = 0;
    uint64_t shrink_target_bytes = 0;
    uint64_t vpool_release_bytes = 0;
    uint64_t grow_budget_bytes = 0;
    bool can_cover_need = true;
};

struct MaxVramCacheCapResult {
    uint64_t capped_cache_bytes = 0;
    uint64_t mandatory_bytes = 0;
    bool clamped = false;
    bool mandatory_exceeds_cap = false;
};

inline MaxVramCacheCapResult clamp_cache_budget_to_max_vram(uint64_t requested_cache_bytes,
                                                            uint64_t max_vram_bytes,
                                                            uint64_t engine_used_bytes,
                                                            uint64_t post_cache_bytes,
                                                            uint64_t vpool_bytes = 0) {
    MaxVramCacheCapResult r{};
    const uint64_t active_used = vram_saturating_sub(engine_used_bytes, vpool_bytes);
    r.mandatory_bytes = vram_saturating_add(active_used, post_cache_bytes);
    if (max_vram_bytes == 0) {
        r.capped_cache_bytes = requested_cache_bytes;
        return r;
    }
    if (r.mandatory_bytes > max_vram_bytes) {
        r.capped_cache_bytes = 0;
        r.clamped = (requested_cache_bytes > 0);
        r.mandatory_exceeds_cap = true;
        return r;
    }
    const uint64_t cap_room = vram_saturating_sub(max_vram_bytes, r.mandatory_bytes);
    r.capped_cache_bytes = std::min(requested_cache_bytes, cap_room);
    r.clamped = (r.capped_cache_bytes < requested_cache_bytes);
    return r;
}

inline VramPressureDecision evaluate_vram_budget(const VramBudgetConfig& cfg, const VramBudgetSnapshot& snap) {
    VramPressureDecision d{};
    const bool use_dxgi = snap.dxgi_valid && !cfg.ignore_dxgi_budget;
    const uint64_t grow_base = cfg.grow_reserve_bytes > 0 ? cfg.grow_reserve_bytes : cfg.reserve_bytes;
    const uint64_t cuda_base_margin =
        (cfg.wddm_active && !cfg.wddm_floor_override) ? std::max(cfg.reserve_bytes, cfg.wddm_floor_bytes)
                                                      : cfg.reserve_bytes;
    const uint64_t dxgi_base_margin =
        (cfg.wddm_active && cfg.wddm_floor_override)
            ? cfg.wddm_floor_bytes
            : (cfg.wddm_active ? std::max(cfg.reserve_bytes, cfg.wddm_floor_bytes) : cfg.reserve_bytes);
    const uint64_t cuda_grow_margin =
        (cfg.wddm_active && !cfg.wddm_floor_override) ? std::max(grow_base, cfg.wddm_floor_bytes) : grow_base;
    const uint64_t dxgi_grow_margin =
        (cfg.wddm_active && cfg.wddm_floor_override)
            ? cfg.wddm_floor_bytes
            : (cfg.wddm_active ? std::max(grow_base, cfg.wddm_floor_bytes) : grow_base);
    d.effective_margin_bytes = cuda_base_margin;
    d.grow_margin_bytes = cuda_grow_margin;

    // Unmapped vpool_ handles are already allocated from CUDA free VRAM, so only the shortfall beyond vpool_bytes
    // reduces cuda_free_bytes; however cuMemMap on Windows WDDM commits into DXGI CurrentUsage up to extra_need_bytes.
    const uint64_t from_vpool = std::min(snap.vpool_bytes, snap.extra_need_bytes);
    const uint64_t cuda_new_need = vram_saturating_sub(snap.extra_need_bytes, from_vpool);

    const uint64_t effective_dxgi_usage =
        vram_saturating_sub(snap.dxgi_usage_bytes, snap.pending_dxgi_reclaim_bytes);
    const uint64_t dxgi_req = vram_saturating_add(
        effective_dxgi_usage, vram_saturating_add(dxgi_base_margin, snap.extra_need_bytes));
    const uint64_t dxgi_over = use_dxgi ? vram_saturating_sub(dxgi_req, snap.dxgi_budget_bytes) : 0;

    const uint64_t cuda_req = vram_saturating_add(cuda_base_margin, cuda_new_need);
    const uint64_t cuda_over = vram_saturating_sub(cuda_req, snap.cuda_free_bytes);

    const uint64_t cap_req = vram_saturating_add(snap.engine_used_bytes, cuda_new_need);
    const uint64_t cap_over =
        cfg.max_vram_bytes > 0 ? vram_saturating_sub(cap_req, cfg.max_vram_bytes) : 0;

    const uint64_t deficit = std::max({dxgi_over, cuda_over, cap_over});
    if (deficit > 0) {
        d.action = VramPressureAction::ShrinkAndFree;
        d.shrink_target_bytes = deficit;
        const uint64_t releasable_vpool = vram_saturating_sub(snap.vpool_bytes, from_vpool);
        d.vpool_release_bytes = std::min(releasable_vpool, deficit);
        d.can_cover_need = false;
        return d;
    }

    d.can_cover_need = true;
    const uint64_t slack = vram_saturating_mul(2, snap.kv_step_bytes);
    const uint64_t dxgi_keep_with_slack = vram_saturating_add(dxgi_grow_margin, slack);
    const uint64_t cuda_keep_with_slack = vram_saturating_add(cuda_grow_margin, slack);

    // Under Windows WDDM + --vram-pool, idle handles in vpool_ are already allocated via cuMemCreate and therefore
    // already counted in dxgi_usage_bytes (just as they are already deducted from cuda_free_bytes).  Subtracting
    // vpool_bytes avoids double-counting idle pool memory when sizing GrowCache headroom (#677); any new cuMemCreate
    // beyond vpool_bytes is still strictly gated on raw dxgi_usage_bytes inside compute_vpool_claim_step().
    const uint64_t dxgi_effective_grow_usage = vram_saturating_sub(snap.dxgi_usage_bytes, snap.vpool_bytes);
    const uint64_t dxgi_headroom =
        use_dxgi ? vram_saturating_sub(snap.dxgi_budget_bytes,
                                       vram_saturating_add(dxgi_effective_grow_usage, dxgi_keep_with_slack))
                 : std::numeric_limits<uint64_t>::max();
    const uint64_t cuda_available = vram_saturating_add(snap.cuda_free_bytes, snap.vpool_bytes);
    const uint64_t cuda_headroom = vram_saturating_sub(cuda_available, cuda_keep_with_slack);

    const uint64_t engine_effective_grow_usage = vram_saturating_sub(snap.engine_used_bytes, snap.vpool_bytes);
    const uint64_t cap_headroom =
        cfg.max_vram_bytes > 0
            ? vram_saturating_sub(cfg.max_vram_bytes, vram_saturating_add(engine_effective_grow_usage, slack))
            : std::numeric_limits<uint64_t>::max();
    const uint64_t headroom = std::min({dxgi_headroom, cuda_headroom, cap_headroom});

    if (headroom >= cfg.arena_hysteresis_bytes && cfg.arena_hysteresis_bytes > 0) {
        d.action = VramPressureAction::GrowCache;
        d.grow_budget_bytes = headroom;
    } else if (headroom > 0 && cfg.arena_hysteresis_bytes == 0) {
        d.action = VramPressureAction::GrowCache;
        d.grow_budget_bytes = headroom;
    } else {
        d.action = VramPressureAction::Hold;
    }
    return d;
}

inline uint64_t reclaimable_cache_headroom_bytes(const VramBudgetConfig& cfg,
                                                 const VramBudgetSnapshot& snap,
                                                 size_t slack_bytes) {
    const uint64_t grow_base = cfg.grow_reserve_bytes > 0 ? cfg.grow_reserve_bytes : cfg.reserve_bytes;
    const bool use_dxgi = snap.dxgi_valid && !cfg.ignore_dxgi_budget;
    const uint64_t cuda_floor_base =
        (cfg.wddm_active && !cfg.wddm_floor_override && use_dxgi) ? std::max(grow_base, cfg.wddm_floor_bytes)
                                                                  : grow_base;
    const uint64_t dxgi_floor_base =
        (cfg.wddm_active && cfg.wddm_floor_override)
            ? cfg.wddm_floor_bytes
            : (cfg.wddm_active ? std::max(grow_base, cfg.wddm_floor_bytes) : grow_base);
    const uint64_t cuda_floor = vram_saturating_add(cuda_floor_base, static_cast<uint64_t>(slack_bytes));
    uint64_t room = vram_saturating_sub(snap.cuda_free_bytes, cuda_floor);
    if (use_dxgi) {
        // Prompt-reclaim growth must use raw DXGI usage (never pending_dxgi_reclaim_bytes) and honor
        // grow_reserve_bytes (or explicit STRATA_WDDM_MARGIN_MIB) so end_read()/narrow_stage() cannot re-grow into
        // mind_card_vram()'s reserve band.
        const uint64_t dxgi_floor = vram_saturating_add(dxgi_floor_base, static_cast<uint64_t>(slack_bytes));
        const uint64_t dxgi_free = vram_saturating_sub(snap.dxgi_budget_bytes, snap.dxgi_usage_bytes);
        const uint64_t dxgi_room = vram_saturating_sub(dxgi_free, dxgi_floor);
        room = std::min(room, dxgi_room);
    }
    if (cfg.max_vram_bytes > 0) {
        const uint64_t cap_free = vram_saturating_sub(cfg.max_vram_bytes, snap.engine_used_bytes);
        const uint64_t cap_room = vram_saturating_sub(cap_free, static_cast<uint64_t>(slack_bytes));
        room = std::min(room, cap_room);
    }
    return room;
}

struct VpoolReclaimPlan {
    uint64_t release_bytes = 0;  // idle vpool_ bytes to cuMemRelease first to satisfy a small ShrinkAndFree deficit
    uint64_t reclaim_bytes = 0;  // idle vpool_ bytes safe to remap into arena_ after release_bytes is released
};

// Plan post-prompt expert cache loan return under --vram-pool (#677).
// When free VRAM sits slightly below reserve_bytes while vpool_ holds gigabytes of idle handles returned by
// end_read()/lend_prompt(), releasing just shrink_target_bytes from idle vpool_ clears the deficit so the remaining
// pool handles can return to the expert cache without touching new VRAM.  Under severe external DXGI/CUDA pressure
// exceeding idle vpool_ (e.g. #597), returns {0, 0} so mind_card_vram() handles the shrink cleanly.
inline VpoolReclaimPlan plan_pool_reclaim_headroom(const VramBudgetConfig& cfg,
                                                   const VramBudgetSnapshot& snap,
                                                   size_t slack_bytes) {
    VpoolReclaimPlan p{};
    const uint64_t slack = static_cast<uint64_t>(slack_bytes);
    const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
    if (dec.action == VramPressureAction::ShrinkAndFree) {
        if (snap.vpool_bytes < dec.shrink_target_bytes) return p;
        const uint64_t remaining = snap.vpool_bytes - dec.shrink_target_bytes;
        if (remaining <= slack) return p;
        p.release_bytes = dec.shrink_target_bytes;
        p.reclaim_bytes = remaining - slack;
        return p;
    }
    p.reclaim_bytes = vram_saturating_sub(snap.vpool_bytes, slack);
    return p;
}

struct VpoolClaimStepInput {
    bool ignore_dxgi_budget = false;  // opt-in: size from physical cudaMemGetInfo free VRAM, ignoring DXGI budget
    bool dxgi_valid = false;
    uint64_t dxgi_budget_bytes = 0;
    uint64_t dxgi_usage_bytes = 0;
    uint64_t cuda_free_bytes = 0;
    uint64_t margin_bytes = 0;
    uint64_t page_bytes = 0;
    uint64_t step_bytes = 0;
    uint64_t current_pool_bytes = 0;
    uint64_t limit_bytes = 0;
};

// One claim step for --vram-pool.  Always preserves `margin_bytes` of physical free VRAM (`cuda_free_bytes`) and never
// exceeds `limit_bytes`.  By default (ignore_dxgi_budget == false), also stays `margin_bytes` under the Windows DXGI
// budget when `dxgi_valid` is true.  Returns 0 when no further `page_bytes`-sized handle can be claimed safely.
inline uint64_t compute_vpool_claim_step(const VpoolClaimStepInput& in) {
    if (in.page_bytes == 0 || in.step_bytes == 0) return 0;
    const uint64_t keep = vram_saturating_add(in.margin_bytes, in.page_bytes);
    if (in.cuda_free_bytes <= keep) return 0;
    if (vram_saturating_add(in.current_pool_bytes, in.page_bytes) > in.limit_bytes) return 0;
    const uint64_t cuda_room = in.cuda_free_bytes - in.margin_bytes;
    const uint64_t cap_room = in.limit_bytes - in.current_pool_bytes;
    uint64_t room = std::min({cuda_room, in.step_bytes, cap_room});
    if (!in.ignore_dxgi_budget && in.dxgi_valid) {
        const uint64_t dxgi_need = vram_saturating_add(in.dxgi_usage_bytes, keep);
        if (in.dxgi_budget_bytes <= dxgi_need) return 0;
        const uint64_t dxgi_room = in.dxgi_budget_bytes - in.dxgi_usage_bytes - in.margin_bytes;
        room = std::min(room, dxgi_room);
    }
    return room < in.page_bytes ? 0 : room;
}

struct VpoolResizePlan {
    uint64_t release_bytes = 0;
    uint64_t claim_cap_bytes = 0;
};

// Plan physical pool release or bounded reclaim during resize_card_cache() from a snapshot taken BEFORE
// vmm_unmap(arena_, 0) so Windows WDDM DXGI CurrentUsage still reflects the expert cache that fill_expert_cache()
// will immediately re-map.  Release credits pending_dxgi_reclaim_bytes (matching ShrinkAndFree); reclaim uses raw
// DXGI usage and caps the claim by avail_add so WDDM cuMemCreate cannot overshoot DXGI budget.
inline VpoolResizePlan plan_vpool_resize(const VramBudgetSnapshot& pre_unmap_snap,
                                         bool ignore_dxgi_budget,
                                         uint64_t target_reserve_bytes,
                                         uint64_t page_bytes,
                                         uint64_t room_cap_bytes) {
    VpoolResizePlan p{};
    const bool use_dxgi = !ignore_dxgi_budget && pre_unmap_snap.dxgi_valid;
    uint64_t release_avail = pre_unmap_snap.cuda_free_bytes;
    uint64_t claim_avail = pre_unmap_snap.cuda_free_bytes;
    if (use_dxgi) {
        const uint64_t eff_usage =
            vram_saturating_sub(pre_unmap_snap.dxgi_usage_bytes, pre_unmap_snap.pending_dxgi_reclaim_bytes);
        const uint64_t dxgi_release_room = vram_saturating_sub(pre_unmap_snap.dxgi_budget_bytes, eff_usage);
        const uint64_t dxgi_raw_room =
            vram_saturating_sub(pre_unmap_snap.dxgi_budget_bytes, pre_unmap_snap.dxgi_usage_bytes);
        release_avail = std::min(release_avail, dxgi_release_room);
        claim_avail = std::min(claim_avail, dxgi_raw_room);
    }
    if (release_avail < target_reserve_bytes) {
        p.release_bytes = target_reserve_bytes - release_avail;
    } else if (claim_avail > vram_saturating_add(target_reserve_bytes, page_bytes) && room_cap_bytes >= page_bytes) {
        const uint64_t avail_add = claim_avail - target_reserve_bytes;
        p.claim_cap_bytes = std::min(room_cap_bytes, avail_add);
    }
    return p;
}

class VramBudgetRateLimiter {
public:
    explicit VramBudgetRateLimiter(int64_t poll_interval_ms = kDefaultVramPollIntervalMs)
        : poll_interval_ms_(std::max<int64_t>(poll_interval_ms, 0)) {}

    bool should_poll(int64_t now_ms, size_t cur_kv_step_bytes, bool force = false) const {
        if (force || last_poll_ms_ < 0) return true;
        if (cur_kv_step_bytes > last_kv_step_bytes_) return true;
        if (now_ms < last_poll_ms_) return true;
        return (now_ms - last_poll_ms_) >= poll_interval_ms_;
    }

    void record_poll(int64_t now_ms, size_t cur_kv_step_bytes, const VramBudgetSnapshot& snap) {
        last_poll_ms_ = now_ms;
        last_kv_step_bytes_ = cur_kv_step_bytes;
        last_snapshot_ = snap;
    }

    const VramBudgetSnapshot& last_snapshot() const { return last_snapshot_; }

    void reset() {
        last_poll_ms_ = -1;
        last_kv_step_bytes_ = 0;
        last_snapshot_ = VramBudgetSnapshot{};
    }

private:
    int64_t poll_interval_ms_ = kDefaultVramPollIntervalMs;
    int64_t last_poll_ms_ = -1;
    size_t last_kv_step_bytes_ = 0;
    VramBudgetSnapshot last_snapshot_{};
};

// Tracks VRAM freed by ShrinkAndFree when Windows WDDM/HIP DXGI CurrentUsage lags behind hipMemGetInfo.
// Any drop in DXGI usage retires the reflected portion; any increase resets the credit immediately so real
// new pressure is never masked.
class DxgiReclaimTracker {
public:
    void note_reclaim(bool dxgi_valid, uint64_t dxgi_usage_bytes, uint64_t freed_bytes) {
        if (!dxgi_valid || freed_bytes == 0) return;
        if (!active_) {
            baseline_usage_bytes_ = dxgi_usage_bytes;
            active_ = true;
        }
        pending_bytes_ = vram_saturating_add(pending_bytes_, freed_bytes);
    }

    uint64_t observe(bool dxgi_valid, uint64_t dxgi_usage_bytes) {
        if (!active_ || !dxgi_valid) {
            reset();
            return 0;
        }
        if (dxgi_usage_bytes < baseline_usage_bytes_) {
            const uint64_t reflected = baseline_usage_bytes_ - dxgi_usage_bytes;
            pending_bytes_ = vram_saturating_sub(pending_bytes_, reflected);
            baseline_usage_bytes_ = dxgi_usage_bytes;
            if (pending_bytes_ == 0) active_ = false;
        } else if (dxgi_usage_bytes > baseline_usage_bytes_) {
            reset();
        }
        return pending_bytes_;
    }

    void note_alloc(uint64_t alloc_bytes) {
        if (!active_ || alloc_bytes == 0) return;
        pending_bytes_ = vram_saturating_sub(pending_bytes_, alloc_bytes);
        if (pending_bytes_ == 0) active_ = false;
    }

    void reset() {
        active_ = false;
        baseline_usage_bytes_ = 0;
        pending_bytes_ = 0;
    }

    uint64_t pending_bytes() const { return pending_bytes_; }

private:
    bool active_ = false;
    uint64_t baseline_usage_bytes_ = 0;
    uint64_t pending_bytes_ = 0;
};

struct KvStepEntry {
    size_t bytes = 0;
    int per = 1;
};

inline size_t compute_kv_step_bytes(int64_t grow_rows, size_t align_bytes, const std::vector<KvStepEntry>& entries) {
    if (grow_rows <= 0 || entries.empty()) return 0;
    const size_t unit = align_bytes > 0 ? align_bytes : 1;
    size_t total = 0;
    for (const KvStepEntry& e : entries) {
        if (e.bytes == 0 || e.per <= 0) continue;
        const uint64_t g = static_cast<uint64_t>(grow_rows);
        const uint64_t p = static_cast<uint64_t>(e.per);
        const uint64_t chunks_u64 = (g - 1) / p + 1;
        const size_t chunks = chunks_u64 > std::numeric_limits<size_t>::max()
                                  ? std::numeric_limits<size_t>::max()
                                  : static_cast<size_t>(chunks_u64);
        const size_t raw = chunks > std::numeric_limits<size_t>::max() / e.bytes
                               ? std::numeric_limits<size_t>::max()
                               : chunks * e.bytes;
        const size_t rem = raw % unit;
        const size_t aligned = rem == 0 ? raw
                                        : (raw > std::numeric_limits<size_t>::max() - (unit - rem)
                                               ? std::numeric_limits<size_t>::max()
                                               : raw + (unit - rem));
        total = std::numeric_limits<size_t>::max() - total < aligned ? std::numeric_limits<size_t>::max()
                                                                     : total + aligned;
    }
    return total;
}

}  // namespace strata::poly
