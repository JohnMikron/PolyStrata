#pragma once
// src/poly/vram_physical.hpp - --vram-physical (#579): the card's own free VRAM, for sizing.
//
// Under Windows (WDDM) cudaMemGetInfo's free figure is what is left of the OS's budget for this process, not what the
// card has: on an RTX 4060 Laptop 8 GB with the display on the iGPU, DXGI usage + cudaMemGetInfo free added up to the
// 7,188 MiB budget in every reading, while nvidia-smi read 8,188 MiB total (#579).  NVML counts the whole card.  With
// --vram-physical the engine (engine.cpp, the only file that talks to NVML) installs a reader here at load, and every
// place that sizes VRAM from a free figure passes cudaMemGetInfo's through sizing_free_bytes().  Without the flag no
// reader is installed and sizing_free_bytes() returns its argument: the default path decides exactly as before.
//
// No platform headers: strata-poly's .cpp and .cu files and every build that compiles them (CUDA, HIP, Metal, SYCL)
// include it as it is.

#include <atomic>
#include <cstddef>
#include <cstring>

namespace strata::poly {

// The card's free VRAM for the current device; false when it cannot be read (the caller keeps CUDA's figure).
using VramFreeReader = bool (*)(size_t& free_b);

inline std::atomic<VramFreeReader>& vram_physical_reader() {
    static std::atomic<VramFreeReader> reader{nullptr};
    return reader;
}

inline bool vram_physical_on() { return vram_physical_reader().load(std::memory_order_relaxed) != nullptr; }

// Which free figure sizes the VRAM: the card's when --vram-physical is on and it was read, else CUDA's.
inline size_t pick_sizing_free(bool physical, bool read_ok, size_t card_free, size_t cuda_free) {
    return physical && read_ok ? card_free : cuda_free;
}

// `cuda_free` is cudaMemGetInfo's free figure for the current device, read by the caller.  Returned as it is unless
// --vram-physical installed a reader.
inline size_t sizing_free_bytes(size_t cuda_free) {
    const VramFreeReader read = vram_physical_reader().load(std::memory_order_relaxed);
    if (read == nullptr) return cuda_free;
    size_t card_free = 0;
    const bool ok = read(card_free);
    return pick_sizing_free(true, ok, card_free, cuda_free);
}

struct VramPhysicalDecision {
    bool enabled = false;
    bool auto_detected = false;
};

// True when a Windows DXGI adapter is a hardware GPU with no active display outputs while at least one other
// hardware adapter drives a display (e.g. a hybrid laptop dGPU or secondary compute GPU). Requiring another active
// hardware output avoids false positives on single-GPU desktops over RDP or with a sleeping/unplugged monitor.
inline bool is_hybrid_compute_only_adapter(bool target_found, bool target_is_software, bool target_has_output,
                                           bool other_hw_has_output) noexcept {
    return target_found && !target_is_software && !target_has_output && other_hw_has_output;
}

// Precedence: STRATA_VRAM_PHYSICAL > STRATA_VRAM_POOL_PHYSICAL > --vram-physical CLI > auto_headless.
// Any explicit env value ("0", "false", "off", etc.) disables auto-detection.
inline VramPhysicalDecision resolve_vram_physical_decision(bool cli_flag, const char* env_pool_physical,
                                                           const char* env_physical,
                                                           bool auto_headless = false) noexcept {
    const auto on_word = [](const char* v) noexcept {
        return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y' ||
               std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0;
    };
    if (env_physical && *env_physical) return {on_word(env_physical), false};
    if (env_pool_physical && *env_pool_physical) return {on_word(env_pool_physical), false};
    if (cli_flag) return {true, false};
    if (auto_headless) return {true, true};
    return {false, false};
}

}  // namespace strata::poly
