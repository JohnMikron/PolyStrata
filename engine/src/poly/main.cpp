// src/poly/main.cpp - strata-poly: GLM 5.3 Flash from its GGUF.
//
//   strata-poly --model M.gguf --tokens 1,2,3 [--max-new N]   one prompt; prints the generated ids
//   strata-poly --model M.gguf --serve                        the line protocol serve/server.py speaks
//
// The protocol is the one `strata --serve` speaks (src/program/generate.cpp): GEN, GENI for a prompt with pictures,
// STOP and QUIT in, and RESUME, PP, T, DONE and ERR out.
#include "conversations.hpp"
#include "basinkv.hpp"
#include "batch_df2_buckets.hpp"
#include "dflash2_poly.hpp"
#include "engine.hpp"
#include "runtime.hpp"
#include "gguf_vocab.hpp"
#include "grammar.hpp"
#include "sampler.hpp"
#include "guesses.hpp"
#include "suffix_tree.hpp"
#include "conv_disk_writer.hpp"
#include "prefill_slice.hpp"
#include "poly_memory_defaults.hpp"
#include "shared_prefix_writer.hpp"
#include "wide_cap.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/poly/cpu_topology.hpp"
#include "strata/program/bdone_drafts.hpp"
#include "strata/quant/tmac.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <sstream>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cvec.hpp"

#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef far   // a word of this file's
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#endif

#include "strata/core/vision_shm.hpp"

#ifndef STRATA_VERSION
#define STRATA_VERSION "dev"
#endif

namespace {

using strata::poly::BatchMtpMode;
using strata::poly::CacheOptions;
using strata::poly::Conversations;
using strata::poly::Engine;
// the shared-prefix cache reaches the paged BasinKV pool's CoW snapshots through these (--basinkv-pool-mib)
static_assert(strata::poly::detail::HasCowPrefixApi<Engine>::value, "Engine must expose the CoW prefix hooks");
using strata::poly::Guesses;
using strata::poly::KvFmt;
using strata::poly::Options;
using strata::poly::CheckpointDtype;
using strata::poly::SnapDtype;
using Clock = std::chrono::steady_clock;

bool parse_batch_mtp_mode(const std::string& raw, BatchMtpMode& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "on" || s == "1" || s == "true") {
        out = BatchMtpMode::kOn;
        return true;
    }
    if (s == "off" || s == "0" || s == "false") {
        out = BatchMtpMode::kOff;
        return true;
    }
    if (s == "auto") {
        out = BatchMtpMode::kAuto;
        return true;
    }
    return false;
}

bool parse_snap_dtype(const std::string& raw, SnapDtype& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "f32" || s == "fp32") {
        out = SnapDtype::kF32;
        return true;
    }
    if (s == "fp16" || s == "f16") {
        out = SnapDtype::kFP16;
        return true;
    }
    if (s == "bf16") {
        out = SnapDtype::kBF16;
        return true;
    }
    return false;
}

bool parse_checkpoint_dtype(const std::string& raw, CheckpointDtype& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "f32" || s == "fp32") {
        out = CheckpointDtype::kF32;
        return true;
    }
    if (s == "bf16") {
        out = CheckpointDtype::kBF16;
        return true;
    }
    if (s == "q8_0" || s == "q8") {
        out = CheckpointDtype::kQ8_0;
        return true;
    }
    return false;
}

bool parse_bool_flag(const std::string& raw, bool& out) {
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        out = false;
        return true;
    }
    return false;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool is_fatal_gpu_exception(const std::exception& e) noexcept {
    return dynamic_cast<const strata::poly::FatalGpuError*>(&e) != nullptr ||
           strata::poly::is_fatal_gpu_error_message(e.what());
}

[[noreturn]] void exit_poly_fatal_gpu(const char* what) {
    std::string clean = (what && *what) ? what : "unknown error";
    for (char& c : clean) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    std::fprintf(stderr, "strata serve: fatal GPU error (%s): the engine ends so that the server can start it again\n",
                 clean.c_str());
    std::fflush(stderr);
    std::printf("ERR fatal GPU error: %s\n", clean.c_str());
    std::fflush(stdout);
    std::_Exit(3);
}

int64_t unix_ms_now() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

bool env_flag_truthy(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return false;
    std::string v(raw);
    for (char& c : v) c = (char) std::tolower((unsigned char) c);
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

void emit_ttrace_stats(const char* kind, int64_t ts_ms, double dur_ms, const strata::poly::Stats& cur,
                       const strata::poly::Stats& prev, const char* extra_fields) {
    const int64_t gpu_exp = std::max<int64_t>(0, cur.gpu_experts - prev.gpu_experts);
    const int64_t cpu_exp = std::max<int64_t>(0, cur.cpu_experts - prev.cpu_experts);
    const int64_t tmac_exp = std::max<int64_t>(0, cur.tmac_cpu_experts - prev.tmac_cpu_experts);
    const int64_t b_cached = std::max<int64_t>(0, cur.batch_cached - prev.batch_cached);
    const int64_t b_staged = std::max<int64_t>(0, cur.batch_staged - prev.batch_staged);
    const int64_t swapped = std::max<int64_t>(0, cur.swapped_experts - prev.swapped_experts);
    const int64_t a_sent = std::max<int64_t>(0, cur.ahead_sent - prev.ahead_sent);
    const int64_t a_used = std::max<int64_t>(0, cur.ahead_used - prev.ahead_used);
    const int64_t htod_b = std::max<int64_t>(0, cur.htod_bytes - prev.htod_bytes);
    const int64_t htod_n = std::max<int64_t>(0, cur.htod_count - prev.htod_count);
    const double cpu_ms = std::max(0.0, cur.cpu_ms - prev.cpu_ms);
    char warm[64] = {};
    if (cur.warm_pin_swaps != prev.warm_pin_swaps)
        std::snprintf(warm, sizeof(warm), ",\"warm_pin_swaps\":%lld", (long long) (cur.warm_pin_swaps - prev.warm_pin_swaps));
    const double rw_ms = std::max(0.0, cur.route_wait_ms - prev.route_wait_ms);
    const double sw_ms = std::max(0.0, cur.stage_wait_ms - prev.stage_wait_ms);
    std::printf(
        "TTRACE {\"kind\":\"%s\",\"ts_ms\":%lld,\"dur_ms\":%.2f,"
        "\"gpu_experts\":%lld,\"cpu_experts\":%lld,\"tmac_cpu_experts\":%lld,"
        "\"batch_cached\":%lld,\"batch_staged\":%lld,\"swapped_experts\":%lld,"
        "\"ahead_sent\":%lld,\"ahead_used\":%lld,\"htod_bytes\":%lld,\"htod_count\":%lld,"
        "\"cpu_ms\":%.2f,\"route_wait_ms\":%.2f,\"stage_wait_ms\":%.2f%s%s%s}\n",
        kind, (long long) ts_ms, dur_ms, (long long) gpu_exp, (long long) cpu_exp, (long long) tmac_exp,
        (long long) b_cached, (long long) b_staged, (long long) swapped, (long long) a_sent, (long long) a_used,
        (long long) htod_b, (long long) htod_n, cpu_ms, rw_ms, sw_ms, warm,
        (extra_fields && *extra_fields) ? "," : "", extra_fields ? extra_fields : "");
}

// serve() saves the experts' use after its first answer and then after an answer when the last save is this long
// ago, and not only when it is told to quit: a server that is ended on Windows takes its engine with it at once.
// A save is a file of some 40 KB and a rename.
constexpr double kProfileSaveMs = 10000.0;

// The most tokens of a window whose guesses are the block's: the token the model has and three guesses, each
// from the one before.  A repeat of the conversation may fill a longer window (Options::window), and so may a
// model whose guesses come together (Engine::guesses_at_once()).
constexpr int kBlockWindow = 4;
constexpr int kDefaultBlockCache = 4096;   // --kv-block-cache without a size: blocks a layer
constexpr int kDefaultStageAbove = 1024;   // --kv-block-cache: cut the cache when a prompt ends at this many tokens or more
constexpr int kBlockRing = 4096;           // the block cache's own ring, rows

// A window longer than that is for a copy: a repeat of the conversation whose match is this many tokens or more.
// A repeat of a few tokens is in any text, and what followed it there is seldom what follows here for long.
constexpr int kCopyMatch = 8;

// With batch slots a prompt is read in pieces: between two, a BYIELD can stop the read and the slots write for half
// the time the piece took.  A piece is a call (max_rows()) while slots write, so that they are not held up long,
// and this many calls while none does, as Strata's engine reads its chunks.
constexpr int kPiece = 8;

// After a BCOK the BGENs of the prompts it names come one after the other, each as soon as the server has the last
// one's BADM: the slots wait this long for the next one before they write a step.  16 clients of Qwen3.6 at 12 GB
// had a step of 35-50 ms between each two of them.
constexpr double kCoWaitMs = 20.0;

// A session file (SAVE, RESTORE) starts with this, moves its rows this many bytes at a time, each followed by a
// SESSION line, and a SAVE leaves this much of its disk free, the default of the other engine's.
constexpr char kSessionMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
constexpr size_t kSessionPiece = 16u << 20;
constexpr uint64_t kSessionFreeMib = 4096;
constexpr uint64_t kAutoPrefixFreeMib = 2048;
constexpr uint64_t kSessionFrame = sizeof kSessionMagic + 8 + 8;   // around the conversation's bytes: the magic,
                                                                   // what the file is bound to, the hash

using strata::poly::GrammarTrigger;
using strata::poly::parse_logit_bias;
using strata::poly::PolyGrammarEngine;
using strata::poly::PolyGrammarState;
using strata::poly::Sampler;
using strata::poly::Sampling;

struct GenGrammarReq {
    std::string gid;
    GrammarTrigger trig;
    int64_t replay_tokens = 0;
    bool enabled() const { return !gid.empty(); }
};

bool parse_gtrig(const char* s, int32_t& open_id, int32_t& end_id) {
    open_id = -1;
    end_id = -1;
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    const long long a = std::strtoll(s, &end, 10);
    if (end == s || a < 0 || a > INT32_MAX) return false;
    if (*end == '\0') {
        end_id = (int32_t) a;
        return true;
    }
    if (*end == ':') {
        const char* p2 = end + 1;
        char* end2 = nullptr;
        const long long b = std::strtoll(p2, &end2, 10);
        if (end2 == p2 || *end2 != '\0' || b < 0 || b > INT32_MAX) return false;
        open_id = (int32_t) a;
        end_id = (int32_t) b;
        return true;
    }
    return false;
}

bool parse_gtool(const char* s, int32_t& open_id, int32_t& close_id) {
    open_id = -1;
    close_id = -1;
    if (!s || !std::isdigit((unsigned char) *s)) return false;
    errno = 0;
    char* end = nullptr;
    const long long a = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != ':' || a < 0 || a > INT32_MAX) return false;
    const char* p2 = end + 1;
    if (!std::isdigit((unsigned char) *p2)) return false;
    errno = 0;
    char* end2 = nullptr;
    const long long b = std::strtoll(p2, &end2, 10);
    if (errno == ERANGE || end2 == p2 || *end2 != '\0' || b < 0 || b > INT32_MAX) return false;
    if (a == b) return false;
    open_id = (int32_t) a;
    close_id = (int32_t) b;
    return true;
}

std::string sanitize_proto_err(std::string msg) {
    for (char& c : msg) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return msg.empty() ? std::string("error") : msg;
}

bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// A request's pictures: strata-vision's records (tools/vision/strata_vision.cpp), one after the other in the
// order of the prompt.
struct Pictures {
    std::vector<float> rows;
    std::vector<strata::vision_shm::ShmView> views;
    std::vector<strata::poly::Image> at;

    void release_views() {
        at.clear();
        views.clear();
    }
};

// Reads a request's pictures and finds their places: each takes the next run of `pad` in ids, a token a row.
// Those ids then become numbers below zero made from the picture, so that the conversation cache tells a picture
// from another one of the same size.  Returns what is wrong, or nothing.
std::string take_pictures(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids, Pictures& out,
                          const std::vector<uint64_t>& img_keys = {}) {
    struct Record {
        int n, nx;
        size_t off;
        const float* ptr;
        size_t seg_idx;
        int rec_in_seg;
    };
    std::vector<Record> records;
    std::vector<int> seg_recs;
    out = Pictures{};
    const bool is_shm = path.rfind("shm:", 0) == 0;
    if (is_shm) {
        const std::string spec = path.substr(4);
        if (spec.empty()) return "empty shm picture spec";
        size_t pos = 0;
        while (pos <= spec.size()) {
            const size_t comma = spec.find(',', pos);
            const std::string seg = comma == std::string::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
            const size_t col = seg.rfind(':');
            if (col == std::string::npos || col == 0 || col + 1 >= seg.size())
                return "bad shm picture segment: " + seg;
            const std::string name = seg.substr(0, col);
            const std::string bstr = seg.substr(col + 1);
            char* end = nullptr;
            const unsigned long long nbytes_ull = std::strtoull(bstr.c_str(), &end, 10);
            if (end == bstr.c_str() || *end != '\0' || nbytes_ull < 20 || nbytes_ull > (1ULL << 31))
                return "bad shm picture byte count: " + seg;
            const size_t nbytes = (size_t) nbytes_ull;
            strata::vision_shm::ShmView view;
            std::string verr;
            if (!strata::vision_shm::ShmView::open(name, nbytes, view, verr)) return verr;
            const uint8_t* base = (const uint8_t*) view.ptr;
            const size_t seg_idx = seg_recs.size();
            int rec_cnt = 0;
            size_t off = 0;
            while (off < nbytes) {
                if (nbytes - off < 20) return "truncated SVE1 header in shm " + name;
                int32_t hdr[5];
                std::memcpy(hdr, base + off, sizeof hdr);
                if (hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > (1 << 20) || hdr[2] < 1 || hdr[3] < 1 ||
                    (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
                    return "bad embeddings shm (expected strata-vision records of width " + std::to_string(n_embd) + ")";
                }
                const size_t fbytes = (size_t) hdr[1] * (size_t) n_embd * sizeof(float);
                if (nbytes - off - 20 < fbytes) return "short embeddings shm " + name;
                records.push_back({hdr[1], hdr[2], 0, (const float*) (base + off + 20), seg_idx, rec_cnt});
                ++rec_cnt;
                off += 20 + fbytes;
            }
            if (rec_cnt == 0) return "empty embeddings shm " + name;
            seg_recs.push_back(rec_cnt);
            out.views.push_back(std::move(view));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return "cannot open " + path;
        std::string err;
        for (;;) {
            int32_t hdr[5];   // 'SVE1', rows, rows of a line, lines, a row's floats
            const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
            if (got == 0) break;
            if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > 1 << 20 || hdr[2] < 1 || hdr[3] < 1 ||
                (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
                err = "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
                break;
            }
            const size_t off = out.rows.size(), count = (size_t) hdr[1] * (size_t) n_embd;
            out.rows.resize(off + count);
            if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) {
                err = "short embeddings file";
                break;
            }
            records.push_back({hdr[1], hdr[2], off, nullptr, 0, (int) records.size()});
        }
        std::fclose(f);
        if (!err.empty()) return err;
    }

    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                       " rows and the prompt fewer places for it";
        const float* rows = is_shm ? r.ptr : (out.rows.data() + r.off);
        const int32_t grid[2] = {r.n, r.nx};
        uint64_t h = fnv1a(grid, sizeof grid);
        if (is_shm && img_keys.size() == seg_recs.size() && !seg_recs.empty()) {
            if (seg_recs[r.seg_idx] == 1) {
                h = fnv1a(&img_keys[r.seg_idx], sizeof(uint64_t), h);
            } else {
                const uint64_t kp[2] = {img_keys[r.seg_idx], (uint64_t) r.rec_in_seg};
                h = fnv1a(kp, sizeof kp, h);
            }
        } else if (!is_shm && img_keys.size() == records.size() && !records.empty()) {
            h = fnv1a(&img_keys[k], sizeof(uint64_t), h);
        } else {
            h = fnv1a(rows, (size_t) r.n * (size_t) n_embd * sizeof(float), h);
        }
        for (int j = 0; j < r.n; ++j)
            ids[i + (size_t) j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
        out.at.push_back({(int64_t) i, r.n, r.nx, rows});
        i += (size_t) r.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than the embeddings file";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    return {};
}

struct GrammarFrame {
    static constexpr uint64_t kMaxPayload = 512 * 1024;
    static constexpr uint64_t kHardMaxDrain = 4ULL << 20;
    std::string gid, kind, payload;
    uint64_t stop_seq = 0;
    uint64_t length = 0;
    bool valid = false;
    bool strict = false;

    // Read the whole frame before queuing it, including rejected requests. A STOP following
    // the payload can then cancel a queued compile without being mistaken for schema bytes.
    bool read(const std::string& line) {
        std::istringstream header(line.substr(6));
        std::string flag, len, extra;
        if (!(header >> gid >> kind >> flag >> len) || (header >> extra)) return true;
        const auto end = len.data() + len.size();
        const auto result = std::from_chars(len.data(), end, length);
        if (result.ec != std::errc{} || result.ptr != end) return true;
        if (length > kHardMaxDrain) {
            std::fprintf(stderr, "strata-poly: GCOMP payload too large (%llu); closing\n",
                         (unsigned long long) length);
            return false;
        }
        valid = (flag == "0" || flag == "1");
        strict = flag == "1";
        const bool keep = valid && length <= kMaxPayload;
        if (keep) payload.resize(static_cast<size_t>(length));
        char discard[16384];
        for (uint64_t offset = 0; offset < length;) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(length - offset, sizeof discard));
            char* dst = keep ? payload.data() + offset : discard;
            const size_t got = std::fread(dst, 1, chunk, stdin);
            if (got == 0) return false;
            offset += got;
        }
        return true;
    }
};

// stdin on its own thread, so a STOP is seen while a request runs
class Lines {
public:
    struct Item {
        std::string line;
        std::vector<int32_t> ids;
        GrammarFrame grammar;
    };

    Lines() : th_([this] { read(); }) { th_.detach(); }

    std::string pop() {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return !q_.empty(); });
        Item it = std::move(q_.front());
        q_.pop_front();
        last_ids_ = std::move(it.ids);
        last_grammar_ = std::move(it.grammar);
        return std::move(it.line);
    }
    /// True when at least one command line is already queued from stdin (non-blocking).
    bool has_waiting() {
        std::lock_guard<std::mutex> l(m_);
        return !q_.empty();
    }
    /// The next line when there is one.
    bool try_pop(std::string& line) {
        std::lock_guard<std::mutex> l(m_);
        if (q_.empty()) return false;
        Item it = std::move(q_.front());
        q_.pop_front();
        last_ids_ = std::move(it.ids);
        last_grammar_ = std::move(it.grammar);
        line = std::move(it.line);
        return true;
    }
    /// The next line when one comes within `ms`.
    bool pop_for(std::string& line, double ms) {
        std::unique_lock<std::mutex> l(m_);
        if (!cv_.wait_for(l, std::chrono::duration<double, std::milli>(ms), [this] { return !q_.empty(); }))
            return false;
        Item it = std::move(q_.front());
        q_.pop_front();
        last_ids_ = std::move(it.ids);
        last_grammar_ = std::move(it.grammar);
        line = std::move(it.line);
        return true;
    }
    std::vector<int32_t> take_last_ids() {
        std::vector<int32_t> out = std::move(last_ids_);
        last_ids_.clear();
        return out;
    }
    GrammarFrame take_last_grammar() { return std::move(last_grammar_); }
    /// The lines waiting that start with `head`, out of the queue, the others left in their order.
    std::vector<std::string> take(const char* head) {
        return take_if(head, [](const std::string&) { return true; });
    }
    /// The lines waiting that start with `head` and satisfy `pred`, out of the queue, the others left in their order.
    template<class Pred>
    std::vector<std::string> take_if(const char* head, Pred&& pred) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<std::string> out;
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->line.rfind(head, 0) == 0 && pred(it->line)) {
                out.push_back(std::move(it->line));
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        return out;
    }

    /// Clear a stale STOP only when `line` is not a GEN / GENI (whose STOP was cleared in order as it was queued)
    /// and no GEN / GENI already waits behind `line` in `q_` (Strata #8275: SAVE, GEN, STOP in one write).
    void clear_stale_stop(const std::string& line) {
        std::lock_guard<std::mutex> l(m_);
        bool gen_waits = false;
        for (const Item& it : q_) {
            if (it.line.rfind("GEN ", 0) == 0 || it.line.rfind("GENI ", 0) == 0) {
                gen_waits = true;
                break;
            }
        }
        if (!gen_waits && line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            stop.store(false);
        }
    }

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> stop_seq{0};

private:
    static bool read_line(std::string& out) {
        out.clear();
        char buf[4096];
        while (std::fgets(buf, sizeof buf, stdin) != nullptr) {
            const size_t len = std::strlen(buf);
            if (len > 0 && buf[len - 1] == '\n') {
                out.append(buf, len - 1);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            out.append(buf, len);
        }
        if (!out.empty()) {
            if (out.back() == '\r') out.pop_back();
            return true;
        }
        return false;
    }

    static bool is_bin_cmd(const std::string& l) {
        return l.rfind("GEN ", 0) == 0 || l.rfind("BGEN ", 0) == 0 || l.rfind("GENI ", 0) == 0 ||
               l.rfind("BGENI ", 0) == 0 || l.rfind("BCO ", 0) == 0;
    }

    void read() {
        std::string l;
        bool quit = false;
        while (read_line(l)) {
            quit = quit || l == "QUIT";
            if (l == "STOP") {
                std::lock_guard<std::mutex> lk(m_);
                stop.store(true);
                stop_seq.fetch_add(1);
                continue;
            }
            std::vector<int32_t> ids;
            GrammarFrame grammar;
            if (l.rfind("GCOMP ", 0) == 0) {
                grammar.stop_seq = stop_seq.load();
                if (!grammar.read(l)) {
                    std::fprintf(stderr, "strata-poly: short GCOMP payload\n");
                    break;
                }
            } else if (is_bin_cmd(l)) {
                const size_t sp = l.rfind(' ');
                if (sp != std::string::npos && l.compare(sp + 1, 4, "bin=") == 0 && sp + 5 < l.size()) {
                    bool digits = true;
                    for (size_t k = sp + 5; k < l.size(); ++k) {
                        if (!std::isdigit((unsigned char) l[k])) {
                            digits = false;
                            break;
                        }
                    }
                    if (digits) {
                        char* end = nullptr;
                        const unsigned long long n_tok = std::strtoull(l.c_str() + sp + 5, &end, 10);
                        if (end != l.c_str() + sp + 5 && *end == '\0') {
                            if (n_tok > (1ULL << 21)) {
                                std::fprintf(stderr, "strata-poly: binary token frame too large (%llu); closing\n", n_tok);
                                break;
                            }
                            if (n_tok >= 1) {
                                l.resize(sp);
                                ids.resize((size_t) n_tok);
                                const size_t need = (size_t) n_tok * sizeof(int32_t);
                                uint8_t* dst = reinterpret_cast<uint8_t*>(ids.data());
                                size_t got_total = 0;
                                const uint64_t stop_seq0 = stop_seq.load();
                                bool cancelled_mid = false;
                                uint8_t drain_buf[65536];
                                while (got_total < need) {
                                    const size_t chunk = std::min<size_t>(need - got_total, sizeof(drain_buf));
                                    if (!cancelled_mid && stop_seq.load() != stop_seq0) {
                                        cancelled_mid = true;
                                    }
                                    uint8_t* target = cancelled_mid ? drain_buf : (dst + got_total);
                                    const size_t got = std::fread(target, 1, chunk, stdin);
                                    if (got == 0) break;
                                    got_total += got;
                                }
                                if (got_total != need) {
                                    std::fprintf(stderr, "strata-poly: short binary token frame (%zu of %zu bytes)\n",
                                                 got_total, need);
                                    break;
                                }
                                if (cancelled_mid) {
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            push(Item{std::move(l), std::move(ids), std::move(grammar)});
        }
        // The server closes the input after its QUIT; without one, the server is gone (#195: the engine then
        // ended with nothing in its log)
        if (!quit)
            std::fprintf(stderr, "strata-poly: the engine's input closed without a QUIT (the server ended, or was "
                                 "ended); the engine ends\n");
        push(Item{"QUIT", {}, {}});
    }
    void push(Item it) {
        {
            std::lock_guard<std::mutex> l(m_);
            // A STOP read before this GEN / GENI line is stale; one read after it is for this request (#8275).
            // BGEN / BGENI are not cleared here: in --batch they can be queued while another slot is stopping.
            if (it.line.rfind("GEN ", 0) == 0 || it.line.rfind("GENI ", 0) == 0) {
                stop.store(false);
            }
            q_.push_back(std::move(it));
        }
        cv_.notify_one();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::vector<int32_t> last_ids_;
    GrammarFrame last_grammar_;
    std::thread th_;
};

struct Session;
uint64_t session_binds(const Engine& engine);
std::filesystem::path session_path(const std::string& name);
std::string path_utf8(const std::filesystem::path& p);
strata::poly::DiskPrefixLoad load_shared_prefix_file(Engine& engine, uint64_t binds, const std::string& file_name,
                                                     const strata::poly::PrefixStreamLoader& load,
                                                     bool touch_mtime = true,
                                                     const char* label = "shared prefix cache",
                                                     bool unlink_on_corrupt = true);
std::string index_disk_pin_named(Session& ss, const std::string& slot_name, const std::string& file_name, bool& io);

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;   // parking leaves this much physical RAM free
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
    std::string conv_cache_dir;      // --conversation-cache-dir: optional disk spill tier for parked conversations
    long long conv_cache_disk_mib = -1;   // --conversation-cache-disk-mib: -1 unset (defaults to 2048 when dir set)
    std::string shared_prefix_dir;   // --shared-prefix-dir: persistent disk cache for auto-captured shared prefixes
};

struct Session {
    // PrefaultPool calls admit() on its worker while the session polls the same pressure policy.
    struct RamPolicy : strata::core::HostRamPressurePolicy {
        using HostRamPressurePolicy::HostRamPressurePolicy;
        std::mutex mu;
    };

    Engine& engine;
    std::vector<int32_t> eos;
    CacheFlags flags;
    std::shared_ptr<RamPolicy> ram_policy;
    using ConvWriter = strata::poly::ConvDiskWriterT<strata::core::SessionHasher>;
    uint64_t conv_disk_binds = 0;
    uint64_t shared_prefix_binds = 0;
    strata::poly::ConvDirLock conv_dir_lock;          // destroyed LAST: holds dir lock until writer has joined
    std::shared_ptr<ConvWriter> conv_disk_writer;     // created BEFORE kept so callbacks never dangle
    Conversations<Engine> kept;   // the conversation in the engine, and the parked ones
    Sampler sampler;
    std::unique_ptr<PolyGrammarEngine> grammar_engine;
    std::mt19937_64 rng{std::random_device{}()};
    const std::vector<int32_t>* follow = nullptr;   // --follow: the answer's tokens, taken in place of the picks
    const float* picked_from = nullptr;             // the logits of the last token picked
    bool reads_logits = false;                      // something reads picked_from (--top-probs)
    long long asked = 0, reused = 0;   // prompt tokens of every request, and those of them not read again
    // Guesses at the tokens to come, checked a window at a time (Engine::window).  They come from the block some
    // files carry for it (Engine::draft), and from the conversation: when the last tokens repeat an earlier stretch
    // of it, what followed there is the guess.  The policy learns from the windows so far, their hits and their
    // time, which of the two pays.  It and the repeats are the other engine's (strata/spec).
    int most;                             // the tokens of a window at most; 1: no guesses
    bool look;                            // guess from repeats
    strata::spec::SuffixDrafter repeats;
    std::vector<int32_t> repeats_synced;
    strata::poly::ContextSuffixAutomaton sam;
    strata::spec::DraftPolicy policy;
    Guesses guesses;                      // whether the block is asked in a round, and for how many (guesses.hpp)
    // --partial-window: the window tokens the block's guesses may fill, from 2 up while they are right (wide_cap.hpp).
    // One for the Session, so for every request and room of --serve: each answer starts at 2, and what it learned of
    // the machine (the hold, the means) stays.  The batch slots' step() rounds do not go through it.
    strata::poly::WideCap wide;
    int piece_calls = kPiece;             // generate()'s pieces when it is given `between`
    int64_t piece_max_tokens = 0;         // when > 0, caps a piece's tokens (while batch slots write)
    strata::poly::PrefillSliceController prefill_slice{strata::poly::PrefillSliceConfig::from_env()};
    Clock::time_point last_mild_shrink_{};
    bool has_mild_shrink_ = false;
    Clock::time_point last_empty_shrink_{};
    bool has_empty_shrink_ = false;
    std::string pinned;                   // --pinned-session: the file serve() pins before its first request
    std::string pin_dir;                  // --pin-dir: folder of persisted <name>.bin named prefix pins
    std::string conv_cache_dir;           // --conversation-cache-dir: folder of spilled conv-<hash>.bin rooms
    long long conv_cache_disk_mib = 0;    // effective requested disk quota in MiB (0 = off)
    std::string shared_prefix_dir;        // --shared-prefix-dir: folder of persisted prefix-<hash>.bin auto prefixes
    std::vector<Engine::CoRead> co_read;  // BCO: prompts for generate()'s first read() to take along
    bool co_done = false;                 // and that read took them
    bool trace_events = false;            // --trace-events / STRATA_TRACE_EVENTS=1: opt-in TTRACE control lines
    int mtp_window = kBlockWindow;        // --mtp-window / STRATA_POLY_MTP_WINDOW (default 8 on Qwen4 when window>=8, else 4)
    bool leviathan = false;               // --leviathan / STRATA_POLY_LEVIATHAN=1: exact lossless rejection sampling
    bool stochastic_mtp = true;           // --stochastic-mtp / STRATA_POLY_STOCHASTIC_MTP (default ON under --leviathan)
    float draw_temp_scale = 0.4f;         // --draw-temp / STRATA_POLY_DRAW_TEMP: DFlash2/DMTP draw temperature scale
    float mtp_draw_temp_scale = 0.4f;     // STRATA_POLY_MTP_DRAW_TEMP: MTP draw temperature scale (default = draw_temp_scale)
    bool lookup_aimd = false;             // STRATA_POLY_LOOKUP_AIMD=1: opt-in adaptive AIMD burst lookup window (up to 64)
    int batch_mtp_cap = 0;                // --batch-mtp-cap / STRATA_POLY_BATCH_MTP_CAP (0 = auto row budget cap)
    uint64_t draw_round_ctr = 0;          // monotonic counter for DFlash2/DMTP/MTP Philox stream

    // Declared strictly AFTER `kept` so ~Session() drains and joins the async disk writers BEFORE `kept` is destroyed.
    struct ConvDiskStopper {
        std::shared_ptr<ConvWriter> w;
        ~ConvDiskStopper() {
            if (w) w->stop_and_join();
        }
    } conv_disk_stopper;
    strata::poly::SharedPrefixDiskWriterT<strata::core::SessionHasher> shared_prefix_writer;

    void drain_completed_prefix_saves() {
        for (const auto& done : shared_prefix_writer.take_completed()) {
            kept.attach_auto_prefix_disk_path(done.at, done.tokens, done.path_utf8);
        }
    }

    void configure_spec(int req_mtp_window, bool lev, bool stoch_mtp, float draw_scale, float mtp_draw_scale,
                        bool aimd_lookup, int bm_cap) {
        const bool is_qwen4 = engine.meta_u("qwen4exp.hyper_connection.count", 0) > 0;
        mtp_window = strata::poly::Engine::resolve_mtp_window(
            req_mtp_window, most, kBlockWindow, is_qwen4, engine.is_pre_sm80());
        leviathan = lev;
        stochastic_mtp = stoch_mtp;
        draw_temp_scale = (std::isfinite(draw_scale) && draw_scale >= 0.f) ? draw_scale : 0.4f;
        mtp_draw_temp_scale =
            (std::isfinite(mtp_draw_scale) && mtp_draw_scale >= 0.f) ? mtp_draw_scale : draw_temp_scale;
        lookup_aimd = aimd_lookup;
        batch_mtp_cap = std::max(0, bm_cap);
        float cpu_scale = 1.0f;
        if (engine.total_experts() > 0 && engine.outside_gib() > 0.01) {
            const float spill = 1.0f - (float) engine.cached_experts() / (float) engine.total_experts();
            const float frac = std::clamp((spill - 0.15f) / 0.65f, 0.0f, 1.0f);
            cpu_scale = 1.0f + 0.5f * frac;
        }
        guesses.set_mtp_cpu_scale(cpu_scale);
    }

    static uint64_t min_free_mib_to_bytes(int64_t mib) {
        const uint64_t clamped = (uint64_t) std::max<int64_t>(mib, 0);
        return clamped > (UINT64_MAX >> 20) ? UINT64_MAX : (clamped << 20);
    }

    void sync_policy_all_cached() {
        policy.set_all_cached(strata::poly::Engine::should_use_all_cached_policy(
            engine.cached_experts(), engine.total_experts(), engine.is_pre_sm80()));
    }

    void init_grammar(const std::string& model_path, bool enable) {
        grammar_engine.reset();
        if (!enable) return;
        strata::poly::PolyVocabData vocab;
        std::string verr;
        bool ok = false;
        const auto views = engine.model_views();
        if (!views.empty() && views[0].first != nullptr && views[0].second > 0) {
            ok = strata::poly::read_gguf_vocab(views[0].first, views[0].second, vocab, &verr);
        } else if (!model_path.empty()) {
            std::string first_path = model_path;
            try {
                const auto splits = strata::gguf_split_paths(model_path);
                if (!splits.empty()) first_path = splits[0];
            } catch (...) {
            }
            ok = strata::poly::read_gguf_vocab_file(first_path, vocab, &verr);
        }
        if (!ok || !vocab.valid()) return;
        try {
            const int gthreads = std::clamp(engine.threads() > 0 ? engine.threads() : 4, 1, 4);
            grammar_engine = std::make_unique<PolyGrammarEngine>(std::move(vocab), engine.n_vocab(), eos, gthreads);
            std::fprintf(stderr, "strata-poly: XGrammar constrained decoding ready (vocab=%d, stop_ids=%zu)\n",
                         grammar_engine->n_vocab(), eos.size());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata-poly: grammar engine disabled (%s)\n", e.what());
            grammar_engine.reset();
        }
    }
    Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, int lookup)
        : engine(e), eos(std::move(eos_ids)), flags(f),
          ram_policy(std::make_shared<RamPolicy>(min_free_mib_to_bytes(f.min_free_mib))),
          conv_disk_binds(f.conv_cache_dir.empty() ? 0 : session_binds(e)),
          shared_prefix_binds(f.shared_prefix_dir.empty() ? 0 : session_binds(e)),
          conv_disk_writer(f.conv_cache_dir.empty() ? nullptr : std::make_shared<ConvWriter>(2, stderr)),
          kept(e, with_floor(e, f, conv_disk_binds, shared_prefix_binds, conv_disk_writer, ram_policy)),
          most(lookup > 0 || e.drafts() ? std::min<int>(e.max_window(), strata::spec::DraftPolicy::kMaxT) : 1),
          look(lookup > 0 && most > 1),
          repeats(std::max(lookup, 3), 64, (size_t) e.max_context() + 4096), policy(most),
          wide(e.partial_window_on() && e.drafts() ? std::min(most, e.guesses_at_once() ? most : kBlockWindow) : 0),
          conv_cache_dir(f.conv_cache_dir),
          conv_cache_disk_mib(f.conv_cache_dir.empty() ? 0
                              : (f.conv_cache_disk_mib > 0 ? f.conv_cache_disk_mib
                                                           : (long long) strata::poly::kConvDefaultDiskMib)),
          shared_prefix_dir(f.shared_prefix_dir),
          conv_disk_stopper{conv_disk_writer} {
        sync_policy_all_cached();
    }

    static CacheOptions with_floor(Engine& e, const CacheFlags& f, uint64_t cd_binds, uint64_t sp_binds,
                                   const std::shared_ptr<ConvWriter>& cd_writer,
                                   const std::shared_ptr<RamPolicy>& policy) {
        CacheOptions o = f.o;
        o.log = stderr;
        o.available = [&e]() { return e.effective_host_avail_bytes(); };
        o.admit = [&e, floor = min_free_mib_to_bytes(f.min_free_mib), policy](size_t bytes) {
            const auto avail = e.effective_host_avail_bytes();
            if (policy && floor > 0) {
                std::lock_guard<std::mutex> lk(policy->mu);
                const auto d = policy->evaluate(Clock::now(), avail, true);
                if (d.active) return false;
            }
            return strata::core::conversation_memory_admit(avail, bytes, floor);
        };
        o.auto_prefix_admit = [&e, floor_b = min_free_mib_to_bytes(f.min_free_mib)](size_t need) {
            if (floor_b == 0) return true;
            const auto avail = e.effective_host_avail_bytes();
            return !avail || (*avail > floor_b && (*avail - floor_b) >= need);
        };
        o.recoverable_load_error = [](const std::exception& ex) {
            return dynamic_cast<const strata::poly::KvFull*>(&ex) != nullptr;
        };
        if (!f.shared_prefix_dir.empty()) {
            o.load_disk_prefix = [&e, sp_binds](const std::string& path,
                                                const strata::poly::PrefixStreamLoader& load) {
                return load_shared_prefix_file(e, sp_binds, path, load);
            };
        }
        const uint64_t pin_binds = sp_binds ? sp_binds : (cd_binds ? cd_binds : session_binds(e));
        o.load_disk_pin = [&e, pin_binds](const std::string& path,
                                          const strata::poly::PrefixStreamLoader& load) {
            return load_shared_prefix_file(e, pin_binds, path, load, /*touch_mtime=*/false, "disk pin",
                                           /*unlink_on_corrupt=*/false);
        };
        if (!f.conv_cache_dir.empty() && cd_writer) {
            const std::filesystem::path dir = session_path(f.conv_cache_dir);
            o.spill_disk_conv = [cd_writer, dir, cd_binds](strata::poly::ConvDiskPayload&& payload,
                                                           size_t pinned_bytes, bool sync_heap, bool nonblocking_io,
                                                           const std::vector<std::string>& protected_paths) {
                strata::poly::DiskConvSpillOutcome out;
                if (cd_writer->disk_budget_bytes() == 0 || !payload.valid()) return out;
                const uint64_t key = strata::poly::conv_file_key<strata::core::SessionHasher>(
                    cd_binds, payload.tokens.data(), (int64_t) payload.tokens.size());
                const std::string fname = strata::poly::conv_filename(key);
                const std::filesystem::path final_path = dir / fname;
                const std::string final_utf8 = path_utf8(final_path);
                std::vector<std::filesystem::path> prot;
                prot.reserve(protected_paths.size());
                for (const std::string& sp : protected_paths) prot.push_back(session_path(sp));
                if (sync_heap) {
                    const auto stream_body = [&](auto&& put) -> bool {
                        if (!put(&payload.head, sizeof(payload.head))) return false;
                        if (!put(payload.tokens.data(), payload.tokens.size() * sizeof(int32_t))) return false;
                        const size_t state_b = (size_t) payload.head.state_bytes;
                        for (const auto& m : payload.marks) {
                            strata::poly::Spill::ReadPin pin(m.blob);
                            if (!pin || pin.bytes() < state_b) return false;
                            if (!put(&m.pos, sizeof(m.pos)) || !put(pin.data(), state_b)) return false;
                        }
                        for (const auto& rs : payload.row_segs)
                            if (!put(&rs.desc, sizeof(rs.desc))) return false;
                        for (const auto& rs : payload.row_segs) {
                            if (rs.byte_len > 0) {
                                strata::poly::Spill::ReadPin pin(rs.blob);
                                if (!pin || pin.bytes() < rs.byte_len) return false;
                                if (!put(pin.data(), rs.byte_len)) return false;
                            }
                        }
                        return true;
                    };
                    auto sr = cd_writer->write_sync({cd_binds, key}, dir, fname, final_path, final_utf8,
                                                    payload.body_bytes, prot, nonblocking_io, stream_body);
                    payload.release_buffers();
                    out.key = key;
                    out.path_utf8 = final_utf8;
                    out.pruned_fnames = std::move(sr.pruned_fnames);
                    if (sr.dedup_saved || sr.dedup_inflight) out.enqueued_pins = false;
                    if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                    else if (sr.dedup_inflight) out.status = strata::poly::DiskConvSpillStatus::queued;
                    return out;
                }
                const uint64_t total = strata::poly::kConvFrameBytes + payload.body_bytes;
                const auto pre = cd_writer->precheck(cd_binds, key, total, final_path);
                if (pre == ConvWriter::EnqueueResult::dedup_saved) {
                    std::error_code ec;
                    std::filesystem::last_write_time(final_path, std::filesystem::file_time_type::clock::now(), ec);
                    out.status = strata::poly::DiskConvSpillStatus::ready;
                    out.key = key;
                    out.path_utf8 = final_utf8;
                    out.enqueued_pins = false;
                    return out;
                }
                if (pre == ConvWriter::EnqueueResult::dedup_inflight) {
                    out.status = strata::poly::DiskConvSpillStatus::queued;
                    out.key = key;
                    out.path_utf8 = final_utf8;
                    out.enqueued_pins = false;
                    return out;
                }
                if (pre != ConvWriter::EnqueueResult::queued) return out;
                ConvWriter::Job job;
                job.key = {cd_binds, key};
                job.dir = dir;
                job.fname = fname;
                job.final_path = final_path;
                job.final_utf8 = final_utf8;
                job.pinned_bytes = pinned_bytes;
                job.heap_bytes = payload.heap_bytes;
                job.protected_paths = std::move(prot);
                job.payload = std::move(payload);
                const auto er = cd_writer->enqueue(std::move(job));
                out.key = key;
                out.path_utf8 = final_utf8;
                if (er == ConvWriter::EnqueueResult::queued) {
                    out.status = strata::poly::DiskConvSpillStatus::queued;
                } else if (er == ConvWriter::EnqueueResult::dedup_inflight) {
                    out.status = strata::poly::DiskConvSpillStatus::queued;
                    out.enqueued_pins = false;
                } else if (er == ConvWriter::EnqueueResult::dedup_saved) {
                    out.status = strata::poly::DiskConvSpillStatus::ready;
                    out.enqueued_pins = false;
                }
                return out;
            };
            o.spill_disk_conv_direct = [cd_writer, dir, cd_binds](
                                           const strata::poly::ConvSavedHeader&,
                                           uint64_t body_bytes, const std::vector<int32_t>& tokens,
                                           const std::function<bool(const std::function<bool(const void*, size_t)>&)>&
                                               stream_body,
                                           const std::vector<std::string>& protected_paths) {
                strata::poly::DiskConvSpillOutcome out;
                if (cd_writer->disk_budget_bytes() == 0 || tokens.empty()) return out;
                const uint64_t key = strata::poly::conv_file_key<strata::core::SessionHasher>(
                    cd_binds, tokens.data(), (int64_t) tokens.size());
                const std::string fname = strata::poly::conv_filename(key);
                const std::filesystem::path final_path = dir / fname;
                const std::string final_utf8 = path_utf8(final_path);
                std::vector<std::filesystem::path> prot;
                prot.reserve(protected_paths.size());
                for (const std::string& sp : protected_paths) prot.push_back(session_path(sp));
                auto sr = cd_writer->write_sync({cd_binds, key}, dir, fname, final_path, final_utf8, body_bytes,
                                                prot, /*try_lock_io=*/false, stream_body);
                out.key = key;
                out.path_utf8 = final_utf8;
                out.pruned_fnames = std::move(sr.pruned_fnames);
                if (sr.dedup_saved || sr.dedup_inflight) out.enqueued_pins = false;
                if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                else if (sr.dedup_inflight) out.status = strata::poly::DiskConvSpillStatus::queued;
                return out;
            };
            o.take_completed_disk_convs = [cd_writer]() {
                std::vector<strata::poly::DiskConvCompleted> out;
                for (auto& ev : cd_writer->take_completed()) {
                    out.push_back({ev.key.hash, std::move(ev.path_utf8), ev.ok, std::move(ev.pruned_fnames)});
                }
                return out;
            };
            o.wait_disk_conv = [cd_writer, cd_binds](uint64_t key) {
                cd_writer->wait_for_key({cd_binds, key});
            };
            o.pending_disk_conv_bytes = [cd_writer]() { return cd_writer->pending_bytes(); };
            o.pending_disk_conv_heap_bytes = [cd_writer]() { return cd_writer->pending_heap_bytes(); };
            o.load_disk_conv = [&e, cd_writer, cd_binds](
                                   const std::string& path_str, const std::vector<int32_t>& expected_seq,
                                   int64_t need, const strata::poly::DiskConvCommitFn& commit) {
                const std::filesystem::path p = session_path(path_str);
                auto guard = cd_writer->protect_restore(p);
                const auto r = strata::poly::load_conv_file_mmap<strata::core::SessionHasher>(
                    p, cd_binds, e.row_bytes(), e.state_bytes(), e.max_context(), expected_seq, need, commit,
                    stderr);
                if (r == strata::poly::DiskConvLoad::corrupt || r == strata::poly::DiskConvLoad::cut) {
                    uint64_t h = 0;
                    if (strata::poly::parse_conv_hash_from_name(path_utf8(p.filename()), h))
                        cd_writer->forget_saved(cd_binds, h);
                }
                return r;
            };
        }
        return o;
    }

    void maybe_shrink_host_ram(bool force = false) {
        if (!ram_policy || ram_policy->soft_floor_bytes() == 0) return;
        std::unique_lock<std::mutex> lk(ram_policy->mu);
        const Clock::time_point now = Clock::now();
        if (!ram_policy->should_poll(now, force)) return;
        const auto avail = engine.effective_host_avail_bytes();
        const auto decision = ram_policy->evaluate(now, avail, force);
        lk.unlock();
        if (!decision.under_pressure) {
            has_mild_shrink_ = false;
            has_empty_shrink_ = false;
            engine.note_host_ram_ok();
            return;
        }
        const uint64_t avail_b = avail.value_or(0);
        const uint64_t soft_b = ram_policy->soft_floor_bytes();
        const bool severe = avail_b < ram_policy->floor_bytes() / 2;
        const bool trim_mapped = engine.uses_mapped_cold_experts();
        const bool mapped_pressure = severe && engine.cold_lut_file_backed();
        if (!trim_mapped && !mapped_pressure && avail && severe) kept.clear_auto_prefixes();
        std::optional<uint64_t> after;
        size_t eng_freed = 0;
        const bool empty_cooldown = !force && has_empty_shrink_ && ms_since(last_empty_shrink_) < 5000.0;
        if (!empty_cooldown && (severe || force || !has_mild_shrink_ || ms_since(last_mild_shrink_) >= 5000.0)) {
            const size_t target =
                severe ? SIZE_MAX
                       : (size_t) std::min<uint64_t>(
                             (avail_b < soft_b ? (soft_b - avail_b) : 0) + (uint64_t(256) << 20), SIZE_MAX);
            eng_freed = engine.shrink_host_ram(target);
            if (trim_mapped || (mapped_pressure && eng_freed > 0)) after = engine.effective_host_avail_bytes();
            if (eng_freed >= (size_t(16) << 20)) {
                last_mild_shrink_ = now;
                has_mild_shrink_ = true;
                has_empty_shrink_ = false;
            } else {
                last_empty_shrink_ = now;
                has_empty_shrink_ = true;
            }
        }
        const bool recovered = trim_mapped && after && *after >= soft_b;
        if (trim_mapped && !recovered && avail && severe) kept.clear_auto_prefixes();
        if (!trim_mapped && avail && mapped_pressure) {
            const auto free_now = eng_freed ? after : avail;
            if (free_now.value_or(avail_b) < ram_policy->floor_bytes() / 2) kept.clear_auto_prefixes();
        }
        const size_t evicted = recovered ? 0 : kept.evict_to_ram_budget(soft_b);
        if (recovered && avail && *avail < soft_b) {
            std::fprintf(stderr, "strata-poly: host RAM recovered after engine trim: %llu -> %llu MiB (floor %llu MiB)\n",
                         (unsigned long long) (*avail >> 20), (unsigned long long) (*after >> 20),
                         (unsigned long long) (soft_b >> 20));
        } else if (eng_freed > 0 && evicted == 0) {
            std::fprintf(stderr,
                         "strata-poly: host RAM pressure (avail=%llu MiB < soft_floor=%llu MiB): "
                         "released %zu MiB of engine host buffers\n",
                         (unsigned long long) (avail_b >> 20),
                         (unsigned long long) (soft_b >> 20),
                         eng_freed >> 20);
        }
    }

    bool is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

    struct Result {
        int64_t produced = 0, resume = 0, read = 0;
        int64_t gave_way = -1;   // where `between` stopped the read
        int64_t guessed = 0, guessed_right = 0;
        double prompt_ms = 0, decode_ms = 0;
        const char* finish = "length";
        bool ephemeral_refused = false;
    };

    // Reads the prompt and generates.  on_token gets every token, the end-of-sequence one included.  The rows of
    // the prompt's pictures have ids below zero (take_pictures()); `pad` is the token they stand in for.
    // `between`, when given, reads the prompt in pieces of piece_calls calls and is asked after each but the last
    // one, with where the read is: false stops it there, as a cancel does, and the conversation holds what was read.
    template<class OnToken, class OnProgress>
    Result generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, int64_t turn_at,
                    int64_t max_new, const Sampling& s, const std::atomic<bool>& stop, OnToken on_token,
                    OnProgress on_progress, const std::function<bool(int64_t)>* between = nullptr,
                    bool prefill_only = false, int64_t prefix_at = -1, int64_t min_prefill_scope = 0,
                    const std::function<void()>* on_prefill_done = nullptr,
                    const std::function<void()>* on_flush = nullptr,
                    const std::function<void()>* on_cache_change = nullptr,
                    const std::vector<int64_t>* extra_marks = nullptr,
                    PolyGrammarState* grammar = nullptr,
                    bool ephemeral = false) {
        Result r;
        const int64_t n = (int64_t) ids.size();
        Clock::time_point t0 = Clock::now(), shown = t0;   // bringing a parked conversation back is prompt time
        engine.images(pictures.at.data(), (int) pictures.at.size());
        drain_completed_prefix_saves();
        r.resume = kept.resume(ids, prefill_only, ephemeral);
        if (r.resume < 0) {
            r.ephemeral_refused = true;
            r.finish = "ephemeral_would_evict";
            return r;
        }
        if (prefill_only && ephemeral && r.resume == n) {
            asked += n;
            reused += r.resume;
            on_progress(r.resume, n, 0.0, true);
            r.prompt_ms = ms_since(t0);
            r.finish = "stop";
            return r;
        }
        // a long prompt read on a cut cache goes through the slow cold path: map the whole cache again first
        if (engine.kv_demoted() && n - r.resume > 256) engine.promote_kv();
        const double resume_ms = ms_since(t0);
        if (trace_events && r.resume > 0) {
            std::printf("TTRACE {\"kind\":\"pin_restore\",\"ts_ms\":%lld,\"dur_ms\":%.2f,"
                        "\"reused\":%lld,\"prompt_tokens\":%lld}\n",
                        (long long) unix_ms_now(), resume_ms, (long long) r.resume, (long long) n);
            std::fflush(stdout);
        }
        if (const size_t freed = engine.trim_kv(n)) {
            if (!ephemeral) maybe_shrink_host_ram(false);
            const int had = engine.cached_experts();
#if defined(STRATA_GPU_METAL)
            engine.mind_vram(/*allow_grow=*/false);
#else
            engine.mind_vram();
#endif
            sync_policy_all_cached();
            if (on_cache_change && *on_cache_change) (*on_cache_change)();
            std::fprintf(stderr, "strata-poly: the attention caches gave back %.2f GiB that this request and the one "
                                 "before do not reach; the expert cache %d -> %d experts\n",
                         double(freed) / double(1ull << 30), had, engine.cached_experts());
        }
        kept.turn_at(turn_at);
        if (prefix_at > 0 && prefix_at < n) kept.prefix_at(prefix_at);
        if (flags.o.radix_prefix && extra_marks && !extra_marks->empty()) {
            std::vector<int64_t> filtered;
            filtered.reserve(extra_marks->size());
            for (int64_t p : *extra_marks)
                if (p > 0 && p < n - 1) filtered.push_back(p);
            if (!filtered.empty()) kept.extra_marks(filtered);
        }
        asked += n;
        reused += r.resume;
        on_progress(r.resume, n, 0.0, true);
        if (s.seed != 0) rng.seed(s.seed);

        // The last token goes in alone, for the logits that come with it.  The tokens before it go in as many at
        // a time as the engine takes.  A stretch of prompt without pictures goes in several calls' worth at once,
        // which the engine reads faster than the calls (read()), and the checkpoints due inside are the engine's
        // to write.  A stretch with a picture in it goes in eval() calls, a picture whole, up to the checkpoint;
        // the text before and after that picture is read like a prompt without pictures.
        const bool pictures_any = !pictures.at.empty();
        std::vector<std::pair<int64_t, uint8_t*>> due;
        std::vector<Engine::Mark> marks;
        int64_t prefill_total = std::max<int64_t>(min_prefill_scope, std::max<int64_t>(0, n - r.resume));
        for (const auto& c : co_read) prefill_total += c.n;
        const int prefill_scope_n = (int) std::min<int64_t>(prefill_total, INT_MAX);
        Engine::PrefillScope prefill_scope(engine, prefill_scope_n);
        if (!pictures_any && co_read.empty()) engine.set_prompt_end_hint(n);
        for (int64_t i = r.resume; i < n;) {
            if (stop.load()) {
                r.finish = "cancel";
                break;
            }
            const bool last = i == n - 1;
            const int64_t most =
                between ? (piece_max_tokens > 0 ? piece_max_tokens : (int64_t) piece_calls * engine.max_rows())
                        : INT64_MAX;
            // How far the text from i runs: to the next picture's first row, or to the last token, which goes in
            // alone.  read() takes no row of a picture, so only a run of text can go through it.  A run shorter
            // than a call keeps to eval(): its pieces are the calls it would take anyway.
            int64_t picture_at = n;
            bool in_picture = false;
            for (const auto& im : pictures.at) {
                if (i >= im.at && i < im.at + im.n) in_picture = true;
                else if (im.at > i && im.at < picture_at) picture_at = im.at;
            }
            const int64_t text_run = in_picture ? 0 : std::min<int64_t>(picture_at, n - 1) - i;
            const bool text = !pictures_any || text_run >= engine.max_rows();
            const int64_t room = std::min<int64_t>({text ? text_run : n - 1 - i,
                                                    text ? engine.max_read() : engine.max_rows(), most});
            const int64_t m = last ? 1 : text ? room : engine.whole(i, kept.until_checkpoint(i, room));
            kept.before(i, last);
            if (text && !last) {
                kept.inside(i, m, due);
                marks.clear();
                for (const auto& d : due) marks.push_back({(int) d.first, d.second});
                // A long prompt is one read.  Between its layers the read says how far it is, and a request that
                // was stopped gives it up there: the conversation is then at its last checkpoint.
                const std::function<bool(int, int)> turn = [&](int done, int of) {
                    if (stop.load()) return false;
                    if (ms_since(shown) >= 500.0) {
                        on_progress(i + m * done / of, n, ms_since(t0), false);
                        shown = Clock::now();
                    }
                    return true;
                };
                // the prompts co_read holds go in the same pass as this request's first read (Strata's BCO)
                const bool with_co = !co_read.empty();
                if (!engine.read(ids.data() + i, (int) m, marks.data(), (int) marks.size(), &turn,
                                 with_co ? co_read.data() : nullptr, (int) co_read.size())) {
                    co_read.clear();
                    kept.rewind();
                    r.finish = "cancel";
                    break;
                }
                co_done = with_co;
                co_read.clear();
            } else {
                // A request with nothing to read but its last token (the server's: one that wrote alone and goes on
                // in a slot, its prompt in the conversation) reads the BCO prompts on their own first.
                if (last && !co_read.empty()) {
                    co_done = engine.read(ids.data() + i, 0, nullptr, 0, nullptr, co_read.data(), (int) co_read.size());
                    co_read.clear();
                }
                if (last) engine.end_read();   // the last token, as the answer's, with the whole expert cache
                engine.eval(ids.data() + i, (int) m, last && !prefill_only);
            }
            kept.read(ids.data() + i, m);
            i += m;
            r.read += m;
            if (ms_since(shown) >= 500.0 || last) {
                on_progress(i, n, ms_since(t0), false);
                shown = Clock::now();
            }
            if (!ephemeral) maybe_shrink_host_ram(false);
            if (engine.rebalance_memory(/*allow_grow=*/false, /*mid_gen=*/true)) {
                sync_policy_all_cached();
                if (on_cache_change && *on_cache_change) (*on_cache_change)();
            }
            if (between && i < n - 1 && !(*between)(i)) {
                r.gave_way = i;
                r.finish = "cancel";
                break;
            }
        }
        engine.end_read();
        kept.prompt_was(n);
        r.prompt_ms = ms_since(t0);
        if (std::strcmp(r.finish, "cancel") == 0) return r;
        // the prefix snapshot reads the attention rows: take it while the cache is still whole in VRAM (--kv-block-stage-above)
        if (on_prefill_done && *on_prefill_done) (*on_prefill_done)();
        engine.demote_kv();   // --kv-block-stage-above: the prompt is read, decoding runs on the ring and the block cache
        if (prefill_only) {
            r.finish = "stop";
            return r;
        }

        t0 = Clock::now();
        Clock::time_point dec_win_t0 = t0;
        strata::poly::Stats dec_win_st = trace_events ? engine.stats() : strata::poly::Stats{};
        int64_t dec_win_tok0 = 0;
        int64_t dec_win_doff0 = 0;
        int64_t dec_win_dacc0 = 0;
        const auto flush_decode_window = [&](bool force) {
            if (!trace_events || max_new <= 1) return;
            const double wms = ms_since(dec_win_t0);
            const int64_t dtok = r.produced - dec_win_tok0;
            if (!force && wms < 250.0) return;
            if (dtok <= 0) return;
            const int64_t ddoff = r.guessed - dec_win_doff0;
            const int64_t ddacc = r.guessed_right - dec_win_dacc0;
            const strata::poly::Stats cur = engine.stats();
            char extra[256];
            const int used = std::snprintf(extra, sizeof(extra),
                                           "\"tokens\":%lld,\"total_generated\":%lld,"
                                           "\"drafts_offered\":%lld,\"drafts_accepted\":%lld",
                                           (long long) dtok, (long long) r.produced,
                                           (long long) ddoff, (long long) ddacc);
            if (wide.active() && used > 0 && used < (int) sizeof(extra))
                std::snprintf(extra + used, sizeof(extra) - (size_t) used, ",\"wide_cap\":%d,\"wide_backoffs\":%lld",
                              wide.cap(), wide.backoffs());
            emit_ttrace_stats("decode_window", unix_ms_now(), wms, cur, dec_win_st, extra);
            std::fflush(stdout);
            dec_win_t0 = Clock::now();
            dec_win_st = cur;
            dec_win_tok0 = r.produced;
            dec_win_doff0 = r.guessed;
            dec_win_dacc0 = r.guessed_right;
        };
        std::vector<int32_t> history = kept.seq();
        std::replace_if(history.begin(), history.end(), [](int32_t t) { return t < 0; }, pad);
        static const bool omni_tree_on = [] {
            const char* v = std::getenv("STRATA_POLY_OMNI_TREE");
            return !(v != nullptr && v[0] == '0');
        }();
        if (look) {
            const size_t prev_n = repeats_synced.size();
            const bool prefix_ok =
                history.size() >= prev_n &&
                (prev_n == 0 || std::memcmp(repeats_synced.data(), history.data(), prev_n * sizeof(int32_t)) == 0);
            if (prefix_ok) {
                if (history.size() > prev_n) {
                    repeats.append(history.data() + prev_n, history.size() - prev_n);
                    repeats_synced.insert(repeats_synced.end(), history.begin() + (ptrdiff_t) prev_n, history.end());
                }
            } else {
                repeats.reset();
                repeats.append(history.data(), history.size());
                repeats_synced = history;
            }
        }
        if (omni_tree_on && most > 1) sam.sync_to(history.data(), (int) history.size());
        const auto pick = [&](const float* logits) {
            picked_from = logits;
            int32_t tok = 0;
            if (follow && r.produced < (int64_t) follow->size()) {
                tok = (*follow)[(size_t) r.produced];
            } else {
                const int32_t* gmask = grammar ? grammar->next_bitmask() : nullptr;
                tok = (int32_t) sampler.pick(logits, engine.n_vocab(), s, history, rng, gmask);
            }
            if (grammar) grammar->accept(tok);
            return tok;
        };
        const auto pick_picked_eval = [&]() -> int32_t {
            const int32_t g = engine.picked(0);
            if (!grammar || grammar->try_accept_greedy(g)) return g;
            return pick(engine.logits_picked());
        };
        const auto pick_picked_row = [&](int row, bool& overridden) -> int32_t {
            const int32_t g = engine.picked(row);
            if (!grammar || grammar->try_accept_greedy(g)) return g;
            overridden = true;
            return pick(engine.logits_of_picked(row));
        };
        const auto flush_tokens = [&]() {
            if (on_flush && *on_flush) (*on_flush)();
        };
        // Shows a token.  False when the answer ends with it.  The tokens a verify step accepts pass flush=false
        // and are flushed once right after that step's last one, before anything else can end the answer.
        const auto show = [&](int32_t t, bool flush = true) {
            on_token(t);
            if (flush) flush_tokens();
            ++r.produced;
            flush_decode_window(false);
            history.push_back(t);
            if (look) {
                repeats.append(t);
                repeats_synced.push_back(t);
            }
            if (omni_tree_on && most > 1) sam.push(t);
            if (is_eos(t)) r.finish = "stop";
            else if (stop.load()) r.finish = "cancel";
            else return r.produced < max_new;
            return false;
        };
        // a greedy pick that nothing else reads the logits for: a token at a time the card picks it.  Not with a
        // draft block that guesses a token at a time: Qwen3.6 with its MTP block wrote 0.4% slower after a short
        // prompt (RTX 5090, UD-Q3_K_M).  With grammar active, optimistic try_accept_greedy() keeps GPU argmax on
        // the fast path and falls back to on-demand logits only on grammar violations.
        const bool card_picks =
            Sampler::greedy(s) && !follow && !reads_logits && (!engine.drafts() || engine.guesses_at_once());
        wide.start();
        if (max_new > 0) {
            const int burst_max = engine.max_burst_window();
            const bool burst_allowed = engine.can_burst_window() && burst_max > engine.max_window();
            // Cap SAM burst verify at 15 (the captured RO-verify CUDA Graph horizon): M=15 verifies in ~6 ms inside
            // a captured CUDA Graph with zero GDN snapshots, whereas M=31/63 falls off RO-verify into uncaptured
            // mmvq_slots_kernel + cuLibraryLoadData (~100-188 ms).
            const int sam_burst_cap = (omni_tree_on && most > 1 && burst_allowed) ? std::min(15, burst_max) : most;
            int aimd_cap = (lookup_aimd && look && burst_allowed) ? std::min(64, burst_max) : sam_burst_cap;
            int aimd_win = most;
            int sam_streak = 0;
            std::vector<int32_t> w_buf(
                (size_t) std::max({most, aimd_cap, 16, (int) strata::spec::DraftPolicy::kMaxT}));
            std::vector<int32_t> sam_buf((size_t) std::max({most, aimd_cap, 64}));
            int32_t sam2_buf[8] = {};
            int32_t* const w = w_buf.data();
            constexpr int kMaxDraftArr = strata::spec::DraftPolicy::kMaxT > 16 ? strata::spec::DraftPolicy::kMaxT : 16;
            int32_t d[kMaxDraftArr];
            float dp[kMaxDraftArr] = {};
            strata::poly::PolyTreeSpec pruned_tree{};
            strata::poly::PolyTreeSpec omni_tree{};
            const int block_window = engine.guesses_at_once() ? most : mtp_window;
            const bool use_leviathan = leviathan && s.temperature > 0.f && !follow;
            const bool use_dcut = engine.guesses_at_once() && !engine.is_dmtp_active() && !use_leviathan &&
                                  Guesses::dcut_enabled();
            static const bool chain_cascade_on = [] {
                const char* v = std::getenv("STRATA_POLY_CHAIN_CASCADE");
                return !(v != nullptr && v[0] == '0');
            }();
            static const float chain_thresh_env = [] {
                const char* v = std::getenv("STRATA_POLY_CHAIN_THRESH");
                if (!v || !*v) return -1.0f;
                return (float) std::atof(v);
            }();
            const bool all_cached_now = engine.total_experts() > 0 && engine.cached_experts() >= engine.total_experts();
            const float cache_frac_now = engine.total_experts() > 0
                                             ? (float) engine.cached_experts() / (float) engine.total_experts()
                                             : 1.0f;
            // Online EMA latency tracker for 8-row window() vs 9..15-row RO burst_window() and Block 2 draft.
            double ema_win8_ms = all_cached_now ? 8.5 : 32.0;
#if defined(STRATA_GPU_METAL)
            // On Metal, M=8 runs single-sync fused DFlash2 + fused GR/MoE waves whereas M=9..15 RO burst uses
            // unfused multi-chunk paths (~1.75x slower), so initialize the cost ratio and confidence gate higher.
            double ema_burst15_ms = all_cached_now ? 15.0 : 42.0;
#else
            double ema_burst15_ms = all_cached_now ? 12.0 : 40.0;
#endif
            double ema_chain_draft_ms = 1.5;
            double ema_blk2_cal = 0.85;
            double ema_win8_tps = 0.0;
            double ema_chain_tps = 0.0;
            int chain_rounds = 0;
#if defined(STRATA_GPU_METAL)
            const float def_chain_thresh = all_cached_now ? 0.25f : (cache_frac_now >= 0.35f ? 0.15f : 0.25f);
#else
            const float def_chain_thresh = all_cached_now ? 0.05f : (cache_frac_now >= 0.35f ? 0.10f : 0.20f);
#endif
            float chain_prod_thresh = chain_thresh_env >= 0.0f ? chain_thresh_env : def_chain_thresh;
            const int mtp_cum_env = Guesses::mtp_cum_env();
            const bool use_mtp_cum =
                !engine.guesses_at_once() && (mtp_cum_env >= 0 ? (mtp_cum_env != 0) : (block_window > kBlockWindow));
            const uint64_t lev_seed = use_leviathan ? (s.seed != 0 ? (uint64_t) s.seed : rng()) : 0ull;
            struct DrawCtxGuard {
                ~DrawCtxGuard() { strata::poly::dflash2_draw_context().clear(); }
            } draw_ctx_guard;
            strata::poly::dflash2_draw_context().clear();
            guesses.reset_mtp_request();
            bool prefetched_draft = false;
            int32_t prefetched_anchor = -1;
            int64_t prefetched_pos = -1;
            int32_t t = pick(engine.logits());   // picked, and not shown yet
            while (show(t)) {
                maybe_shrink_host_ram(false);
                // t goes into the model now, and with it guesses at what follows when there are any that pay
                const Clock::time_point round = Clock::now();
                const int64_t draft_pos = engine.pos();
                // Opt-in STRATA_POLY_LOOKUP_AIMD=1: adaptive burst lookup verification up to min(64, max_burst_window())
                // on 100% exact lookup streaks; byte-identical default path when lookup_aimd == false.
                if (lookup_aimd && look && aimd_win > most && engine.can_burst_window()) {
                    const int64_t ctx_room = engine.max_context() - draft_pos;
                    const int64_t tok_room = std::max<int64_t>(most, (max_new - r.produced) + 1);
                    const int burst_want = (int) std::min<int64_t>({(int64_t) aimd_win, ctx_room, tok_room});
                    if (burst_want > most) {
                        const int b_off_raw = repeats.propose(burst_want - 1, w + 1);
                        const int b_off = (grammar && grammar->active() && b_off_raw > 0)
                                              ? grammar->prune_drafts(w + 1, b_off_raw)
                                              : b_off_raw;
                        const int b_match = repeats.last_match();
                        if (b_off >= most && b_match >= kCopyMatch) {
                            const int bt = 1 + b_off;
                            w[0] = t;
                            prefetched_draft = false;
                            engine.clear_fused_draft();
                            strata::poly::dflash2_draw_context().clear();
                            int right = 0;
                            bool more = true;
                            int32_t next_t = t;
                            bool burst_override = false;
                            engine.burst_window(w, bt, card_picks, [&](int off, int m) -> bool {
                                for (int j = 0; j < m; ++j) {
                                    const int idx = off + j;
                                    if (idx < bt - 1) {
                                        if (use_leviathan) {
                                            const float* lg = engine.logits_of(j);
                                            picked_from = lg;
                                            int32_t tok_out = 0;
                                            const bool acc = sampler.verify_leviathan(
                                                lg, engine.n_vocab(), s, history, rng, w[idx + 1], nullptr, nullptr, 0,
                                                tok_out, grammar ? grammar->next_bitmask() : nullptr);
                                            next_t = tok_out;
                                            if (grammar) grammar->accept(next_t);
                                            if (acc) {
                                                more = show(next_t);
                                                if (!more) return false;
                                                ++right;
                                            } else {
                                                return false;
                                            }
                                        } else {
                                            next_t = card_picks ? pick_picked_row(j, burst_override) : pick(engine.logits_of(j));
                                            if (next_t == w[idx + 1]) {
                                                more = show(next_t);
                                                if (!more) return false;
                                                ++right;
                                            } else {
                                                return false;
                                            }
                                        }
                                    } else {
                                        next_t = card_picks ? pick_picked_row(j, burst_override) : pick(engine.logits_of(j));
                                    }
                                }
                                return true;
                            }, /*keep_logits=*/grammar != nullptr);
                            t = next_t;
                            engine.burst_keep(right + 1);
                            kept.read(w, right + 1);
                            r.guessed += bt - 1;
                            r.guessed_right += right + (more ? 0 : 1);
                            if (right == bt - 1 && more) {
                                aimd_win = std::min(aimd_cap, aimd_win < 32 ? aimd_win * 2 : aimd_win + 16);
                            } else {
                                aimd_win = std::max(most, aimd_win / 2);
                            }
                            if (!more) break;
                            continue;
                        }
                    }
                }
                const bool room = draft_pos + most <= engine.max_context();
                int offered = look && room ? repeats.propose(most - 1, w + 1) : 0;
                int match = repeats.last_match();
                int sam_k = 0;
                int sam_match = 0;
                int sam2_k = 0;
                int sam2_match = 0;
                if (omni_tree_on && most > 1 && room) {
                    const int max_sam = std::max(most - 1, aimd_cap - 1);
                    sam_k = sam.propose_two(max_sam, sam_buf.data(), sam_match, 6, sam2_buf, sam2_k, sam2_match);
                    // Tier 1 (Adaptive Tile-Aligned SAM Copy Ramp):
                    // Jump straight to captured M=15 on a strong exact suffix match (sam_match >= 8 && sam_k >= 10)
                    // at temperature 0 only: a sampled token leaves the copy often, and the rejected M=15 verifies
                    // cost ~4% decode on an 8 GB card (Qwen4 K3LITE at 0.85: 36% of their drafts accepted),
                    // or ramp 15 -> 31 -> 63 on verified copy streaks (100% lossless greedy equivalence).
                    const int min_burst_streak = engine.can_fuse_draft() ? 2 : 1;
                    const bool instant_sam15 = s.temperature <= 0.0f && sam_match >= 8 && sam_k >= 10 && aimd_cap >= 15;
                    const int eff_burst_win = instant_sam15 ? std::max(aimd_win, std::min(15, aimd_cap)) : aimd_win;
                    if ((instant_sam15 || (sam_match >= 6 && sam_streak >= min_burst_streak && aimd_win > most)) &&
                        eff_burst_win > most && engine.can_burst_window()) {
                        const int64_t ctx_room = engine.max_context() - draft_pos;
                        const int64_t tok_room = std::max<int64_t>(most, (max_new - r.produced) + 1);
                        const int burst_want = (int) std::min<int64_t>({(int64_t) eff_burst_win, (int64_t) (sam_k + 1), ctx_room, tok_room});
                        // Quantize RO-verify burst size to tile-aligned buckets ({12, 15, 31, 63} on Metal wide-M RO,
                        // {12, 15} otherwise) so graph capture never thrashes across intermediate lengths.
                        const int allowed = grammar && grammar->active()
                                                ? 1 + grammar->prune_drafts(sam_buf.data(), burst_want - 1)
                                                : burst_want;
#if defined(STRATA_GPU_METAL)
                        const int bt = allowed >= 63 ? 63 : (allowed >= 31 ? 31 : (allowed >= 15 ? 15 : (allowed >= 12 ? 12 : 0)));
#else
                        const int bt = allowed >= 15 ? 15 : (allowed >= 12 ? 12 : 0);
#endif
                        if (bt > most) {
                            w[0] = t;
                            std::copy(sam_buf.data(), sam_buf.data() + (bt - 1), w + 1);
                            prefetched_draft = false;
                            engine.clear_fused_draft();
                            strata::poly::dflash2_draw_context().clear();
                            int right = 0;
                            bool more = true;
                            int32_t next_t = t;
                            bool burst_override = false;
                            engine.burst_window(w, bt, card_picks, [&](int off, int m) -> bool {
                                for (int j = 0; j < m; ++j) {
                                    const int idx = off + j;
                                    if (idx < bt - 1) {
                                        if (use_leviathan) {
                                            const float* lg = engine.logits_of(j);
                                            picked_from = lg;
                                            int32_t tok_out = 0;
                                            const bool acc = sampler.verify_leviathan(
                                                lg, engine.n_vocab(), s, history, rng, w[idx + 1], nullptr, nullptr, 0,
                                                tok_out, grammar ? grammar->next_bitmask() : nullptr);
                                            next_t = tok_out;
                                            if (grammar) grammar->accept(next_t);
                                            if (acc) {
                                                more = show(next_t);
                                                if (!more) return false;
                                                ++right;
                                            } else {
                                                return false;
                                            }
                                        } else {
                                            next_t = card_picks ? pick_picked_row(j, burst_override) : pick(engine.logits_of(j));
                                            if (next_t == w[idx + 1]) {
                                                more = show(next_t);
                                                if (!more) return false;
                                                ++right;
                                            } else {
                                                return false;
                                            }
                                        }
                                    } else {
                                        next_t = card_picks ? pick_picked_row(j, burst_override) : pick(engine.logits_of(j));
                                    }
                                }
                                return true;
                            }, /*keep_logits=*/grammar != nullptr);
                            t = next_t;
                            engine.burst_keep(right + 1);
                            kept.read(w, right + 1);
                            r.guessed += bt - 1;
                            r.guessed_right += right + (more ? 0 : 1);
                            if (right == bt - 1 && more) {
                                ++sam_streak;
                                // Tile-aligned ramp: 15 -> 31 -> 63
                                const int next_w = bt < 31 ? 31 : 63;
                                aimd_win = std::min(aimd_cap, std::max(aimd_win, next_w));
                            } else if (right >= most) {
                                // Partial RO burst still accepted > most tokens: keep streak alive at modest cap
                                aimd_win = std::max(std::min(15, aimd_cap), std::min(aimd_win, right + 4));
                            } else {
                                sam_streak = 0;
                                aimd_win = std::max(most, aimd_win / 2);
                            }
                            if (!more) break;
                            continue;
                        }
                    }
                    const int sam_min_override = engine.drafts() ? 8 : 6;
                    if (sam_k > 0 && (look > 0 || sam_match >= sam_min_override) &&
                        (sam_match > match || (sam_match == match && sam_k > offered))) {
                        const int take_k = std::min(sam_k, most - 1);
                        std::copy(sam_buf.data(), sam_buf.data() + take_k, w + 1);
                        offered = take_k;
                        match = sam_match;
                    }
                }
                const int repeat_widest = match >= kCopyMatch ? most : std::min(most, kBlockWindow);
                const int widest = match >= kCopyMatch ? most : std::min(most, block_window);   // this round's window
                const int k = std::min(offered, repeat_widest - 1);
                // A repeat that fills the window, from a match of a length that has been right nine times in ten,
                // is taken as it is: the block would mostly say the same, and asking it takes time.  Otherwise the
                // block guesses, each guess from the one before, while a guess more pays (Guesses).
                const bool blocks = engine.drafts() && room && !(k == widest - 1 && policy.lookup_rate(match) >= 0.9);
                const int64_t round_swaps0 = engine.stats().swapped_experts;
                const bool ask = guesses.begin(blocks, policy, engine.guesses_at_once());
                // the round's time, as the policy counts it: a window of `in` tokens wrote n of them
                const auto count = [&](int in, int n, bool fused = false) {
                    const bool warmup = engine.stats().swapped_experts > round_swaps0;
                    return guesses.end(in, n, ms_since(round), engine.took_record(), fused, warmup);
                };
                const bool have_prefetched = ask && prefetched_draft && prefetched_anchor == t &&
                                             prefetched_pos == draft_pos && engine.fused_draft_ready();
                const bool use_prefetched = have_prefetched && guesses.has_ask_ms();
                prefetched_draft = false;
                if (!use_prefetched && engine.fused_draft_ready()) engine.clear_fused_draft();
                strata::spec::DraftPolicy::Pick use = policy.choose(1, k, match);
                const strata::poly::PolyTreeSpec* active_tree = nullptr;
                int dcut_sent = 0;
                const int64_t cold0 = wide.active() ? engine.stats().cpu_experts : 0;   // --partial-window only
                int drafts_called = 0;
                if (ask) {
                    const int max_d = std::min(wide.active() ? std::min(most, wide.cap()) : most, block_window) - 1;
                    int n_d = 0;
                    if (engine.guesses_at_once()) {
                        auto& dctx = strata::poly::dflash2_draw_context();
                        if (use_leviathan && draw_temp_scale > 0.f) {
                            dctx.temperature = s.temperature * draw_temp_scale;
                            dctx.seed = lev_seed;
                            dctx.counter = ((uint64_t) draft_pos << 4) + (draw_round_ctr++ << 3);
                            dctx.valid = false;
                        } else {
                            dctx.clear();
                        }
                    } else {
                        auto& dctx = strata::poly::dflash2_draw_context();
                        if (use_leviathan && stochastic_mtp && mtp_draw_temp_scale > 0.f) {
                            dctx.temperature = s.temperature * mtp_draw_temp_scale;
                            dctx.seed = lev_seed;
                            dctx.counter = ((uint64_t) draft_pos << 4) + (draw_round_ctr++ << 3);
                            dctx.pos = draft_pos;
                            dctx.anchor = t;
                            dctx.n_drafts = 0;
                            dctx.top_k = 16;
                            dctx.valid = false;
                        } else {
                            dctx.clear();
                        }
                    }
                    if (engine.is_dmtp_active() && !use_leviathan && max_d > 0) {
                        // DMTP already applies its own adaptive confidence cut inside Qwen4::guess_block();
                        // skip Guesses::dcut / takes() to eliminate double-cutting.
                        const Clock::time_point asked_at = Clock::now();
                        d[0] = engine.draft(t, 0, &dp[0]);
                        ++drafts_called;
                        const int avail = std::min(max_d, engine.block_drafts());
                        for (int i = 1; i < avail; ++i) {
                            d[i] = engine.block_token(i);
                            dp[i] = engine.block_prob(i);
                        }
                        n_d = avail;
                        (void) asked_at;
                    } else if (use_dcut && max_d > 0) {
                        double ask_ms = 0.0;
                        int avail = 0;
                        if (use_prefetched) {
                            engine.finish_fused_draft();
                            avail = std::min(max_d, engine.block_drafts());
                            for (int i = 0; i < avail; ++i) {
                                d[i] = engine.block_token(i);
                                dp[i] = engine.block_prob(i);
                            }
                        } else {
                            const Clock::time_point asked_at = Clock::now();
                            d[0] = engine.draft(t, 0, &dp[0]);
                            ++drafts_called;
                            ask_ms = ms_since(asked_at);
                            avail = std::min(max_d, engine.block_drafts());
                            for (int i = 1; i < avail; ++i) {
                                d[i] = engine.block_token(i);
                                dp[i] = engine.block_prob(i);
                            }
                        }
                        n_d = guesses.choose_block(dp, avail, ask_ms);
                        dcut_sent = n_d;
                    } else if (use_prefetched) {
                        engine.finish_fused_draft();
                        const int avail = std::min(max_d, engine.block_drafts());
                        for (int i = 0; i < avail && guesses.wants(n_d); ++i) {
                            const float p = engine.block_prob(i);
                            d[n_d] = engine.block_token(i);
                            dp[n_d] = p;
                            if (!guesses.takes(n_d, p, 0.0)) break;
                            ++n_d;
                        }
                    } else if (use_mtp_cum) {
                        // Separate MTP cumulative confidence bins (Basalt c30aefe1) + measured cost-aware rate gate:
                        // extends up to window 8 on high-confidence chains while trimming tail drafts that fail either
                        // the adaptive cumulative threshold or marginal verify cost-rate.
                        for (int32_t from = t; n_d < max_d && guesses.mtp_wants(n_d); from = d[n_d++]) {
                            float p = 0.f;
                            const Clock::time_point asked_at = Clock::now();
                            d[n_d] = engine.draft(from, n_d, &p);
                            dp[n_d] = p;
                            ++drafts_called;
                            if (!guesses.mtp_takes(n_d, p, ms_since(asked_at))) break;
                        }
                    } else {
                        for (int32_t from = t; n_d < max_d && guesses.wants(n_d); from = d[n_d++]) {
                            float p = 0.f;
                            const Clock::time_point asked_at = Clock::now();
                            d[n_d] = engine.draft(from, n_d, &p);
                            dp[n_d] = p;
                            ++drafts_called;
                            if (!guesses.takes(n_d, p, ms_since(asked_at))) break;
                        }
                    }
                    use = policy.choose(1 + n_d, k, match);
                    if (!use_leviathan && s.temperature <= 0.0f && engine.guesses_at_once() &&
                        !(grammar && grammar->active())) {
                        const strata::poly::PolyTreeSpec* bt = engine.block_tree();
                        if (bt && !bt->is_linear && bt->n >= 3 && bt->n <= most &&
                            bt->n - 1 <= engine.block_drafts() && !use.lookup) {
                            // Pillar 1: MoE-Coherent Dynamic Tree D-Cut pruning.
                            // Select the connected best-first subtree K in [2..bt->n] maximizing expected accepted
                            // tokens / (estimated verify latency * (1 + 0.08 * forks)). If optimal K has 0 forks,
                            // collapse to pure linear (unlocking MEGA_GRAPH zero-host-sync).
                            const int tn = (int) bt->n;
                            int32_t bt_tok[8] = {};
                            float bt_prob[8] = {};
                            bt_tok[0] = t;
                            bt_prob[0] = 1.0f;
                            for (int b = 1; b < tn; ++b) {
                                bt_tok[b] = engine.block_token(b - 1);
                                bt_prob[b] = engine.block_prob(b - 1);
                            }
                            bool in_sub[8] = {};
                            in_sub[0] = true;
                            int sel_order[8] = {};
                            sel_order[0] = 0;
                            int nch_sub[8] = {};
                            int forks_at[9] = {};
                            double exp_at[9] = {};
                            exp_at[1] = 1.0;
                            int cur_forks = 0;
                            for (int sz = 2; sz <= tn; ++sz) {
                                int best_b = -1;
                                double best_val = -1.0;
                                for (int b = 1; b < tn; ++b) {
                                    if (in_sub[b]) continue;
                                    const int par = (int) bt->parent[b];
                                    if (par < 0 || !in_sub[par]) continue;
                                    const double cal_p =
                                        std::clamp((double) bt_prob[b] * guesses.depth_cal((int) bt->depth[b] - 1),
                                                   0.0, 0.995);
                                    const double v = (nch_sub[par] > 0) ? (cal_p * 0.85) : cal_p;
                                    if (v > best_val) {
                                        best_val = v;
                                        best_b = b;
                                    }
                                }
                                if (best_b < 0) break;
                                in_sub[best_b] = true;
                                sel_order[sz - 1] = best_b;
                                const int par = (int) bt->parent[best_b];
                                if (nch_sub[par] > 0) ++cur_forks;
                                ++nch_sub[par];
                                const double cal_p =
                                    std::clamp((double) bt_prob[best_b] * guesses.depth_cal((int) bt->depth[best_b] - 1),
                                               0.0, 0.995);
                                exp_at[sz] = exp_at[sz - 1] + cal_p;
                                forks_at[sz] = cur_forks;
                            }
                            int best_k = 1;
                            double best_rate = 1.0 / std::max(1e-6, guesses.estimate_window_ms(1));
                            for (int sz = 2; sz <= tn; ++sz) {
                                if (exp_at[sz] <= 0.0) break;
                                const double cost =
                                    guesses.estimate_window_ms(sz) * (1.0 + 0.08 * (double) forks_at[sz]);
                                const double rate = exp_at[sz] / std::max(1e-6, cost);
                                if (rate > best_rate) {
                                    best_rate = rate;
                                    best_k = sz;
                                }
                            }
                            if (best_k >= 2) {
                                int map_old_to_new[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
                                int8_t r_par[8] = {};
                                int32_t r_tok[8] = {};
                                float r_prob[8] = {};
                                for (int idx = 0; idx < best_k; ++idx) {
                                    const int ob = sel_order[idx];
                                    map_old_to_new[ob] = idx;
                                    r_tok[idx] = bt_tok[ob];
                                    r_prob[idx] = bt_prob[ob];
                                    r_par[idx] = (idx == 0) ? (int8_t) -1 : (int8_t) map_old_to_new[(int) bt->parent[ob]];
                                }
                                strata::poly::rebuild_poly_tree_dfs(best_k, r_par, r_tok, r_prob, pruned_tree, d, dp);
                                use.lookup = false;
                                use.t = (int) pruned_tree.n;
                                if (!pruned_tree.is_linear) {
                                    active_tree = &pruned_tree;
                                    dcut_sent = 0;
                                } else {
                                    active_tree = nullptr;
                                    dcut_sent = use.t - 1;
                                }
                            }
                        }
                    }
                    // Pillar 2 (Omni-Tree v2): Hybrid Multi-Branch SAM1 + SAM2 + Neural Verification (100% lossless).
                    // When ContextSuffixAutomaton has a strong match (sam_match >= 3) alongside a neural draft:
                    // - If SAM1 agrees with the neural prefix and extends further, extend the linear chain for free.
                    // - If SAM1 diverges from the neural chain, graft SAM1 (and optional distinct SAM2) into a single
                    //   B<=8 Omni-Tree so ONE lossless target pass verifies up to 3 competing hypotheses.
                    // When MEGA_GRAPH / full graphs are active, tree_verify runs uncaptured and disables MEGA_GRAPH,
                    // so require a strong sam_match >= 5 before grafting a tree; partial-VRAM cards benefit from >= 3.
                    const int min_graft_match = engine.can_fuse_draft() ? 5 : 3;
                    if (omni_tree_on && (all_cached_now || cache_frac_now >= 0.22f) && most > 1 && !use_leviathan &&
                        s.temperature <= 0.0f && !use.lookup && !(grammar && grammar->active()) && active_tree == nullptr &&
                        sam_match >= min_graft_match && sam_k >= 2 && use.t >= 2) {
                        const int n_neu = use.t - 1;
                        int div = 0;
                        while (div < n_neu && div < sam_k && d[div] == sam_buf[(size_t) div]) ++div;
                        if (div == n_neu && sam_k > n_neu && use.t < most) {
                            const int ext = std::min(most - 1, sam_k);
                            for (int i = n_neu; i < ext; ++i) d[i] = sam_buf[(size_t) i];
                            use.t = ext + 1;
                        } else if (div < n_neu && div < sam_k && most >= 4 && engine.can_tree_verify(std::min(8, most))) {
                            const int cap = std::min(8, most);
                            const int rem_slots = cap - 1 - div;
                            if (rem_slots >= 2) {
                                // Check if distinct 2nd historical continuation (SAM2) can also be grafted at root (div==0)
                                const bool can_sam2 = (div == 0 && sam2_match >= 3 && sam2_k >= 2 && rem_slots >= 5 &&
                                                       sam2_buf[0] != d[0] && sam2_buf[0] != sam_buf[0]);
                                const int take_sam2 = can_sam2 ? std::min(2, sam2_k) : 0;
                                const int rem_for_2 = rem_slots - take_sam2;
                                // Give SAM1 branch 2..4 slots (more when match length is longer), rest to neural branch
                                const int want_sam = std::min({sam_k - div, sam_match >= 5 ? 4 : 3, rem_for_2 - 1});
                                const int take_neu = std::min(n_neu - div, rem_for_2 - want_sam);
                                const int take_sam = std::min(sam_k - div, rem_for_2 - take_neu);
                                if (take_neu >= 1 && take_sam >= 1) {
                                    int8_t r_par[8] = {};
                                    int32_t r_tok[8] = {};
                                    float r_prob[8] = {};
                                    int cnt = 0;
                                    r_par[cnt] = -1; r_tok[cnt] = t; r_prob[cnt] = 1.0f; ++cnt;
                                    for (int i = 0; i < div; ++i) {
                                        r_par[cnt] = (int8_t) (cnt - 1);
                                        r_tok[cnt] = d[i];
                                        r_prob[cnt] = 0.99f;
                                        ++cnt;
                                    }
                                    const int fork_node = cnt - 1;
                                    int prev_n = fork_node;
                                    for (int i = 0; i < take_neu; ++i) {
                                        r_par[cnt] = (int8_t) prev_n;
                                        r_tok[cnt] = d[div + i];
                                        r_prob[cnt] = 0.70f - 0.05f * (float) i;
                                        prev_n = cnt++;
                                    }
                                    int prev_s = fork_node;
                                    for (int i = 0; i < take_sam; ++i) {
                                        r_par[cnt] = (int8_t) prev_s;
                                        r_tok[cnt] = sam_buf[(size_t) (div + i)];
                                        r_prob[cnt] = (sam_match >= 5 ? 0.85f : 0.65f) - 0.04f * (float) i;
                                        prev_s = cnt++;
                                    }
                                    int prev_s2 = fork_node;
                                    for (int i = 0; i < take_sam2; ++i) {
                                        r_par[cnt] = (int8_t) prev_s2;
                                        r_tok[cnt] = sam2_buf[i];
                                        r_prob[cnt] = 0.55f - 0.05f * (float) i;
                                        prev_s2 = cnt++;
                                    }
                                    strata::poly::rebuild_poly_tree_dfs(cnt, r_par, r_tok, r_prob, omni_tree, d, dp);
                                    if (!omni_tree.is_linear && engine.can_tree_verify((int) omni_tree.n)) {
                                        active_tree = &omni_tree;
                                        use.t = (int) omni_tree.n;
                                        dcut_sent = 0;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    strata::poly::dflash2_draw_context().clear();
                }
                if (use.t > 1) {
                    w[0] = t;
                    if (!use.lookup) std::copy(d, d + use.t - 1, w + 1);
                    if (grammar && grammar->active()) {
                        use.t = 1 + grammar->prune_drafts(w + 1, use.t - 1);
                    }
                }
                if (use.t == 1) {
                    engine.clear_fused_draft();
                    if (card_picks) engine.eval_picks(grammar != nullptr);
                    engine.eval(&t, 1, true);
                    kept.read(&t, 1);
                    t = card_picks ? pick_picked_eval() : pick(engine.logits());
                    policy.observe(false, 1, 0, 0, count(1, 1));
                    if (lookup_aimd) aimd_win = most;
                    if (wide.active()) wide.saw(false, 1, 0, 0, 0.0, 1);
                    continue;
                }
                // Tier 2 (Zero-Cost DFlash2 + SAM-Tail -> M<=15) & Tier 3 (2-Block Chained DFlash2 -> M<=15):
                // When Block 1 produced a full confident block (use.t == most == 8, greedy T=0, linear),
                // extend up to M=15 and verify in ONE zero-replay RO burst_window() (captured CUDA Graph on full-VRAM,
                // 1-pass bit-plane LM head + cold-expert amortization on 8 GB offload). 100% lossless T=0!
                if (chain_cascade_on && ask && !use.lookup && active_tree == nullptr && !use_leviathan &&
                    s.temperature <= 0.0f && card_picks && use.t == most && most >= 8 && engine.can_burst_window() &&
                    engine.max_burst_window() >= 15) {
                    const int64_t ctx_room = engine.max_context() - draft_pos;
                    const int64_t tok_room = std::max<int64_t>(most, (max_new - r.produced) + 1);
                    const int ext_cap = (int) std::min<int64_t>({15, ctx_room, tok_room});
                    if (ext_cap > most) {
                        const int n_blk1 = use.t - 1;
                        int ext_total = n_blk1;
                        bool did_chain = false;
                        // Tier 2: zero-cost SAM tail continuation right after Block 1's neural drafts [d[0..6]]
                        if (omni_tree_on && (all_cached_now || cache_frac_now >= 0.22f)) {
                            int32_t tail_buf[8] = {};
                            int tail_match = 0;
                            const int tail_k = sam.propose_after(d, n_blk1, ext_cap - 1 - n_blk1, tail_buf, &tail_match);
                            if (tail_match >= 4 && tail_k >= 2) {
                                for (int i = 0; i < tail_k; ++i) {
                                    d[n_blk1 + i] = tail_buf[i];
                                    dp[n_blk1 + i] = 0.92f;
                                }
                                ext_total = n_blk1 + tail_k;
                            }
                        }
                        // Tier 3: 2-Block Self-Speculative Chained DFlash2 (B=8 -> B=15, 70 KB spec_kv scratch).
                        // Require >=22% VRAM expert cache on offload GPUs so heavy RAM-offload quants (e.g., Q4_K_XL
                        // on 8 GB VRAM) do not pay extra cold-expert CPU misses on rejected Block-2 tokens.
                        if (ext_total < ext_cap - 2 && engine.can_draft_extend() && n_blk1 == 7 && ext_cap >= 11 &&
                            (all_cached_now || cache_frac_now >= 0.22f || chain_thresh_env >= 0.0f)) {
                            float prod_p = 1.0f;
                            float sum_p = 0.0f;
                            for (int i = 0; i < n_blk1; ++i) {
                                prod_p *= std::clamp(dp[i], 0.0f, 1.0f);
                                sum_p += dp[i];
                            }
                            const float avg_p = sum_p / (float) n_blk1;
#if defined(STRATA_GPU_METAL)
                            const bool conf_ok = (prod_p >= chain_prod_thresh) ||
                                                 (!all_cached_now && cache_frac_now >= 0.35f && avg_p >= 0.78f && dp[n_blk1 - 1] >= 0.55f) ||
                                                 (all_cached_now && avg_p >= 0.88f && dp[n_blk1 - 1] >= 0.75f);
#else
                            const bool conf_ok = (prod_p >= chain_prod_thresh) ||
                                                 (!all_cached_now && cache_frac_now >= 0.35f && avg_p >= 0.72f && dp[n_blk1 - 1] >= 0.45f) ||
                                                 (all_cached_now && avg_p >= 0.80f && dp[n_blk1 - 1] >= 0.65f);
#endif
                            if (conf_ok) {
                                int32_t d2[8] = {};
                                float dp2[8] = {};
                                const Clock::time_point ct0 = Clock::now();
                                const int got2 = engine.draft_extend(d[n_blk1 - 1], n_blk1, d2, dp2);
                                const double cms = ms_since(ct0);
                                if (got2 > 0) {
                                    ema_chain_draft_ms = 0.85 * ema_chain_draft_ms + 0.15 * cms;
                                    const int avail2 = std::min(got2, ext_cap - 1 - n_blk1);
                                    // Pick optimal quantized M in {most, 12, 15} (<=2 CUDA Graph sizes -> zero capture thrash!)
                                    // Evaluate using dp2[] before writing d[]/dp[] so a rejected Block 2 preserves any Tier 2 SAM-tail.
                                    double p_reach = 1.0;
                                    double e_acc = 1.0;
                                    for (int i = 0; i < n_blk1; ++i) {
                                        p_reach *= std::clamp((double) dp[i], 0.0, 0.995);
                                        e_acc += p_reach;
                                    }
                                    int best_m = most;
                                    double best_rate = e_acc / std::max(0.5, ema_win8_ms);
                                    const int max_m = 1 + n_blk1 + avail2;
                                    for (int j = 0; j < avail2; ++j) {
                                        const int m_cand = most + 1 + j;
                                        p_reach *= std::clamp((double) dp2[j] * ema_blk2_cal, 0.0, 0.995);
                                        e_acc += p_reach;
                                        if (m_cand != 12 && m_cand != max_m) continue;
                                        const double frac = (double) (m_cand - most) / 7.0;
                                        const double est_ms = ema_win8_ms + frac * std::max(0.5, ema_burst15_ms - ema_win8_ms);
                                        const double rate = e_acc / std::max(0.5, est_ms);
                                        if (rate > best_rate) {
                                            best_rate = rate;
                                            best_m = m_cand;
                                        }
                                    }
                                    if (best_m > most) {
                                        const int take2 = std::min(avail2, best_m - 1 - n_blk1);
                                        for (int i = 0; i < take2; ++i) {
                                            d[n_blk1 + i] = d2[i];
                                            dp[n_blk1 + i] = dp2[i];
                                        }
                                        ext_total = best_m - 1;
                                        did_chain = true;
                                    }
                                }
                            }
                        }
                        if (ext_total > n_blk1) {
                            const int bt = 1 + ext_total;
                            w[0] = t;
                            std::copy(d, d + ext_total, w + 1);
                            prefetched_draft = false;
                            engine.clear_fused_draft();
                            strata::poly::dflash2_draw_context().clear();
                            int right = 0;
                            bool more = true;
                            int32_t next_t = t;
                            bool burst_override = false;
                            engine.burst_window(w, bt, card_picks, [&](int off, int m) -> bool {
                                for (int j = 0; j < m; ++j) {
                                    const int idx = off + j;
                                    if (idx < bt - 1) {
                                        next_t = pick_picked_row(j, burst_override);
                                        if (next_t == w[idx + 1]) {
                                            more = show(next_t, /*flush=*/false);
                                            if (!more) return false;
                                            ++right;
                                        } else {
                                            return false;
                                        }
                                    } else {
                                        next_t = pick_picked_row(j, burst_override);
                                    }
                                }
                                return true;
                            }, /*keep_logits=*/grammar != nullptr);
                            t = next_t;
                            engine.burst_keep(right + 1);
                            kept.read(w, right + 1);
                            flush_tokens();
                            const double rms = ms_since(round);
                            if (!engine.took_record()) {
                                const double frac = std::max(0.2, (double) (bt - most) / 7.0);
                                const double implied15 = ema_win8_ms + (rms - ema_win8_ms) / frac;
                                if (implied15 > 0.5 && implied15 < 500.0)
                                    ema_burst15_ms = 0.85 * ema_burst15_ms + 0.15 * implied15;
                                if (did_chain) {
                                    const double round_tps = (double) (right + 1) * 1000.0 / std::max(0.5, rms);
                                    ema_chain_tps = chain_rounds == 0 ? round_tps : (0.85 * ema_chain_tps + 0.15 * round_tps);
                                    ++chain_rounds;
                                    if (right >= n_blk1) {
                                        const int b2_acc = right - n_blk1;
                                        const double obs_cal = (double) (b2_acc + 1) / (double) (bt - most + 1);
                                        ema_blk2_cal = std::clamp(0.85 * ema_blk2_cal + 0.15 * (0.55 + 0.55 * obs_cal), 0.50, 0.98);
                                    }
                                    if (chain_thresh_env < 0.0f && chain_rounds >= 4 && ema_win8_tps > 0.0) {
                                        if (ema_chain_tps < ema_win8_tps * 0.96)
                                            chain_prod_thresh = std::min(0.85f, chain_prod_thresh + 0.04f);
                                        else if (ema_chain_tps > ema_win8_tps * 1.06)
                                            chain_prod_thresh = std::max(all_cached_now ? 0.03f : 0.06f, chain_prod_thresh - 0.02f);
                                    }
                                }
                            }
                            r.guessed += bt - 1;
                            r.guessed_right += right + (more ? 0 : 1);
                            if (use_dcut && dcut_sent > 0) guesses.observe_block(n_blk1, std::min(right, n_blk1));
                            if (!more) break;
                            continue;
                        }
                    }
                }
                if (card_picks) {
                    engine.eval_picks(grammar != nullptr);
                    const bool can_fuse_grammar = !grammar || grammar->can_fuse_window(w, use.t);
                    if (can_fuse_grammar && engine.can_fuse_draft() && active_tree == nullptr && !use.lookup && match < 6 &&
                        engine.pos() + use.t + engine.draft_block_cap() <= engine.max_context() &&
                        r.produced + use.t < max_new)
                        engine.fuse_draft_next();
                }
                bool fell_back_to_eval = false;
                while (true) {
                    try {
                        engine.window(w, use.t, active_tree);
                        break;
                    } catch (const std::exception& e) {
                        const std::string msg = e.what();
                        const bool is_oom = msg.find("out of memory") != std::string::npos ||
                                            msg.find("Out of memory") != std::string::npos ||
                                            msg.find("no VRAM") != std::string::npos;
                        if (!engine.has_own_blocks() || !is_oom || use.t <= 1) throw;
                        active_tree = nullptr;
                        --use.t;
                        most = std::min(most, use.t);
                        if (!burst_allowed) {
                            aimd_cap = std::min(aimd_cap, most);
                            aimd_win = std::min(aimd_win, most);
                        }
                        std::fprintf(stderr,
                                     "strata-poly: not enough VRAM left for a %d-token verify window: "
                                     "windows are %d tokens at most from here\n",
                                     use.t + 1, use.t);
                        if (use.t == 1) {
                            engine.clear_fused_draft();
                            if (card_picks) engine.eval_picks(grammar != nullptr);
                            engine.eval(&t, 1, true);
                            kept.read(&t, 1);
                            t = card_picks ? pick_picked_eval() : pick(engine.logits());
                            policy.observe(false, 1, 0, 0, count(1, 1));
                            fell_back_to_eval = true;
                            break;
                        }
                        if (card_picks) engine.eval_picks(grammar != nullptr);
                    }
                }
                if (fell_back_to_eval) continue;
                // logits_of(i) is what follows w[i].  A guess that is what was picked has been through the model
                // already; the token an answer ends with is shown and never fed, as without guesses.
                int right = 0;
                bool more = true;
                if (use_leviathan) {
                    const auto& dctx = strata::poly::dflash2_draw_context();
                    const bool have_df2_q = !use.lookup && dctx.valid &&
                                            dctx.pos == draft_pos && dctx.anchor == w[0] && dctx.n_drafts >= use.t - 1;
                    bool accepted_all = true;
                    for (int j = 0; j < use.t - 1; ++j) {
                        const int32_t draft_tok = w[j + 1];
                        const float* lg = engine.logits_of(j);
                        picked_from = lg;
                        const int32_t* q_ids = have_df2_q ? (dctx.q_ids + j * dctx.top_k) : nullptr;
                        const float* q_p = have_df2_q ? (dctx.q_p + j * dctx.top_k) : nullptr;
                        const int q_n = have_df2_q ? dctx.top_k : 0;
                        const int32_t* gmask = grammar ? grammar->next_bitmask() : nullptr;
                        int32_t tok_out = 0;
                        const bool acc = sampler.verify_leviathan(lg, engine.n_vocab(), s, history, rng, draft_tok,
                                                                  q_ids, q_p, q_n, tok_out, gmask);
                        t = tok_out;
                        if (grammar) grammar->accept(t);
                        if (acc) {
                            more = show(t, /*flush=*/false);
                            if (!more) {
                                accepted_all = false;
                                break;
                            }
                            ++right;
                        } else {
                            accepted_all = false;
                            break;
                        }
                    }
                    if (accepted_all) t = pick(engine.logits_of(right));
                } else if (active_tree != nullptr) {
                    strata::poly::PolyCommitPath cpath{};
                    cpath.idx[0] = 0;
                    int cur = 0;
                    int n_acc = 1;
                    int32_t acc_toks[8] = {};
                    acc_toks[0] = w[0];
                    bool any_override = false;
                    t = card_picks ? pick_picked_row(0, any_override) : pick(engine.logits_of(0));
                    while (more) {
                        int matched = -1;
                        for (int b = cur + 1; b < use.t; ++b) {
                            if ((int) active_tree->parent[b] == cur && w[b] == t) {
                                matched = b;
                                break;
                            }
                        }
                        if (matched < 0) break;
                        more = show(t);
                        if (!more) break;
                        cpath.idx[n_acc] = (int8_t) matched;
                        acc_toks[n_acc] = w[matched];
                        ++n_acc;
                        cur = matched;
                        t = card_picks ? pick_picked_row(cur, any_override) : pick(engine.logits_of(cur));
                    }
                    right = n_acc - 1;
                    engine.keep(n_acc, &cpath);
                    kept.read(acc_toks, n_acc);
                } else {
                    bool any_override = false;
                    t = card_picks ? pick_picked_row(0, any_override) : pick(engine.logits_of(0));
                    while (right < use.t - 1 && t == w[right + 1] && (more = show(t, /*flush=*/false)))
                        t = card_picks ? pick_picked_row(++right, any_override) : pick(engine.logits_of(++right));
                    engine.keep(right + 1);
                    if (any_override) engine.clear_fused_draft();
                    kept.read(w, right + 1);
                }
                if (use_leviathan) {
                    engine.keep(right + 1);
                    kept.read(w, right + 1);
                }
                flush_tokens();
                r.guessed += use.t - 1;
                r.guessed_right += right + (more ? 0 : 1);
                if (use_dcut && !use.lookup && dcut_sent > 0) guesses.observe_block(use.t - 1, right);
                if (use_mtp_cum && !use.lookup && ask) guesses.observe_mtp(use.t - 1, right);
                const double win_round_ms = ms_since(round);
                const bool win_recorded = engine.took_record();
                if (!win_recorded && !use.lookup && use.t == most && most >= 8) {
                    ema_win8_ms = 0.85 * ema_win8_ms + 0.15 * win_round_ms;
                    const double rtps = (double) (right + 1) * 1000.0 / std::max(0.5, win_round_ms);
                    ema_win8_tps = ema_win8_tps <= 0.0 ? rtps : (0.85 * ema_win8_tps + 0.15 * rtps);
                }
                const bool win_warmup = engine.stats().swapped_experts > round_swaps0;
                policy.observe(use.lookup, use.t, right, match,
                               guesses.end(use.t, right + 1, win_round_ms, win_recorded, engine.fused_draft_ready(),
                                           win_warmup));
                if (omni_tree_on && most > 1 && aimd_cap > most) {
                    if (sam_match >= 6 && right >= most - 1 && more) {
                        ++sam_streak;
                        aimd_win = (aimd_win <= most)
                                       ? std::min(15, aimd_cap)
                                       : std::min(aimd_cap, aimd_win < 31 ? 31 : 63);
                    } else if (sam_match >= 6 && right < most - 1) {
                        sam_streak = 0;
                        aimd_win = std::max(most, aimd_win / 2);
                    } else if (sam_match < 6) {
                        sam_streak = 0;
                    }
                }
                if (lookup_aimd && look && aimd_cap > most) {
                    if (use.lookup && use.t == most && right == use.t - 1 && more) {
                        aimd_win = std::min(aimd_cap, aimd_win < 32 ? aimd_win * 2 : aimd_win + 16);
                    } else if (use.lookup && right < use.t - 1) {
                        aimd_win = std::max(most, aimd_win / 2);
                    } else if (!use.lookup && !(omni_tree_on && sam_match >= 6)) {
                        aimd_win = most;
                    }
                }
                if (more && wide.active())   // an answer's last window is cut by its end, not by a wrong guess
                    wide.saw(use.lookup, use.t, use.lookup ? 0 : use.t - 1, right,
                             (double) (engine.stats().cpu_experts - cold0), drafts_called + use.t);
                if (!more) {
                    engine.clear_fused_draft();
                    break;
                }
                if (engine.fused_draft_ready()) {
                    prefetched_draft = true;
                    prefetched_anchor = t;
                    prefetched_pos = engine.pos();
                }
            }
        }
        flush_decode_window(true);
        r.decode_ms = ms_since(t0);
        return r;
    }
};

// GEN <max_new> [key=value ...] <id,id,...>, or GENI with the file of the prompt's pictures ahead of the ids and
// the key image_pad, the token whose runs in the ids are the pictures' places.  turn_at is the place in the ids
// where the prompt's last turn begins (the server knows the template's turn tokens): a checkpoint goes there.
bool parse_img_keys(const char* v, std::vector<uint64_t>& out) {
    out.clear();
    if (!v || !*v) return false;
    const char* s = v;
    while (*s != '\0') {
        char* end = nullptr;
        const unsigned long long val = std::strtoull(s, &end, 16);
        if (end == s) return false;
        out.push_back((uint64_t) val);
        s = end;
        if (*s == ',') {
            ++s;
            if (*s == '\0') return false;
        } else if (*s != '\0') {
            return false;
        }
    }
    return !out.empty();
}

bool parse_extra_marks(const char* v, std::vector<int64_t>& out) {
    out.clear();
    if (!v || !*v) return false;
    const char* s = v;
    while (*s != '\0') {
        if (out.size() >= 4) return false;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        errno = 0;
        const long long val = std::strtoll(s, &end, 10);
        if (errno != 0 || end == s || val <= 0) return false;
        out.push_back((int64_t) val);
        s = end;
        if (*s == ',') {
            ++s;
            if (*s == '\0') return false;
        } else if (*s != '\0') {
            return false;
        }
    }
    return !out.empty();
}

bool parse_gen(const std::string& line, long long& max_new, Sampling& s, int32_t& pad, int64_t& turn_at,
               int64_t& prefix_at, std::string& pictures, std::vector<int32_t>& ids, bool& prefill_only,
               bool& ephemeral, std::vector<uint64_t>& img_keys, int& req_cvec, std::vector<int64_t>& extra_marks,
               GenGrammarReq& gram, const std::vector<int32_t>* bin_ids = nullptr) {
    req_cvec = 1;   // a loaded control vector is on unless a request says cvec=0
    const bool geni = line.rfind("GENI ", 0) == 0;
    prefill_only = false;
    ephemeral = false;
    img_keys.clear();
    extra_marks.clear();
    s.logit_bias.clear();
    gram = GenGrammarReq{};
    char* p = nullptr;
    max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &p, 10);
    pad = -1;
    turn_at = -1;
    prefix_at = -1;
    for (;;) {   // key=value tokens, then the file and the ids
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = const_cast<char*>(start);
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "temperature") s.temperature = std::strtof(v, nullptr);
        else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
        else if (key == "top_k") s.top_k = std::atoi(v);
        else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
        else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
        else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (key == "image_pad") pad = (int32_t) std::atoi(v);
        else if (key == "turn_at") turn_at = std::strtoll(v, nullptr, 10);
        else if (key == "prefix_at") {
            char* end = nullptr;
            const long long pos = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || pos < 0) return false;
            prefix_at = pos;
        }
        else if (key == "extra_marks") {
            if (!extra_marks.empty() || !parse_extra_marks(v, extra_marks)) return false;
        }
        else if (key == "prefill") prefill_only = std::atoi(v) != 0;
        else if (key == "ephemeral") ephemeral = std::atoi(v) != 0;
        else if (key == "cvec") req_cvec = std::atoi(v) != 0 ? 1 : 0;
        else if (key == "img_keys") {
            if (!parse_img_keys(v, img_keys)) img_keys.clear();
        } else if (key == "logit_bias") {
            if (!parse_logit_bias(v, s.logit_bias)) return false;
        } else if (key == "grammar") {
            if (*v == '\0') return false;
            gram.gid = v;
        } else if (key == "gtrig") {
            if (!parse_gtrig(v, gram.trig.open_id, gram.trig.end_id)) return false;
        } else if (key == "gban") {
            if (!parse_ids(v, gram.trig.ban_while_thinking)) return false;
        } else if (key == "gtool") {
            if (!parse_gtool(v, gram.trig.tool_open_id, gram.trig.tool_close_id)) return false;
        } else if (key == "greplay") {
            if (!std::isdigit((unsigned char) *v)) return false;
            errno = 0;
            char* end = nullptr;
            const long long rv = std::strtoll(v, &end, 10);
            if (errno == ERANGE || end == v || *end != '\0' || rv < 0) return false;
            gram.replay_tokens = rv;
        }
        // other keys belong to the other engine and are skipped
    }
    if (ephemeral && !prefill_only) return false;
    if (prefill_only ? (max_new != 0 || geni) : max_new < 1) return false;
    pictures.clear();
    if (bin_ids && !bin_ids->empty()) {
        while (*p == ' ') ++p;
        if (geni) {
            const char* end = p;
            while (*end != '\0' && *end != ' ') ++end;
            if (end == p || pad < 0) return false;
            pictures.assign(p, (size_t) (end - p));
            p = const_cast<char*>(end);
            while (*p == ' ') ++p;
        }
        if (*p != '\0') return false;
        ids = *bin_ids;
        return !ids.empty();
    }
    if (geni) {
        const char* end = std::strchr(p, ' ');
        if (!end || end == p || pad < 0) return false;
        pictures.assign(p, (size_t) (end - p));
        p = const_cast<char*>(end);
    }
    return parse_ids(p, ids);
}

// A batch slot (--batch): a request that goes on in a sequence of its own, slot b in sequence b + 1, written with
// the others a token each at a time (Engine::step()).  Its prompt is read in sequence 0, which the conversation
// cache knows, and copied over.
struct Slot {
    bool active = false, stop = false;
    int32_t next = 0;               // picked and not fed yet
    long long produced = 0, max_new = 0;
    long long drafts_off = 0, drafts_acc = 0;
    Sampling s;
    std::mt19937_64 rng{std::random_device{}()};
    std::vector<int32_t> held;      // what its sequence has read: the prompt and the tokens fed since
    std::vector<float> first;       // a prompt read ahead (BCO), all of it: the logits its first token is picked from
    int64_t yielded_unread = 0;     // original unread length before BYIELD preemption (preserves prefill bias gate)
    uint64_t origin_lineage = 0;    // non-zero only when copied from seq 0 via copy_seq (never BCO)
    int64_t origin_prompt = -1;     // pre-batch prompt boundary when copied from seq 0
    bool incomplete_prefill = false; // true when yielded mid-prefill before completion
    std::unique_ptr<PolyGrammarState> grammar;
    std::array<int32_t, strata::poly::DFlash2Drafter::kMaxDrafts> df2_draft{};
    std::array<float, strata::poly::DFlash2Drafter::kMaxDrafts> df2_prob{};
    int df2_draft_n = 0;
    Clock::time_point t0;
    int64_t prompt_tokens = 0, reused = 0, prompt_read = 0;
    double prompt_ms = 0.0;
    strata::poly::Stats trace_start_st{};
};

// What a session file is bound to: this engine version, the model's files (each one's size, first and last MiB,
// read from where the engine has them mapped) and what decides the bytes of a row and of a state.  A change in
// the middle of a model file that keeps its size is not seen.
uint64_t session_binds(const Engine& engine) {
    strata::core::SessionIdentityBuilder b(0x504f4c5953455353ull);
    b.str("engine", STRATA_VERSION);
    for (const auto& [data, size] : engine.model_views()) {
        const size_t edge = std::min<size_t>(size, 1u << 20);
        b.u64("size", size);
        b.bytes("head", data, edge);
        b.bytes("tail", data + (size - edge), edge);
    }
    b.i64("kv", engine.kv_format());
    b.u64("row", engine.row_bytes());
    b.u64("state", engine.state_bytes());
    if (const std::string tag = engine.row_format_tag(); !tag.empty())
        b.str("row_fmt", tag);
    if (engine.checkpoint_packed())
        b.str("ckpt_dtype", strata::poly::checkpoint_dtype_name(engine.checkpoint_dtype()));
    return b.digest();
}

// A session file's name as the server sends it and a command line gives it: UTF-8.
std::filesystem::path session_path(const std::string& name) {
    std::u8string utf8(name.size(), u8'\0');
    std::memcpy(utf8.data(), name.data(), name.size());
    return std::filesystem::path(utf8);
}

std::string path_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool stat_pin_file(const std::filesystem::path& p, uint64_t& size_out, int64_t& mtime_out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) return false;
    const uintmax_t sz = fs::file_size(p, ec);
    if (ec || sz == 0) return false;
    const auto wt = fs::last_write_time(p, ec);
    if (ec) return false;
    size_out = (uint64_t) sz;
    mtime_out = (int64_t) wt.time_since_epoch().count();
    return true;
}

// Whether a file of `total` bytes starts as this engine's session files do: the magic and the binding, read with
// get().  Returns what is wrong with it, or nothing.
template<class Get>
std::string session_starts(uint64_t total, uint64_t binds, Get&& get) {
    char magic[sizeof kSessionMagic];
    uint64_t bound = 0;
    if (total < kSessionFrame || !get(magic, sizeof magic) || std::memcmp(magic, kSessionMagic, sizeof magic) != 0)
        return "not a strata-poly session file";
    if (!get(&bound, 8) || bound != binds)
        return "the file was saved with another model, engine version, --kv or --basinkv";
    return {};
}

bool is_valid_pin_name(const std::string& name) {
    if (name.empty() || name.size() > 64 || name == "." || name == "..") return false;
    return std::all_of(name.begin(), name.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '-' || c == '_' || c == '.';
    });
}

// --pinned-session FILE before the first request, PIN <path>, and named PIN_LOAD <name> <path> / --pin-dir:
// pins a saved session beside the conversation cache.  Returns what is wrong with the file, or nothing.
std::string pin_session_named(Session& ss, const std::string& slot_name, bool resident, const std::string& file_name,
                              bool& io) {
    namespace fs = std::filesystem;
    using Restored = Conversations<Engine>::Restored;
    const Clock::time_point t0 = Clock::now();
    io = false;
    const auto no = [&](const std::string& why) {
        ss.kept.unpin_named(slot_name);
        return why;
    };
    std::error_code ec;
    const fs::path path = session_path(file_name);
    const uint64_t total = fs::file_size(path, ec);
    io = true;
    if (ec) return no("the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return no("the file cannot be opened");
    io = false;
    strata::core::SessionHasher hash;
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        return true;
    };
    if (const std::string why = session_starts(total, session_binds(ss.engine), get); !why.empty()) return no(why);
    const Restored r =
        ss.kept.pin_named(slot_name, resident, total - kSessionFrame, ss.engine.max_context(), kSessionPiece, get);
    if (r == Restored::other) return no("the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return no("no memory for it");
    uint64_t want = 0;
    if (r == Restored::ok) in.read((char*) &want, 8);
    if (r != Restored::ok || in.gcount() != 8 || want != hash.digest()) return no("the file is damaged");
    uint64_t disk_size = 0;
    int64_t disk_mtime = 0;
    const bool st_ok = stat_pin_file(path, disk_size, disk_mtime) && disk_size == total;
    ss.kept.set_pinned_disk_path(slot_name, path_utf8(path), disk_size, disk_mtime, st_ok);
    const long long tok = ss.kept.pinned_tokens(slot_name);
    const size_t bytes = ss.kept.pinned_bytes(slot_name);
    std::fprintf(stderr, "strata-poly: pinned session%s%s: %lld tokens, %zu MiB (%s) beside the conversation cache, "
                         "read in %.0f ms; a prompt that starts with them goes on from there\n",
                 slot_name.empty() ? "" : " ", slot_name.c_str(), tok, bytes >> 20,
                 resident ? "ram" : "spill", ms_since(t0));
    return {};
}

std::string pin_session(Session& ss, const std::string& name, bool& io) {
    return pin_session_named(ss, "", true, name, io);
}

bool save_pin_file(Session& ss, const std::filesystem::path& path,
                   strata::core::SessionError& kind, std::string& why) {
    namespace fs = std::filesystem;
    using strata::core::SessionError;
    const uint64_t body = ss.kept.save_bytes();
    if (body == 0 || ss.engine.pos() != (int64_t) ss.kept.seq().size()) {
        kind = SessionError::invalid;
        why = "pinned slot has no active conversation to save";
        return false;
    }
    const uint64_t total = kSessionFrame + body;
    std::error_code ec;
    const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
    fs::create_directories(dir, ec);
    const fs::space_info room = fs::space(dir, ec);
    if (ec) {
        kind = SessionError::io;
        why = "the folder of the file: " + ec.message();
        return false;
    }
    if (room.available < total + (kSessionFreeMib << 20)) {
        kind = SessionError::storage;
        why = "the file takes " + std::to_string(total >> 20) + " MiB and has to leave " +
              std::to_string(kSessionFreeMib) + " MiB free; the disk has " +
              std::to_string(room.available >> 20) + " MiB";
        return false;
    }
    const uint64_t binds = session_binds(ss.engine);
    strata::core::SessionHasher hash;
    fs::path part = path;
    part += ".part";
    std::ofstream out(part, std::ios::binary | std::ios::trunc);
    fs::permissions(part, fs::perms::owner_read | fs::perms::owner_write, ec);
    const auto put = [&](const void* p, size_t n) {
        out.write((const char*) p, (std::streamsize) n);
        hash.update(p, n);
        return out.good();
    };
    bool ok = out.is_open() && put(kSessionMagic, sizeof kSessionMagic) && put(&binds, 8), no_memory = false;
    try {
        if (ok && !ss.kept.save(kSessionPiece, put)) ok = false, no_memory = out.good();
    } catch (const std::exception& e) {
        if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
        if (ss.engine.basinkv_paged() &&
            (dynamic_cast<const strata::poly::KvFull*>(&e) != nullptr ||
             dynamic_cast<const strata::poly::BasinKvPoolExhausted*>(&e) != nullptr ||
             dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e) != nullptr)) {
            out.close();
            fs::remove(part, ec);
            throw;
        }
        ok = false;
        why = e.what();
    }
    const uint64_t h = hash.digest();
    if (ok) out.write((const char*) &h, 8);
    out.close();
    ok = ok && !out.fail();
    if (ok) {
        fs::rename(part, path, ec);
        if (ec) ok = false, why = ec.message();
    }
    if (!ok) {
        fs::remove(part, ec);
        if (no_memory) {
            kind = SessionError::memory;
            why = "no memory to move the pinned rows";
        } else {
            const fs::space_info left = fs::space(dir, ec);
            kind = !ec && left.available < total ? SessionError::storage : SessionError::io;
            if (why.empty()) why = "the file cannot be written";
        }
        return false;
    }
    return true;
}

void load_pin_dir(Session& ss) {
    namespace fs = std::filesystem;
    if (ss.pin_dir.empty()) return;
    std::error_code ec;
    const fs::path dir = session_path(ss.pin_dir);
    if (!fs::is_directory(dir, ec)) return;
    std::vector<fs::path> bins;
    for (const fs::directory_entry& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const fs::path& p = ent.path();
        if (p.extension() == ".bin") bins.push_back(p);
    }
    std::sort(bins.begin(), bins.end());
    for (const fs::path& p : bins) {
        const auto u8stem = p.stem().u8string();
        const std::string name(reinterpret_cast<const char*>(u8stem.data()), u8stem.size());
        const std::string p_utf8 = path_utf8(p);
        if (!is_valid_pin_name(name)) {
            std::fprintf(stderr, "strata-poly: --pin-dir skipping %s: invalid pin name\n", p_utf8.c_str());
            continue;
        }
        bool io = false;
        if (const std::string why = pin_session_named(ss, name, true, p_utf8, io); !why.empty()) {
            std::fprintf(stderr, "strata-poly: --pin-dir %s: %s; skipped\n", p_utf8.c_str(), why.c_str());
        }
    }
    // SSD-only disk pins (<pin-dir>/disk/<name>.bin): index token headers only with 0 KV/state RAM payload bytes.
    const fs::path disk_dir = dir / "disk";
    ec.clear();
    if (!fs::is_directory(disk_dir, ec)) return;
    std::vector<fs::path> disk_bins;
    for (const fs::directory_entry& ent : fs::directory_iterator(disk_dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const fs::path& p = ent.path();
        if (p.extension() == ".bin") disk_bins.push_back(p);
    }
    std::sort(disk_bins.begin(), disk_bins.end());
    for (const fs::path& p : disk_bins) {
        const auto u8stem = p.stem().u8string();
        const std::string name(reinterpret_cast<const char*>(u8stem.data()), u8stem.size());
        const std::string p_utf8 = path_utf8(p);
        if (!is_valid_pin_name(name)) {
            std::fprintf(stderr, "strata-poly: --pin-dir skipping %s: invalid pin name\n", p_utf8.c_str());
            continue;
        }
        if (ss.kept.pinned_tokens(name) > 0) continue;   // RAM pin of the same name takes precedence
        bool io = false;
        if (const std::string why = index_disk_pin_named(ss, name, p_utf8, io); !why.empty()) {
            std::fprintf(stderr, "strata-poly: --pin-dir %s: %s; skipped\n", p_utf8.c_str(), why.c_str());
        }
    }
}

void load_conv_cache_dir(Session& ss) {
    namespace fs = std::filesystem;
    if (ss.conv_cache_dir.empty() || !ss.conv_disk_writer) return;
    if (ss.conv_cache_disk_mib <= 0 || ss.flags.o.park_mib <= 0 || ss.flags.o.park_slots <= 0 ||
        ss.flags.o.checkpoints <= 0) {
        ss.conv_disk_writer->configure(0);
        std::fprintf(stderr, "strata-poly: conversation disk cache: disabled (conversation parking is off)\n");
        return;
    }
    const fs::path dir = session_path(ss.conv_cache_dir);
    bool already_locked = false;
    std::string lock_err;
    if (!ss.conv_dir_lock.acquire(dir, &already_locked, &lock_err)) {
        ss.conv_disk_writer->configure(0);
        if (already_locked) {
            std::fprintf(stderr,
                         "strata-poly: conversation disk cache: %s is already locked by another process; "
                         "disabling disk cache\n",
                         ss.conv_cache_dir.c_str());
        } else {
            std::fprintf(stderr, "strata-poly: conversation disk cache: cannot lock %s: %s; disabling disk cache\n",
                         ss.conv_cache_dir.c_str(), lock_err.c_str());
        }
        return;
    }
    const uint64_t binds = ss.conv_disk_binds ? ss.conv_disk_binds : session_binds(ss.engine);
    (void) strata::poly::cleanup_stale_conv_parts(dir, binds);

    std::error_code ec;
    struct FileItem {
        fs::file_time_type mtime;
        fs::path path;
    };
    std::vector<FileItem> bins;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code eec;
        if (!it->is_regular_file(eec) || eec) continue;
        const fs::path p = it->path();
        if (!strata::poly::is_conv_bin_name(path_utf8(p.filename()))) continue;
        const fs::file_time_type mt = it->last_write_time(eec);
        if (!eec) bins.push_back({mt, p});
    }
    std::sort(bins.begin(), bins.end(), [](const FileItem& a, const FileItem& b) {
        if (a.mtime != b.mtime) return a.mtime > b.mtime;
        return a.path < b.path;
    });

    struct Candidate {
        uint64_t key = 0;
        uint64_t file_size = 0;
        std::vector<int32_t> tokens;
        int64_t prompt = 0;
        std::vector<int64_t> mark_positions;
        std::string path;
    };
    std::vector<Candidate> valid;
    uint64_t existing_own_bytes = 0;
    for (const FileItem& item : bins) {
        strata::poly::ConvFileInspect hdr;
        if (!strata::poly::inspect_conv_file(item.path, binds, ss.engine.row_bytes(), ss.engine.state_bytes(),
                                             ss.engine.max_context(), ss.engine.n_vocab(), /*read_tokens=*/true, hdr)) {
            if (hdr.foreign_binds) continue;
            std::fprintf(stderr, "strata-poly: conversation disk cache: ignoring corrupt file %s\n",
                         path_utf8(item.path).c_str());
            continue;
        }
        existing_own_bytes += hdr.file_size;
        if ((int64_t) hdr.tokens.size() < ss.flags.o.park_min) continue;
        const uint64_t key = strata::poly::conv_file_key<strata::core::SessionHasher>(
            binds, hdr.tokens.data(), (int64_t) hdr.tokens.size());
        valid.push_back({key, hdr.file_size, std::move(hdr.tokens), (int64_t) hdr.head.prompt,
                         std::move(hdr.mark_positions), path_utf8(item.path)});
    }

    const uint64_t requested = (uint64_t) ss.conv_cache_disk_mib << 20;
    const uint64_t floor_b = strata::poly::kConvDefaultFreeFloorMib << 20;
    const fs::space_info room = fs::space(dir, ec);
    const uint64_t free_above_floor = (!ec && room.available > floor_b) ? (room.available - floor_b) : 0;
    const uint64_t max_usable = (existing_own_bytes > UINT64_MAX - free_above_floor)
                                    ? UINT64_MAX
                                    : (existing_own_bytes + free_above_floor);
    const uint64_t effective = std::min(requested, max_usable);
    if (effective < requested) {
        std::fprintf(stderr,
                     "strata-poly: conversation disk cache: clamped quota %llu MiB -> %llu MiB "
                     "(free=%llu MiB, floor=%llu MiB)\n",
                     (unsigned long long) (requested >> 20), (unsigned long long) (effective >> 20),
                     (unsigned long long) (ec ? 0ULL : (room.available >> 20)),
                     (unsigned long long) (floor_b >> 20));
    }
    ss.conv_cache_disk_mib = (long long) (effective >> 20);
    ss.conv_disk_writer->configure(effective, floor_b);
    if (effective == 0) {
        ss.conv_dir_lock.release();
        std::fprintf(stderr,
                     "strata-poly: conversation disk cache: disabled (free disk below %llu MiB swap-safety floor)\n",
                     (unsigned long long) (floor_b >> 20));
        return;
    }

    const auto pruned = ss.conv_disk_writer->prune_dir_to_budget(dir, binds, effective, 0, {});
    const auto was_pruned = [&](const std::string& p_utf8) {
        for (const std::string& pf : pruned)
            if (p_utf8.size() >= pf.size() && p_utf8.compare(p_utf8.size() - pf.size(), pf.size(), pf) == 0)
                return true;
        return false;
    };
    // Register oldest-of-kept first -> newest last so newest gets the highest LRU stamp.
    int indexed = 0;
    for (auto it = valid.rbegin(); it != valid.rend(); ++it) {
        if (was_pruned(it->path)) continue;
        if (ss.kept.register_disk_conv(it->key, std::move(it->tokens), it->prompt, std::move(it->mark_positions),
                                       std::move(it->path))) {
            ss.conv_disk_writer->mark_existing(binds, it->key);
            ++indexed;
        }
    }
    std::fprintf(stderr,
                 "strata-poly: conversation disk cache: ready (%s, quota=%llu MiB, floor=%llu MiB, indexed=%d)\n",
                 ss.conv_cache_dir.c_str(), (unsigned long long) (effective >> 20),
                 (unsigned long long) (floor_b >> 20), indexed);
}

uint64_t prefix_file_key(uint64_t binds, const int32_t* tokens, int64_t at) {
    strata::core::SessionHasher h(0x5052454649583031ull);   // "PREFIX01"
    h.update(&binds, sizeof binds);
    const uint64_t count = (uint64_t) at;
    h.update(&count, sizeof count);
    if (at > 0) h.update(tokens, (size_t) at * sizeof(int32_t));
    return h.digest();
}

std::string prefix_filename(uint64_t key) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "prefix-%016llx.bin", (unsigned long long) key);
    return buf;
}

bool is_prefix_bin_name(const std::string& name) {
    return name.size() > 11 && name.rfind("prefix-", 0) == 0 && name.compare(name.size() - 4, 4, ".bin") == 0;
}

bool is_prefix_part_name(const std::string& name) {
    return name.size() > 12 && name.rfind("prefix-", 0) == 0 && name.compare(name.size() - 5, 5, ".part") == 0;
}

bool parse_prefix_part_pid(const std::string& name, unsigned long& pid_out) {
    if (!is_prefix_part_name(name)) return false;
    const size_t bin_dot = name.rfind(".bin.");
    const size_t part_pos = name.size() - 5;
    if (bin_dot == std::string::npos || bin_dot <= 7 || bin_dot + 5 >= part_pos) return false;
    const std::string pid_str = name.substr(bin_dot + 5, part_pos - (bin_dot + 5));
    for (char c : pid_str)
        if (!std::isdigit((unsigned char) c)) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long v = std::strtoul(pid_str.c_str(), &end, 10);
    if (errno == ERANGE || end == pid_str.c_str() || *end != '\0' || v == 0) return false;
    pid_out = v;
    return true;
}

bool is_pid_alive(unsigned long pid) {
    if (pid == 0) return true;
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    if (::kill((pid_t) pid, 0) == 0) return true;
    return errno == EPERM;
#endif
}

bool part_has_foreign_binds(const std::filesystem::path& path, uint64_t our_binds) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return true;   // unreadable: conservative, do not delete
    char magic[sizeof kSessionMagic];
    uint64_t bound = 0;
    in.read(magic, sizeof magic);
    if ((size_t) in.gcount() != sizeof magic) return false;   // truncated < 8 B crash remnant
    if (std::memcmp(magic, kSessionMagic, sizeof magic) != 0) return false;
    in.read(reinterpret_cast<char*>(&bound), sizeof bound);
    if ((size_t) in.gcount() != sizeof bound) return false;   // truncated < 16 B crash remnant
    return bound != our_binds;
}

struct PrefixFileHeader {
    uint64_t binds = 0;
    Conversations<Engine>::Saved saved{};
    std::vector<int32_t> tokens;
    std::vector<int64_t> mark_positions;
    uint64_t file_size = 0;
    bool foreign_binds = false;
    bool header_valid = false;
};

bool inspect_prefix_file(const std::filesystem::path& path, uint64_t want_binds, const Engine& engine, bool read_tokens,
                         PrefixFileHeader& out, bool read_marks = false) {
    namespace fs = std::filesystem;
    out = PrefixFileHeader{};
    std::error_code ec;
    out.file_size = fs::file_size(path, ec);
    if (ec || out.file_size < kSessionFrame + sizeof(Conversations<Engine>::Saved)) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    char magic[sizeof kSessionMagic];
    in.read(magic, sizeof magic);
    if ((size_t) in.gcount() != sizeof magic || std::memcmp(magic, kSessionMagic, sizeof magic) != 0) return false;
    in.read(reinterpret_cast<char*>(&out.binds), sizeof out.binds);
    if ((size_t) in.gcount() != sizeof out.binds) return false;
    if (out.binds != want_binds) {
        out.foreign_binds = true;
        return false;
    }
    in.read(reinterpret_cast<char*>(&out.saved), sizeof out.saved);
    if ((size_t) in.gcount() != sizeof out.saved) return false;

    const size_t row = engine.row_bytes(), state = engine.state_bytes();
    const int64_t most = engine.max_context();
    const auto& h = out.saved;
    if (h.row_bytes != row || h.state_bytes != state || h.tokens == 0 || h.tokens > (uint64_t) most ||
        h.prompt > h.tokens || h.marks == 0 || h.marks > 64 || h.piece_rows == 0 ||
        h.piece_rows > std::max<uint64_t>(kSessionPiece / std::max<size_t>(row, 1), 1))
        return false;
    const uint64_t expect = kSessionFrame + sizeof(h) + h.tokens * 4 + h.marks * (8 + state) + h.tokens * row;
    if (out.file_size != expect) return false;
    if (read_tokens) {
        try {
            out.tokens.resize((size_t) h.tokens);
        } catch (const std::bad_alloc&) {
            return false;
        }
        in.read(reinterpret_cast<char*>(out.tokens.data()), (std::streamsize) (h.tokens * 4));
        if ((uint64_t) in.gcount() != h.tokens * 4) return false;
        const int n_vocab = engine.n_vocab();
        for (int32_t t : out.tokens)
            if (t < 0 || t >= n_vocab) return false;
    }
    if (read_marks && (!read_tokens || !strata::poly::read_disk_prefix_marks(
                           in, h.marks, h.tokens, h.state_bytes, out.mark_positions))) return false;
    out.header_valid = true;
    return true;
}

std::string index_disk_pin_named(Session& ss, const std::string& slot_name, const std::string& file_name, bool& io) {
    namespace fs = std::filesystem;
    const Clock::time_point t0 = Clock::now();
    io = false;
    const fs::path path = session_path(file_name);
    uint64_t disk_size = 0;
    int64_t disk_mtime = 0;
    if (!stat_pin_file(path, disk_size, disk_mtime)) {
        io = true;
        return "the file cannot be read";
    }
    PrefixFileHeader hdr;
    if (!inspect_prefix_file(path, session_binds(ss.engine), ss.engine, /*read_tokens=*/true, hdr)) {
        if (hdr.foreign_binds) return "the file is for another model or engine version";
        return "the file is not a valid session of this model within --max-context";
    }
    // Header-only indexing does NOT verify the full payload checksum; `disk_verified` stays false until full
    // persistence or a CRC-verified restore succeeds.  Existing healthy pins are preserved until registration succeeds.
    if (!ss.kept.register_disk_pin(slot_name, std::move(hdr.tokens), path_utf8(path), disk_size, disk_mtime,
                                   /*disk_verified=*/false))
        return "invalid disk pin metadata";
    const long long tok = ss.kept.pinned_tokens(slot_name);
    std::fprintf(stderr,
                 "strata-poly: indexed disk pin '%s': %lld tokens, 0 MiB KV/state RAM (%llu MiB disk) in %.1f ms; "
                 "loads from SSD on demand\n",
                 slot_name.c_str(), tok, (unsigned long long) (disk_size >> 20), ms_since(t0));
    return {};
}

strata::poly::DiskPrefixLoad load_shared_prefix_file(Engine& engine, uint64_t binds, const std::string& file_name,
                                                     const strata::poly::PrefixStreamLoader& load, bool touch_mtime,
                                                     const char* label, bool unlink_on_corrupt) {
    namespace fs = std::filesystem;
    using strata::poly::DiskPrefixLoad;
    using strata::poly::Restored;
    std::error_code ec;
    const fs::path path = session_path(file_name);
    const uint64_t total = fs::file_size(path, ec);
    if (ec || total < kSessionFrame) {
        if (!ec && total < kSessionFrame && unlink_on_corrupt) fs::remove(path, ec);
        std::fprintf(stderr, "strata-poly: %s: skipped disk reload (%s): %s\n", label, file_name.c_str(),
                     ec ? "cannot stat file" : (unlink_on_corrupt ? "truncated file (unlinked)" : "truncated file"));
        return DiskPrefixLoad::corrupt;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        std::fprintf(stderr, "strata-poly: %s: skipped disk reload (%s): cannot open file\n", label,
                     file_name.c_str());
        return DiskPrefixLoad::corrupt;
    }
    strata::core::SessionHasher hash;
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        return true;
    };
    char magic[sizeof kSessionMagic];
    uint64_t bound = 0;
    if (!get(magic, sizeof magic) || std::memcmp(magic, kSessionMagic, sizeof magic) != 0) {
        in.close();
        if (unlink_on_corrupt) fs::remove(path, ec);
        std::fprintf(stderr, "strata-poly: %s: skipped disk reload (%s): %s\n", label, file_name.c_str(),
                     unlink_on_corrupt ? "bad magic (unlinked)" : "bad magic");
        return DiskPrefixLoad::corrupt;
    }
    if (!get(&bound, 8) || bound != binds) {
        in.close();
        // Foreign model/version binds: never delete another model's file.
        std::fprintf(stderr, "strata-poly: %s: skipped disk reload (%s): model/version mismatch\n", label,
                     file_name.c_str());
        return DiskPrefixLoad::corrupt;
    }
    const Restored r = load(total - kSessionFrame, engine.max_context(), kSessionPiece, get);
    if (r == Restored::memory) {
        std::fprintf(stderr, "strata-poly: %s: skipped disk reload (%s): memory/budget limit\n", label,
                     file_name.c_str());
        return DiskPrefixLoad::memory;
    }
    uint64_t want = 0;
    bool intact = false;
    if (r == Restored::ok) {
        in.read((char*) &want, 8);
        intact = ((size_t) in.gcount() == 8 && want == hash.digest());
    }
    in.close();
    if (!intact) {
        // Never unlink on header/sequence mismatch (`Restored::other`) — another process or command may have replaced
        // the file with a newer valid session; only unlink confirmed truncated/corrupt files when caller owns them.
        const bool should_unlink = unlink_on_corrupt && r != Restored::other;
        if (should_unlink) fs::remove(path, ec);
        const char* why_msg =
            r == Restored::other ? "stale or mismatched header/tokens"
                                 : (should_unlink ? "corrupt checksum/payload (unlinked)" : "corrupt checksum/payload");
        std::fprintf(stderr, "strata-poly: %s: skipped disk reload (%s): %s\n", label, file_name.c_str(), why_msg);
        return DiskPrefixLoad::corrupt;
    }
    if (touch_mtime) {
        // Keep on-disk mtime synchronized with MRU hydration for LRU-pruned shared prefixes.
        fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
    }
    return DiskPrefixLoad::ok;
}

std::vector<std::string> prune_shared_prefix_dir(const std::filesystem::path& dir, uint64_t binds, int max_slots,
                                                 const std::vector<std::filesystem::path>& protected_paths) {
    namespace fs = std::filesystem;
    std::vector<std::string> removed;
    if (max_slots < 1) return removed;
    std::error_code ec;
    struct DiskEntry {
        fs::file_time_type mtime;
        fs::path path;
    };
    std::vector<DiskEntry> matching;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::directory_entry& ent = *it;
        std::error_code entry_ec;
        if (!ent.is_regular_file(entry_ec) || entry_ec) continue;
        const fs::path p = ent.path();
        if (!is_prefix_bin_name(path_utf8(p.filename()))) continue;
        std::ifstream in(p, std::ios::binary);
        if (!in.is_open()) continue;
        char magic[sizeof kSessionMagic];
        uint64_t bound = 0;
        in.read(magic, sizeof magic);
        if ((size_t) in.gcount() != sizeof magic || std::memcmp(magic, kSessionMagic, sizeof magic) != 0) continue;
        in.read(reinterpret_cast<char*>(&bound), sizeof bound);
        if ((size_t) in.gcount() != sizeof bound || bound != binds) continue;
        const fs::file_time_type mt = ent.last_write_time(entry_ec);
        if (entry_ec) continue;
        matching.push_back({mt, p});
    }
    if (matching.size() <= (size_t) max_slots) return removed;
    std::sort(matching.begin(), matching.end(), [](const DiskEntry& a, const DiskEntry& b) {
        if (a.mtime != b.mtime) return a.mtime < b.mtime;
        return a.path < b.path;
    });
    const auto is_protected = [&](const fs::path& cand) {
        for (const fs::path& prot : protected_paths) {
            if (prot.empty()) continue;
            if (cand == prot) return true;
            std::error_code eq_ec;
            if (fs::equivalent(cand, prot, eq_ec) && !eq_ec) return true;
        }
        return false;
    };
    size_t remaining = matching.size();
    for (const DiskEntry& item : matching) {
        if (remaining <= (size_t) max_slots) break;
        if (is_protected(item.path)) continue;
        std::error_code rm_ec;
        fs::remove(item.path, rm_ec);
        if (!rm_ec) {
            removed.push_back(path_utf8(item.path.filename()));
            --remaining;
        }
    }
    return removed;
}

void save_shared_prefix_file(Session& ss, int64_t at, const std::vector<int32_t>& ids) {
    namespace fs = std::filesystem;
    using Writer = strata::poly::SharedPrefixDiskWriterT<strata::core::SessionHasher>;
    if (ss.shared_prefix_dir.empty() || at < 1 || (int64_t) ids.size() < at) return;
    ss.drain_completed_prefix_saves();
    const Clock::time_point t0 = Clock::now();
    const fs::path dir = session_path(ss.shared_prefix_dir);
    const uint64_t binds = ss.shared_prefix_binds ? ss.shared_prefix_binds : session_binds(ss.engine);
    const uint64_t key = prefix_file_key(binds, ids.data(), at);
    const std::string fname = prefix_filename(key);
    const fs::path final_path = dir / fname;
    const std::string final_utf8 = path_utf8(final_path);

    // Fast O(1) precheck before pinning/capturing snapshot bytes: deduplicates in-flight/saved writes and drops
    // cleanly if the bounded async writer queue is already full.
    const Writer::EnqueueResult pre = ss.shared_prefix_writer.precheck(binds, key, final_path);
    if (pre == Writer::EnqueueResult::dedup_inflight || pre == Writer::EnqueueResult::stopping) return;
    if (pre == Writer::EnqueueResult::dedup_saved) {
        std::error_code ec;
        fs::last_write_time(final_path, fs::file_time_type::clock::now(), ec);
        ss.kept.attach_auto_prefix_disk_path(at, ids, final_utf8);
        return;
    }
    if (pre == Writer::EnqueueResult::queue_full) {
        std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk save (%s): async writer queue full\n",
                     fname.c_str());
        return;
    }

    Conversations<Engine>::PrefixDiskSnapshot snap;
    if (!ss.kept.capture_prefix_snapshot(at, kSessionPiece, snap) || !snap.valid()) {
        std::fprintf(stderr, "strata-poly: shared prefix cache: skipped disk save (%s): prefix not saveable\n",
                     fname.c_str());
        return;
    }

    Writer::Job job;
    job.key = {binds, key};
    job.at = at;
    job.max_context = ss.engine.max_context();
    job.piece_bytes = kSessionPiece;
    job.free_floor_mib = kAutoPrefixFreeMib;
    job.max_slots = ss.flags.o.auto_prefix_slots;
    job.dir = dir;
    job.fname = fname;
    job.final_path = final_path;
    job.final_utf8 = final_utf8;
    job.payload.head = {snap.head.row_bytes, snap.head.state_bytes, snap.head.tokens,
                        snap.head.prompt,    snap.head.marks,       snap.head.piece_rows};
    job.payload.body_bytes = snap.body_bytes;
    job.payload.tokens = std::move(snap.tokens);
    job.payload.marks.reserve(snap.marks.size());
    for (auto& m : snap.marks) job.payload.marks.push_back({m.pos, std::move(m.blob)});
    job.payload.row_slices.reserve(snap.row_slices.size());
    for (auto& rs : snap.row_slices) job.payload.row_slices.push_back({std::move(rs.blob), rs.byte_offset, rs.byte_len});
    job.payload.copied_rows = std::move(snap.copied_rows);
    for (const std::string& p : ss.kept.auto_prefix_disk_paths()) job.protected_paths.push_back(session_path(p));
    job.prune_fn = [](const fs::path& d, uint64_t b, int slots, const std::vector<fs::path>& prot) {
        return prune_shared_prefix_dir(d, b, slots, prot);
    };

    const uint64_t total = kSessionFrame + job.payload.body_bytes;
    const Writer::EnqueueResult res = ss.shared_prefix_writer.enqueue(std::move(job));
    if (res == Writer::EnqueueResult::queued) {
        std::fprintf(stderr,
                     "strata-poly: shared prefix cache: queued async disk save (%lld tokens, %s, %llu MiB, enqueue %.2f ms)\n",
                     (long long) at, fname.c_str(), (unsigned long long) (total >> 20), ms_since(t0));
    }
}

void load_shared_prefix_dir(Session& ss) {
    namespace fs = std::filesystem;
    if (ss.shared_prefix_dir.empty() || ss.flags.o.auto_prefix_mib <= 0 || ss.flags.o.auto_prefix_slots <= 0) return;
    std::error_code ec;
    const fs::path dir = session_path(ss.shared_prefix_dir);
    if (!fs::exists(dir, ec)) {
        fs::create_directories(dir, ec);
        if (ec) {
            std::fprintf(stderr, "strata-poly: shared prefix cache: cannot create %s: %s\n",
                         ss.shared_prefix_dir.c_str(), ec.message().c_str());
            return;
        }
        fs::permissions(dir, fs::perms::owner_all, ec);
    }
    if (!fs::is_directory(dir, ec)) {
        std::fprintf(stderr, "strata-poly: shared prefix cache: %s is not a directory\n", ss.shared_prefix_dir.c_str());
        return;
    }

    const uint64_t binds = ss.shared_prefix_binds ? ss.shared_prefix_binds : session_binds(ss.engine);
    struct FileItem {
        fs::file_time_type mtime;
        fs::path path;
    };
    std::vector<FileItem> bins;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::directory_entry& ent = *it;
        std::error_code entry_ec;
        if (!ent.is_regular_file(entry_ec) || entry_ec) continue;
        const fs::path p = ent.path();
        const std::string fname = path_utf8(p.filename());
        if (is_prefix_part_name(fname)) {
            unsigned long pid = 0;
            if (parse_prefix_part_pid(fname, pid) && !is_pid_alive(pid) && !part_has_foreign_binds(p, binds)) {
                fs::remove(p, entry_ec);
            }
            continue;
        }
        if (is_prefix_bin_name(fname)) {
            const fs::file_time_type mt = ent.last_write_time(entry_ec);
            if (!entry_ec) bins.push_back({mt, p});
        }
    }
    // Newest-mtime first so we select the freshest entries up to auto_prefix_slots.
    std::sort(bins.begin(), bins.end(), [](const FileItem& a, const FileItem& b) {
        if (a.mtime != b.mtime) return a.mtime > b.mtime;
        return a.path < b.path;
    });

    const size_t budget = (size_t) ss.flags.o.auto_prefix_mib << 20;
    struct Candidate {
        std::vector<int32_t> tokens;
        std::string path;
        size_t approx_bytes = 0;
        std::vector<int64_t> mark_positions;
    };
    std::vector<Candidate> keep;
    keep.reserve((size_t) ss.flags.o.auto_prefix_slots);
    for (const FileItem& item : bins) {
        if (keep.size() >= (size_t) ss.flags.o.auto_prefix_slots) break;
        PrefixFileHeader hdr;
        if (!inspect_prefix_file(item.path, binds, ss.engine, true, hdr, /*read_marks=*/true)) {
            if (hdr.foreign_binds) continue;   // another model/version: leave untouched
            std::fprintf(stderr, "strata-poly: shared prefix cache: ignoring corrupt file %s\n",
                         path_utf8(item.path).c_str());
            continue;
        }
        if ((int64_t) hdr.tokens.size() < ss.flags.o.auto_prefix_min) continue;
        const size_t approx = (size_t) hdr.saved.marks * ss.engine.state_bytes() +
                              (size_t) hdr.saved.tokens * ss.engine.row_bytes();
        if (approx > budget) continue;
        keep.push_back({std::move(hdr.tokens), path_utf8(item.path), approx, std::move(hdr.mark_positions)});
    }
    // Register oldest-of-top-N first -> newest last so newest gets the highest LRU stamp.
    int indexed = 0;
    for (auto it = keep.rbegin(); it != keep.rend(); ++it) {
        const uint64_t key = prefix_file_key(binds, it->tokens.data(), (int64_t) it->tokens.size());
        if (ss.kept.register_disk_auto_prefix(std::move(it->tokens), std::move(it->path), it->approx_bytes,
                                             std::move(it->mark_positions))) {
            ss.shared_prefix_writer.mark_existing(binds, key);
            ++indexed;
        }
    }
    if (indexed > 0) {
        std::fprintf(stderr, "strata-poly: shared prefix cache: indexed %d persisted prefix(es) from %s\n",
                     indexed, ss.shared_prefix_dir.c_str());
    }
}

// SAVE <path> | RESTORE <path> between requests, answered as the Strata project's engine answers them
// (docs/DETAILS.md, Session files): SAVED / RESTORED <tokens> <bytes> <ms>, SESSION <done> <total> on the way, and
// SERR <invalid|storage|memory|io> 0 <reason> for a file that is refused or fails, after which the engine goes on.
// The file: kSessionMagic, what it is bound to (session_binds()), Conversations::save()'s bytes, and a hash of all
// that.  It is written beside its name and renamed.  It is not flushed to the disk: a file that a power loss cut
// short fails its hash and is refused.  False: the engine cannot go on, and FATAL was answered.
bool session_file(Session& ss, bool save, const std::string& name, bool batch) {
    namespace fs = std::filesystem;
    using strata::core::SessionError;
    using Restored = Conversations<Engine>::Restored;
    Engine& engine = ss.engine;
    const Clock::time_point t0 = Clock::now();
    const auto refuse = [&](SessionError kind, std::string why) {
        for (char& c : why)
            if (c == '\n' || c == '\r') c = ' ';
        std::fprintf(stderr, "strata-poly: session %s %s: %s\n", save ? "save" : "restore", name.c_str(), why.c_str());
        std::printf("SERR %s 0 %s\n", strata::core::session_error_name(kind), why.c_str());
        std::fflush(stdout);
        return true;
    };
    if (name.empty()) return refuse(SessionError::invalid, "missing path");
    if (batch) return refuse(SessionError::invalid, "session files do not support --batch (parallel requests)");
    const uint64_t binds = session_binds(engine);
    const fs::path path = session_path(name);
    const uint64_t frame = kSessionFrame;
    std::error_code ec;
    strata::core::SessionHasher hash;
    uint64_t done = 0, said = 0, total = 0;
    const auto moved = [&] {
        std::printf("SESSION %llu %llu\n", (unsigned long long) (said = done), (unsigned long long) total);
        std::fflush(stdout);
    };

    if (save) {
        const uint64_t body = ss.kept.save_bytes();
        if (body == 0 || engine.pos() != (int64_t) ss.kept.seq().size())
            return refuse(SessionError::invalid, "no complete conversation to save");
        total = frame + body;
        const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
        const fs::space_info room = fs::space(dir, ec);
        if (ec) return refuse(SessionError::io, "the folder of the file: " + ec.message());
        if (room.available < total + (kSessionFreeMib << 20))
            return refuse(SessionError::storage,
                          "the file takes " + std::to_string(total >> 20) + " MiB and has to leave " +
                              std::to_string(kSessionFreeMib) + " MiB free; the disk has " +
                              std::to_string(room.available >> 20) + " MiB");
        fs::path part = path;
        part += ".part";
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        // a conversation is its owner's to read, as the other engine's session files are (mode 0600)
        fs::permissions(part, fs::perms::owner_read | fs::perms::owner_write, ec);
        const auto put = [&](const void* p, size_t n) {
            out.write((const char*) p, (std::streamsize) n);
            hash.update(p, n);
            done += n;
            if (done - said >= kSessionPiece) moved();
            return out.good();
        };
        std::string why;
        bool ok = out.is_open() && put(kSessionMagic, sizeof kSessionMagic) && put(&binds, 8), no_memory = false;
        try {
            if (ok && !ss.kept.save(kSessionPiece, put)) ok = false, no_memory = out.good();
        } catch (const std::exception& e) {
            if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
            ok = false;
            why = e.what();
        }
        const uint64_t h = hash.digest();
        if (ok) out.write((const char*) &h, 8);
        out.close();
        ok = ok && !out.fail();
        if (ok) {
            fs::rename(part, path, ec);
            if (ec) ok = false, why = ec.message();
        }
        if (!ok) {
            fs::remove(part, ec);
            if (no_memory) return refuse(SessionError::memory, "no memory to move the conversation's rows");
            const fs::space_info left = fs::space(dir, ec);
            return refuse(!ec && left.available < total ? SessionError::storage : SessionError::io,
                          why.empty() ? "the file cannot be written" : why);
        }
        ss.kept.invalidate_pinned_disk_path(path_utf8(path));
        done = total;
        moved();
        std::fprintf(stderr, "strata-poly: session saved: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                     (unsigned long long) (total >> 20), ms_since(t0));
        std::printf("SAVED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
        std::fflush(stdout);
        return true;
    }

    ss.maybe_shrink_host_ram(true);
    total = fs::file_size(path, ec);
    if (ec) return refuse(SessionError::io, "the file cannot be read: " + ec.message());
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return refuse(SessionError::io, "the file cannot be opened");
    const auto get = [&](void* p, size_t n) {
        in.read((char*) p, (std::streamsize) n);
        if ((size_t) in.gcount() != n) return false;
        hash.update(p, n);
        done += n;
        if (done - said >= kSessionPiece) moved();
        return true;
    };
    uint64_t want = 0;
    if (const std::string why = session_starts(total, binds, get); !why.empty())
        return refuse(SessionError::invalid, why);
    Restored r = Restored::other;
    try {
        r = ss.kept.restore(total - frame, engine.max_context(), kSessionPiece, get);
        if (r == Restored::ok) {
            in.read((char*) &want, 8);
            if (in.gcount() != 8 || want != hash.digest()) {
                ss.kept.drop();
                engine.reset();
                r = Restored::cut;
            }
        }
    } catch (const std::exception& e) {
        if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
        // the engine's state is unknown now, as after a request that failed
        ss.kept.drop();
        try {
            engine.reset();
        } catch (const std::exception& again) {
            if (is_fatal_gpu_exception(again)) exit_poly_fatal_gpu(again.what());
            std::printf("FATAL %s\n", again.what());
            std::fflush(stdout);
            return false;
        }
        return refuse(SessionError::io, std::string(e.what()) + "; the engine holds no conversation now");
    }
    if (r == Restored::other)
        return refuse(SessionError::invalid, "the file is not a whole session of this model within --max-context");
    if (r == Restored::memory) return refuse(SessionError::memory, "no memory for the session's checkpoints");
    if (r == Restored::cut)
        return refuse(SessionError::invalid, "the file is damaged; the engine holds no conversation now");
    done = total;
    moved();
    std::fprintf(stderr, "strata-poly: session restored: %zu tokens, %llu MiB in %.0f ms\n", ss.kept.seq().size(),
                 (unsigned long long) (total >> 20), ms_since(t0));
    std::printf("RESTORED %zu %llu %.1f\n", ss.kept.seq().size(), (unsigned long long) total, ms_since(t0));
    std::fflush(stdout);
    return true;
}

int serve(Session& ss) {
    Engine& engine = ss.engine;
    std::vector<Slot> slots((size_t) engine.sequences() - 1);
    if (!ss.pinned.empty()) {
        // A file that cannot be used is named and the engine starts without it: the first request that brings the
        // prompt reads it then.
        bool io = false;
        if (const std::string why = pin_session(ss, ss.pinned, io); !why.empty())
            std::fprintf(stderr, "strata-poly: --pinned-session %s: %s; the engine starts without it\n",
                         ss.pinned.c_str(), why.c_str());
    }
    if (!ss.pin_dir.empty()) load_pin_dir(ss);
    if (!ss.conv_cache_dir.empty()) load_conv_cache_dir(ss);
    if (!ss.shared_prefix_dir.empty()) load_shared_prefix_dir(ss);
    engine.trim();
#if defined(STRATA_GPU_METAL)
    engine.warmup_serve_graphs();
#endif
    const bool extra_conv_info =
        engine.checkpoint_packed() || ss.flags.o.park_checkpoints > 0 || !ss.conv_cache_dir.empty();
    const int total_experts = engine.total_experts();
    const int cached_experts = engine.cached_experts();
    std::printf("INFO context=%d expert_slots=%d experts=%d all_cached=%d expert_cache_mib=%lld pool_workers=%d conversation_cache_mib=%lld "
                "conversation_cache_slots=%d conversation_cache_min_free_mib=%lld reserve_mib=%d vram_free_mib=%lld vram_used_mib=%lld vram_elastic=1 "
                "batch_slots=%d slot_cache=%d co_read=%d sessions=1 cache_flush=1 vision_shm=1 bin_tok=1 logit_bias=1 pinned_tokens=%lld pinned_slots=%zu disk_pins=1 "
                "shared_prefix_mib=%lld prefix_at=%d shared_prefix_persist=%d radix_prefix=%d prefill_cache_bias=%.6g prefill_cache_bias_max=%d prefill_prefetch=%d "
                "grammar=%d grammar_tool=%d stage_fit=%d moe_agg=%d ephemeral_prefill=1 ephemeral_transactional=1 engine=" STRATA_VERSION,
                engine.max_context(), cached_experts, total_experts,
                (total_experts == 0 || cached_experts >= total_experts) ? 1 : 0,
                (long long) (engine.cached_gib() * 1024.0),
                engine.threads(), (long long) ss.flags.o.park_mib, ss.flags.o.park_slots, ss.flags.min_free_mib,
                engine.reserve_mib(), (long long) engine.vram_free_mib(), (long long) engine.vram_used_mib(), (int) slots.size(),
                !slots.empty() ? 1 : 0, !slots.empty() && engine.co_reads() ? 1 : 0, (long long) ss.kept.pinned_tokens(),
                ss.kept.pinned_count(), (long long) ss.flags.o.auto_prefix_mib, ss.flags.o.auto_prefix_mib > 0 ? 1 : 0,
                !ss.shared_prefix_dir.empty() ? 1 : 0, ss.flags.o.radix_prefix ? 1 : 0,
                engine.prefill_cache_bias(), engine.prefill_cache_bias_max(), engine.prefill_prefetch() ? 1 : 0,
                ss.grammar_engine ? 1 : 0, ss.grammar_engine ? 1 : 0, engine.stage_fit() ? 1 : 0, engine.moe_agg() ? 1 : 0);
    if (extra_conv_info) {
        std::printf(" checkpoint_dtype=%s park_checkpoints=%d conversation_cache_disk_mib=%lld",
                    strata::poly::checkpoint_dtype_name(engine.checkpoint_dtype()), ss.flags.o.park_checkpoints,
                    ss.conv_cache_disk_mib);
    }
    if (const std::string gpu_pci = engine.gpu_pci_bus_ids(); !gpu_pci.empty()) {
        std::printf(" gpu_pci=%s", gpu_pci.c_str());
    }
    std::printf("\n");
    std::printf("READY %d stop\n", engine.max_context());
    std::fflush(stdout);
    // READY goes to the server alone: without this line the log of an engine that waits for its first request ends
    // where the log of one that hangs before READY does (#195)
    std::fprintf(stderr, "strata-poly: ready for requests (context %d); an engine that waits for one uses no CPU\n",
                 engine.max_context());

#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    static Lines lines;   // its thread may still be in a read when this function returns
    Pictures pictures;    // the engine reads the last request's until the next one's are set
    // the experts' use (--expert-profile): as if it was last saved long ago, so that the first answer saves it
    Clock::time_point saved = Clock::now() - std::chrono::milliseconds((long long) kProfileSaveMs);
    const auto writing = [&] {
        return std::any_of(slots.begin(), slots.end(), [](const Slot& sl) { return sl.active; });
    };
    int last_cstat_experts = cached_experts;
    long long last_cstat_mib = (long long) (engine.cached_gib() * 1024.0);
    const auto sync_cstat_seen = [&]() {
        last_cstat_experts = engine.cached_experts();
        last_cstat_mib = (long long) (engine.cached_gib() * 1024.0);
    };
    const auto maybe_emit_cache = [&]() {
        const int cur_exp = engine.cached_experts();
        const long long cur_mib = (long long) (engine.cached_gib() * 1024.0);
        if (cur_exp == last_cstat_experts && cur_mib == last_cstat_mib) return;
        last_cstat_experts = cur_exp;
        last_cstat_mib = cur_mib;
        const int tot = engine.total_experts();
        std::printf("CSTAT expert_slots=%d experts=%d all_cached=%d expert_cache_mib=%lld "
                    "vram_free_mib=%lld vram_used_mib=%lld\n",
                    cur_exp, tot, (tot == 0 || cur_exp >= tot) ? 1 : 0, cur_mib,
                    (long long) engine.vram_free_mib(), (long long) engine.vram_used_mib());
        std::fflush(stdout);
    };
    const std::function<void()> on_cache_change = [&]() { maybe_emit_cache(); };
    bool bdec_open = false;
    Clock::time_point bdec_t0;
    strata::poly::Stats bdec_st0;
    int64_t bdec_tokens = 0, bdec_steps = 0, bdec_drafts_off = 0, bdec_drafts_acc = 0;
    int bdec_slots_max = 0;
    const auto flush_batch_decode_window = [&](bool force) {
        if (!ss.trace_events || !bdec_open) return;
        const double wms = ms_since(bdec_t0);
        if (!force && wms < 250.0) return;
        const strata::poly::Stats cur = engine.stats();
        if (bdec_tokens > 0) {
            char extra[256];
            std::snprintf(extra, sizeof(extra),
                          "\"tokens\":%lld,\"batch\":true,\"active_slots\":%d,\"steps\":%lld,"
                          "\"drafts_offered\":%lld,\"drafts_accepted\":%lld",
                          (long long) bdec_tokens, bdec_slots_max, (long long) bdec_steps,
                          (long long) bdec_drafts_off, (long long) bdec_drafts_acc);
            emit_ttrace_stats("decode_window", unix_ms_now(), wms, cur, bdec_st0, extra);
            std::fflush(stdout);
        }
        bdec_tokens = bdec_steps = bdec_drafts_off = bdec_drafts_acc = 0;
        bdec_slots_max = 0;
        bdec_open = !force;
        if (bdec_open) {
            bdec_t0 = Clock::now();
            bdec_st0 = cur;
        }
    };
    bool df2_dec_open = false;
    Clock::time_point df2_dec_t0;
    strata::poly::Stats df2_dec_st0;
    int64_t df2_dec_tokens = 0, df2_dec_steps = 0, df2_dec_doff = 0, df2_dec_dacc = 0;
    const auto flush_solo_df2_decode_window = [&](bool force) {
        if (!ss.trace_events || !df2_dec_open) return;
        const double wms = ms_since(df2_dec_t0);
        if (!force && wms < 250.0) return;
        const strata::poly::Stats cur = engine.stats();
        if (df2_dec_tokens > 0) {
            char extra[256];
            std::snprintf(extra, sizeof(extra),
                          "\"tokens\":%lld,\"batch\":true,\"active_slots\":1,\"solo_df2\":true,"
                          "\"steps\":%lld,\"drafts_offered\":%lld,\"drafts_accepted\":%lld",
                          (long long) df2_dec_tokens, (long long) df2_dec_steps,
                          (long long) df2_dec_doff, (long long) df2_dec_dacc);
            emit_ttrace_stats("decode_window", unix_ms_now(), wms, cur, df2_dec_st0, extra);
            std::fflush(stdout);
        }
        df2_dec_tokens = df2_dec_steps = df2_dec_doff = df2_dec_dacc = 0;
        df2_dec_open = !force;
        if (df2_dec_open) {
            df2_dec_t0 = Clock::now();
            df2_dec_st0 = cur;
        }
    };
    const auto emit_bdone = [&](size_t b, const Slot& sl, const char* fin) {
        const double dec_ms = ms_since(sl.t0);
        if (ss.trace_events) {
            const strata::poly::Stats cur = engine.stats();
            char extra[384];
            std::snprintf(extra, sizeof(extra),
                          "\"prompt_tokens\":%lld,\"reused\":%lld,\"prompt_read\":%lld,"
                          "\"prompt_ms\":%.2f,\"generated\":%lld,\"decode_ms\":%.2f,\"finish\":\"%s\","
                          "\"batch\":true,\"slot\":%zu,\"drafts_offered\":%lld,\"drafts_accepted\":%lld",
                          (long long) sl.prompt_tokens, (long long) sl.reused, (long long) sl.prompt_read,
                          sl.prompt_ms, (long long) sl.produced, dec_ms, fin ? fin : "",
                          b, (long long) sl.drafts_off, (long long) sl.drafts_acc);
            emit_ttrace_stats("request_done", unix_ms_now(), sl.prompt_ms + dec_ms, cur, sl.trace_start_st, extra);
        }
        std::printf("BDONE %zu %lld %s %.1f%s\n", b, sl.produced, fin ? fin : "length", dec_ms,
                    strata::program::bdone_drafts_text(sl.drafts_off, sl.drafts_acc).c_str());
    };
    // A token for every slot that writes: BT <slot> <token> each, and BDONE <slot> <produced> <finish> <ms> for a
    // slot that ends with it.  False when the engine failed, which leaves it in no known state.
    std::vector<Sampler> samplers(slots.size());
    std::vector<int> seqs, kept, row_of, draft_seqs;
    std::vector<int32_t> feed, guess, picked, draft_feed, draft_out;
    std::vector<size_t> which, draft_idx;
    size_t batch_mtp_rr = 0;
    struct SoloDf2State {
        int slot = -1;
        Guesses guesses;
        strata::spec::DraftPolicy policy{strata::spec::DraftPolicy::kMaxT};
        bool prefetched = false;
        int32_t prefetched_anchor = -1;
        int64_t prefetched_pos = -1;
        void reset(int s, int max_t) {
            slot = s;
            guesses = Guesses{};
            policy = strata::spec::DraftPolicy{max_t};
            prefetched = false;
            prefetched_anchor = -1;
            prefetched_pos = -1;
        }
    } solo_df2;
    // --basinkv-pool-mib: the shared cold pool fails a slot's sequence, not the engine.  end_slot(): its answer
    // ends (BDONE ... length) and its sequence starts again empty.  lost(): the sequences whose blocks the pool
    // dropped start again; sequence 0's while a prompt read (between()) holds it is flagged for that read to fail.
    bool seq0_lost = false;
    bool paged_capture_skip_logged = false;
    const auto paged_error = [&](const std::exception& e) {
        return engine.basinkv_paged() &&
               (dynamic_cast<const strata::poly::KvFull*>(&e) != nullptr ||
                dynamic_cast<const strata::poly::BasinKvPoolExhausted*>(&e) != nullptr ||
                dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e) != nullptr);
    };
    // Back to sequence 0 after a failure: never throws (a window or step left half done is dropped first).
    const auto bind0 = [&]() {
        try {
            engine.bind(0);
        } catch (const std::exception& e) {
            if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
            std::fprintf(stderr, "strata-poly: batch: %s; dropping the unkept rows\n", e.what());
            engine.abandon_pending();
            try { engine.bind(0); } catch (const std::exception& e2) {
                if (is_fatal_gpu_exception(e2)) exit_poly_fatal_gpu(e2.what());
                std::fprintf(stderr, "strata-poly: batch: %s\n", e2.what());
            }
        }
    };
    const auto end_slot = [&](size_t b) {
        Slot& sl = slots[b];
        if (sl.active) emit_bdone(b, sl, "length");
        sl = Slot{};
        if (solo_df2.slot == (int) b) solo_df2.prefetched = false;
        try {
            engine.bind((int) b + 1);
            engine.reset();
        } catch (const std::exception& e) {
            if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
            std::fprintf(stderr, "strata-poly: batch: slot %zu: %s\n", b, e.what());
        }
        bind0();
    };
    const auto lost = [&](const strata::poly::BasinKvBlockLost& e, bool seq0_busy) {
        std::fprintf(stderr, "strata-poly: %s\n", e.what());
        for (int32_t q : e.seqs) {
            if (q <= 0) {
                seq0_lost = true;
            } else if ((size_t) q <= slots.size()) {
                end_slot((size_t) q - 1);
            }
        }
        if (seq0_lost && !seq0_busy) {
            seq0_lost = false;
            ss.kept.drop();
            try {
                engine.bind(0);
                engine.reset();
            } catch (const std::exception& ce) {
                if (is_fatal_gpu_exception(ce)) exit_poly_fatal_gpu(ce.what());
            }
        }
        bind0();
        std::fflush(stdout);
    };
    // Blocks the pool lost since the last look (a finished step's commits; or put aside by a reserve that was not
    // theirs): those sequences start again here, never in another sequence's request.
    const auto drain_lost = [&](bool seq0_busy) {
        if (!engine.basinkv_paged()) return;
        std::vector<int32_t> l = engine.take_lost_all();
        if (!l.empty()) lost(strata::poly::BasinKvBlockLost(std::move(l)), seq0_busy);
    };
    const auto step = [&](bool seq0_busy = false) -> bool {
        drain_lost(seq0_busy);
        seqs.clear();
        feed.clear();
        which.clear();
        guess.clear();
        for (size_t b = 0; b < slots.size(); ++b)
            if (slots[b].active) {
                seqs.push_back((int) b + 1);
                feed.push_back(slots[b].next);
                which.push_back(b);
            }
        // --batch-mtp: each slot's draft block guesses the token after its next one, and the step checks it
        const bool guessing = engine.steps_guesses();
        // every slot greedy with no penalty or logit_bias: the card picks, Sampler::pick()'s most_likely() to the token;
        // slots with grammar optimistically try_accept_greedy(picked) and fall back to on-demand logits on miss.
        const bool any_grammar =
            std::any_of(which.begin(), which.end(), [&](size_t b) { return slots[b].grammar != nullptr; });
        const bool on_card =
            std::all_of(which.begin(), which.end(), [&](size_t b) { return Sampler::greedy(slots[b].s); });
        // Opt-in Hybrid DFlash2 (STRATA_POLY_HYBRID_DF2=1): when exactly one batch slot is active,
        // seq 0 is idle, and no new stdin command is queued, run that lone slot through DFlash2
        // block verify (preserving blk.40 KV/hn_ for instant lossless handoff to --batch-mtp on active>=2).
        if (which.size() == 1 && !seq0_busy && (engine.hybrid_df2_active() || engine.batch_df2_active()) &&
            engine.max_window() > 1 && !lines.has_waiting()) {
            const size_t b = which[0];
            Slot& sl = slots[b];
            sl.df2_draft_n = 0;
            const int seq = (int) b + 1;
            const int most = std::min(engine.max_window(), (int) strata::spec::DraftPolicy::kMaxT);
            if (!sl.stop && (sl.max_new - sl.produced) >= 2 &&
                (long long) sl.held.size() + most + 1 <= engine.max_context()) {
                // The remaining slot now decodes outside the batch step.
                flush_batch_decode_window(true);
                if (solo_df2.slot != (int) b) {
                    flush_solo_df2_decode_window(true);
                    solo_df2.reset((int) b, most);
                }
                if (ss.trace_events && !df2_dec_open) {
                    df2_dec_open = true;
                    df2_dec_t0 = Clock::now();
                    df2_dec_st0 = engine.stats();
                }
                struct RestoreBound {
                    strata::poly::Engine& e;
                    ~RestoreBound() {
                        try { e.bind(0); } catch (...) {}
                    }
                } restore_bound{engine};
                engine.bind(seq);

                const Clock::time_point round = Clock::now();
                Sampler& sp = samplers[b];
                const char* fin = nullptr;
                auto emit_tok = [&](int32_t tok) -> bool {
                    ++sl.produced;
                    std::printf("BT %zu %d\n", b, (int) tok);
                    fin = ss.is_eos(tok) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                        : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
                    if (fin) {
                        sl.active = false;
                        sl.grammar.reset();
                    }
                    return fin == nullptr;
                };
                auto pick_eval = [&]() -> int32_t {
                    if (on_card) {
                        const int32_t g = engine.picked(0);
                        if (!sl.grammar || sl.grammar->try_accept_greedy(g)) return g;
                        const int32_t* gmask = sl.grammar->next_bitmask();
                        const int32_t tok =
                            (int32_t) sp.pick(engine.logits_picked(), engine.n_vocab(), sl.s, sl.held, sl.rng, gmask);
                        sl.grammar->accept(tok);
                        return tok;
                    }
                    const int32_t* gmask = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                    const int32_t tok =
                        (int32_t) sp.pick(engine.logits(), engine.n_vocab(), sl.s, sl.held, sl.rng, gmask);
                    if (sl.grammar) sl.grammar->accept(tok);
                    return tok;
                };
                auto pick_row = [&](int row, bool& overridden) -> int32_t {
                    if (on_card) {
                        const int32_t g = engine.picked(row);
                        if (!sl.grammar || sl.grammar->try_accept_greedy(g)) return g;
                        overridden = true;
                        const int32_t* gmask = sl.grammar->next_bitmask();
                        const int32_t tok = (int32_t) sp.pick(engine.logits_of_picked(row), engine.n_vocab(), sl.s,
                                                              sl.held, sl.rng, gmask);
                        sl.grammar->accept(tok);
                        return tok;
                    }
                    const int32_t* gmask = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                    const int32_t tok =
                        (int32_t) sp.pick(engine.logits_of(row), engine.n_vocab(), sl.s, sl.held, sl.rng, gmask);
                    if (sl.grammar) sl.grammar->accept(tok);
                    return tok;
                };

                try {
                    if (engine.df2_needs_seed()) {
                        solo_df2.prefetched = false;
                        engine.clear_fused_draft();
                        if (on_card) engine.eval_picks(sl.grammar != nullptr);
                        engine.eval(&sl.next, 1, true);
                        sl.held.push_back(sl.next);
                        const int32_t t = pick_eval();
                        emit_tok(t);
                        sl.next = t;
                        if (ss.trace_events) {
                            ++df2_dec_tokens;
                            ++df2_dec_steps;
                            flush_solo_df2_decode_window(fin != nullptr);
                        }
                        if (fin) emit_bdone(b, sl, fin);
                        std::fflush(stdout);
                        maybe_emit_cache();
                        return true;
                    }

                    int32_t w[strata::spec::DraftPolicy::kMaxT], d[strata::spec::DraftPolicy::kMaxT];
                    float dp[strata::spec::DraftPolicy::kMaxT];
                    const bool use_dcut = Guesses::dcut_enabled();
                    const int64_t solo_swaps0 = engine.stats().swapped_experts;
                    const bool ask = solo_df2.guesses.begin(/*blocks=*/true, solo_df2.policy, /*at_once=*/true);
                    const auto count = [&](int in, int n, bool fused = false) {
                        const bool warmup = engine.stats().swapped_experts > solo_swaps0;
                        return solo_df2.guesses.end(in, n, ms_since(round), engine.took_record(), fused, warmup);
                    };
                    const bool have_prefetched = solo_df2.prefetched && solo_df2.prefetched_anchor == sl.next &&
                                                 solo_df2.prefetched_pos == engine.pos() && engine.fused_draft_ready();
                    solo_df2.prefetched = false;

                    strata::spec::DraftPolicy::Pick use = solo_df2.policy.choose(1, 0, 0);
                    int dcut_sent = 0;
                    if (ask) {
                        const int max_d = most - 1;
                        int n_d = 0;
                        if (engine.is_dmtp_active() && max_d > 0) {
                            d[0] = engine.draft(sl.next, 0, &dp[0]);
                            const int avail = std::min(max_d, engine.block_drafts());
                            for (int i = 1; i < avail; ++i) {
                                d[i] = engine.block_token(i);
                                dp[i] = engine.block_prob(i);
                            }
                            n_d = avail;
                        } else if (use_dcut && max_d > 0) {
                            double ask_ms = 0.0;
                            int avail = 0;
                            if (have_prefetched && solo_df2.guesses.has_ask_ms()) {
                                avail = std::min(max_d, engine.block_drafts());
                                for (int i = 0; i < avail; ++i) {
                                    d[i] = engine.block_token(i);
                                    dp[i] = engine.block_prob(i);
                                }
                            } else {
                                const Clock::time_point asked_at = Clock::now();
                                d[0] = engine.draft(sl.next, 0, &dp[0]);
                                ask_ms = ms_since(asked_at);
                                avail = std::min(max_d, engine.block_drafts());
                                for (int i = 1; i < avail; ++i) {
                                    d[i] = engine.block_token(i);
                                    dp[i] = engine.block_prob(i);
                                }
                            }
                            n_d = solo_df2.guesses.choose_block(dp, avail, ask_ms);
                            dcut_sent = n_d;
                        } else if (have_prefetched && solo_df2.guesses.has_ask_ms()) {
                            const int avail = std::min(max_d, engine.block_drafts());
                            for (int i = 0; i < avail && solo_df2.guesses.wants(n_d); ++i) {
                                d[n_d] = engine.block_token(i);
                                if (!solo_df2.guesses.takes(n_d, engine.block_prob(i), 0.0)) break;
                                ++n_d;
                            }
                        } else {
                            for (int32_t from = sl.next; n_d < max_d && solo_df2.guesses.wants(n_d); from = d[n_d++]) {
                                float p = 0.f;
                                const Clock::time_point asked_at = Clock::now();
                                d[n_d] = engine.draft(from, n_d, &p);
                                if (!solo_df2.guesses.takes(n_d, p, ms_since(asked_at))) break;
                            }
                        }
                        use = solo_df2.policy.choose(1 + n_d, 0, 0);
                    }
                    const int max_t = (int) std::min<int64_t>(
                        {(int64_t) use.t, sl.max_new - sl.produced,
                         (int64_t) engine.max_context() - (int64_t) sl.held.size() - 1});
                    use.t = std::max(1, max_t);
                    if (sl.grammar && sl.grammar->active() && use.t > 1) {
                        use.t = 1 + sl.grammar->prune_drafts(d, use.t - 1);
                    }

                    if (use.t == 1) {
                        engine.clear_fused_draft();
                        if (on_card) engine.eval_picks(sl.grammar != nullptr);
                        engine.eval(&sl.next, 1, true);
                        sl.held.push_back(sl.next);
                        const int32_t t = pick_eval();
                        emit_tok(t);
                        sl.next = t;
                        solo_df2.policy.observe(false, 1, 0, 0, count(1, 1));
                        if (ss.trace_events) {
                            ++df2_dec_tokens;
                            ++df2_dec_steps;
                            flush_solo_df2_decode_window(fin != nullptr);
                        }
                        if (fin) emit_bdone(b, sl, fin);
                        std::fflush(stdout);
                        maybe_emit_cache();
                        return true;
                    }

                    w[0] = sl.next;
                    std::copy(d, d + use.t - 1, w + 1);
                    if (on_card) {
                        engine.eval_picks(sl.grammar != nullptr);
                        const bool can_fuse_grammar = !sl.grammar || sl.grammar->can_fuse_window(w, use.t);
                        if (can_fuse_grammar && engine.can_fuse_draft() &&
                            engine.pos() + use.t + engine.draft_block_cap() <= engine.max_context() &&
                            sl.produced + use.t < sl.max_new) {
                            engine.fuse_draft_next();
                        }
                    }
                    engine.window(w, use.t);
                    sl.held.push_back(w[0]);
                    int kept_n = 1;
                    int right = 0;
                    bool any_override = false;
                    int32_t t = pick_row(0, any_override);
                    bool more = emit_tok(t);
                    while (more && kept_n < use.t && t == w[kept_n]) {
                        sl.held.push_back(t);
                        t = pick_row(kept_n, any_override);
                        ++right;
                        ++kept_n;
                        more = emit_tok(t);
                    }
                    sl.next = t;
                    engine.keep(kept_n);
                    if (any_override) engine.clear_fused_draft();

                    const int acc_step = right + (more ? 0 : (kept_n < use.t && t == w[kept_n] ? 1 : 0));
                    sl.drafts_off += use.t - 1;
                    sl.drafts_acc += acc_step;
                    if (use_dcut && dcut_sent > 0) solo_df2.guesses.observe_block(use.t - 1, right);
                    solo_df2.policy.observe(false, use.t, right, 0,
                                            count(use.t, kept_n, engine.fused_draft_ready()));
                    if (more && engine.fused_draft_ready()) {
                        solo_df2.prefetched = true;
                        solo_df2.prefetched_anchor = t;
                        solo_df2.prefetched_pos = engine.pos();
                    }
                    if (ss.trace_events) {
                        df2_dec_tokens += kept_n;
                        ++df2_dec_steps;
                        df2_dec_doff += use.t - 1;
                        df2_dec_dacc += acc_step;
                        flush_solo_df2_decode_window(fin != nullptr);
                    }
                    if (fin) emit_bdone(b, sl, fin);
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                } catch (const strata::poly::BasinKvBlockLost& e) {
                    flush_solo_df2_decode_window(true);
                    engine.abandon_pending();   // a window keep() did not settle: the slot starts again
                    lost(e, seq0_busy);
                    if (slots[b].active || !slots[b].held.empty()) end_slot(b);   // in no known state
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                } catch (const strata::poly::BasinKvPoolExhausted& e) {
                    flush_solo_df2_decode_window(true);
                    std::fprintf(stderr, "strata-poly: batch-df2: %s; slot %zu starts again\n", e.what(), b);
                    engine.abandon_pending();
                    end_slot(b);
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                } catch (const strata::poly::KvFull& e) {
                    flush_solo_df2_decode_window(true);
                    if (engine.basinkv_paged()) {
                        // (paged: keep() may have failed half way) the slot starts again
                        std::fprintf(stderr, "strata-poly: batch-df2: %s; slot %zu starts again\n", e.what(), b);
                        engine.abandon_pending();
                        end_slot(b);
                        std::fflush(stdout);
                        maybe_emit_cache();
                        return true;
                    }
                    std::fprintf(stderr, "strata-poly: batch-df2: %s; ending slot %zu\n", e.what(), b);
                    emit_bdone(b, sl, "length");
                    sl.active = false;
                    sl.grammar.reset();
                    solo_df2.prefetched = false;
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                } catch (const std::exception& e) {
                    flush_solo_df2_decode_window(true);
                    if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                    std::fprintf(stderr, "strata-poly: batch-df2: %s\n", e.what());
                    std::printf("ERR %s\n", e.what());
                    std::fflush(stdout);
                    return false;
                }
            }
        }
        solo_df2.prefetched = false;
        flush_solo_df2_decode_window(true);
        if (ss.trace_events && !bdec_open) {
            bdec_open = true;
            bdec_t0 = Clock::now();
            bdec_st0 = engine.stats();
        }
#if defined(STRATA_GPU_METAL)
        // Multi-slot batched DFlash2 concurrent speculation (Metal): draft k tokens per active slot in one
        // batched drafter pass, verify all slots in one step_multi() pass (RO-GDN + grouped 256-expert MoE +
        // batched sparse QSA), and commit accepted runs via keep_step_multi() with 100% T=0 bit-exact parity.
        if (which.size() >= 2 && which.size() <= (size_t) strata::poly::DFlash2Drafter::kMaxBatchSlots &&
            engine.batch_df2_active()) {
            const int c = (int) which.size();
            static const int env_batch_df2_k = [] {
                const char* v = std::getenv("STRATA_METAL_BATCH_DF2_K");
                return (v && *v) ? std::atoi(v) : -1;
            }();
            const int max_row_k = std::max(0, (engine.step_rows_alone() / c) - 1);
            const int max_blk_k = std::max(0, engine.draft_block_cap() - 1);
            // Prefer native 1-layer --batch-mtp when active (keeps R <= 8 single-pass dense & LM head);
            // fall back to multi-slot DFlash2 (R <= 16 ladder) when native MTP is absent/off or explicitly forced.
            const int default_k = guessing ? 0 : ((c == 2) ? 3 : (c <= 5) ? 2 : 1);
            const int k_want = env_batch_df2_k >= 0 ? env_batch_df2_k : default_k;
            const int k_batch = std::min({k_want, max_row_k, max_blk_k, strata::poly::DFlash2Drafter::kMaxDrafts});
            if (k_batch >= 1) {
                constexpr int kStride = strata::poly::DFlash2Drafter::kMaxDrafts;
                std::vector<int> multi_n_drafts(which.size(), 0);
                std::vector<int32_t> multi_drafts(which.size() * (size_t) kStride, 0);
                std::vector<int> d_seqs;
                std::vector<int32_t> d_feed;
                std::vector<size_t> d_idx;
                int max_req_k = 0;
                for (size_t i = 0; i < which.size(); ++i) {
                    const Slot& sl = slots[which[i]];
                    if (sl.stop) continue;
                    const int64_t rem_new = sl.max_new - sl.produced - 1;
                    const int64_t rem_ctx = (int64_t) engine.max_context() - (int64_t) sl.held.size() - 2;
                    const int sk = (int) std::min<int64_t>({(int64_t) k_batch, rem_new, rem_ctx});
                    if (sk >= 1) {
                        multi_n_drafts[i] = sk;
                        d_seqs.push_back(seqs[i]);
                        d_feed.push_back(feed[i]);
                        d_idx.push_back(i);
                        if (sk > max_req_k) max_req_k = sk;
                    }
                }
                if (max_req_k >= 1 && !d_seqs.empty()) {
                    try {
                        std::vector<int32_t> d_out(d_seqs.size() * (size_t) max_req_k, 0);
                        engine.draft_batch_slots(d_seqs.data(), d_feed.data(), (int) d_seqs.size(), max_req_k,
                                                 d_out.data(), nullptr);
                        for (size_t j = 0; j < d_idx.size(); ++j) {
                            const size_t idx = d_idx[j];
                            int sk = multi_n_drafts[idx];
                            int32_t* dst = multi_drafts.data() + idx * (size_t) kStride;
                            std::memcpy(dst, d_out.data() + j * (size_t) max_req_k, (size_t) sk * sizeof(int32_t));
                            Slot& sl = slots[which[idx]];
                            if (sl.grammar && sl.grammar->active() && sk > 0) {
                                sk = sl.grammar->prune_drafts(dst, sk);
                                multi_n_drafts[idx] = sk;
                            }
                        }
                        if (on_card) engine.step_picks(any_grammar);
                        engine.step_multi(seqs.data(), feed.data(), (int) seqs.size(), multi_drafts.data(),
                                          multi_n_drafts.data(), kStride);
                    } catch (const strata::poly::KvFull& e) {
                        std::fprintf(stderr, "strata-poly: batch-df2: %s; the step's %zu answers end here\n",
                                     e.what(), which.size());
                        flush_batch_decode_window(true);
                        for (size_t b : which) {
                            Slot& sl = slots[b];
                            emit_bdone(b, sl, "length");
                            sl.active = false;
                            sl.grammar.reset();
                        }
                        std::fflush(stdout);
                        maybe_emit_cache();
                        return true;
                    } catch (const std::exception& e) {
                        if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                        flush_batch_decode_window(true);
                        std::fprintf(stderr, "strata-poly: batch-df2: %s\n", e.what());
                        std::printf("ERR %s\n", e.what());
                        std::fflush(stdout);
                        return false;
                    }

                    kept.assign(which.size(), 1);
                    row_of.resize(which.size());
                    for (size_t i = 0, row = 0; i < which.size(); ++i) {
                        slots[which[i]].held.push_back(feed[i]);
                        row_of[i] = (int) row;
                        row += (size_t) (1 + multi_n_drafts[i]);
                    }
                    constexpr int kMaxEmit = kStride + 1;
                    std::vector<int32_t> out_toks(which.size() * (size_t) kMaxEmit, -1);
                    std::vector<int> out_cnt(which.size(), 0);
                    std::vector<int> out_acc(which.size(), 0);
                    std::exception_ptr pick_err;
                    std::mutex pick_err_mu;
                    engine.on_threads((int) which.size(), [&](int i) {
                        try {
                            Slot& sl = slots[which[(size_t) i]];
                            Sampler& sp = samplers[which[(size_t) i]];
                            const int r0 = row_of[(size_t) i];
                            const int nd = multi_n_drafts[(size_t) i];
                            const int32_t* dr = multi_drafts.data() + (size_t) i * (size_t) kStride;
                            int32_t* dst = out_toks.data() + (size_t) i * (size_t) kMaxEmit;
                            const auto pick_and_accept = [&](int row) -> int32_t {
                                if (on_card) {
                                    const int32_t g = engine.picked(row);
                                    if (!sl.grammar || sl.grammar->try_accept_greedy(g)) return g;
                                    const int32_t* m = sl.grammar->next_bitmask();
                                    const int32_t tok = (int32_t) sp.pick(engine.logits_of_picked(row),
                                                                          engine.n_vocab(), sl.s, sl.held, sl.rng, m);
                                    sl.grammar->accept(tok);
                                    return tok;
                                }
                                const int32_t* m = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                                const int32_t tok = (int32_t) sp.pick(engine.logits_of(row), engine.n_vocab(), sl.s,
                                                                      sl.held, sl.rng, m);
                                if (sl.grammar) sl.grammar->accept(tok);
                                return tok;
                            };
                            const bool lev = ss.leviathan && !on_card && sl.s.temperature > 0.f;
                            int pushed = 0;
                            int cnt = 0;
                            int acc = 0;
                            for (int j = 0; j <= nd; ++j) {
                                int32_t t = 0;
                                bool accepted = false;
                                if (lev && j < nd) {
                                    const int32_t* mask = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                                    accepted = sp.verify_leviathan(engine.logits_of(r0 + j), engine.n_vocab(), sl.s,
                                                                   sl.held, sl.rng, dr[j], nullptr, nullptr, 0, t, mask);
                                    if (sl.grammar) sl.grammar->accept(t);
                                } else {
                                    t = pick_and_accept(r0 + j);
                                    accepted = (j < nd && dr[j] == t);
                                }
                                dst[cnt++] = t;
                                const bool ends_here = ss.is_eos(t) || sl.stop ||
                                                       (sl.produced + (int64_t) cnt >= sl.max_new) ||
                                                       ((long long) sl.held.size() + 2 > engine.max_context());
                                if (accepted) ++acc;
                                if (!accepted || ends_here || j >= nd) break;
                                sl.held.push_back(t);
                                ++pushed;
                            }
                            for (int p = 0; p < pushed; ++p) sl.held.pop_back();
                            out_cnt[(size_t) i] = cnt;
                            out_acc[(size_t) i] = acc;
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(pick_err_mu);
                            if (!pick_err) pick_err = std::current_exception();
                        }
                    });
                    if (pick_err) {
                        engine.abandon_pending();
                        flush_batch_decode_window(true);
                        try {
                            std::rethrow_exception(pick_err);
                        } catch (const std::exception& e) {
                            if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                            std::fprintf(stderr, "strata-poly: batch-df2: %s\n", e.what());
                            std::printf("ERR %s\n", e.what());
                        } catch (...) {
                            std::fprintf(stderr, "strata-poly: batch-df2: unknown error during token pick\n");
                            std::printf("ERR unknown error during token pick\n");
                        }
                        std::fflush(stdout);
                        return false;
                    }
                    for (size_t i = 0; i < which.size(); ++i) {
                        Slot& sl = slots[which[i]];
                        sl.drafts_off += (uint64_t) multi_n_drafts[i];
                        const auto emit = [&](int32_t t) {
                            ++sl.produced;
                            std::printf("BT %zu %d\n", which[i], (int) t);
                            const char* fin = ss.is_eos(t) ? "stop" : sl.stop ? "cancel"
                                            : sl.produced >= sl.max_new ? "length"
                                            : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
                            if (fin) {
                                emit_bdone(which[i], sl, fin);
                                sl.active = false;
                                sl.grammar.reset();
                            }
                            return fin == nullptr;
                        };
                        const int cnt = out_cnt[i];
                        const int32_t* src = out_toks.data() + i * (size_t) kMaxEmit;
                        int32_t last_t = src[0];
                        kept[i] = 1;
                        for (int j = 0; j < cnt; ++j) {
                            if (j > 0) {
                                sl.held.push_back(src[j - 1]);
                                kept[i] = j + 1;
                                ++sl.drafts_acc;
                            }
                            last_t = src[j];
                            if (!emit(last_t)) break;
                        }
                        sl.next = last_t;
                    }
                    if (ss.trace_events) {
                        ++bdec_steps;
                        bdec_slots_max = std::max(bdec_slots_max, (int) which.size());
                        for (size_t i = 0; i < which.size(); ++i) {
                            bdec_tokens += kept[i];
                            bdec_drafts_off += (uint64_t) multi_n_drafts[i];
                            bdec_drafts_acc += (uint64_t) out_acc[i];
                        }
                    }
                    try {
                        engine.keep_step_multi(kept.data());
                    } catch (const std::exception& e) {
                        if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                        flush_batch_decode_window(true);
                        std::fprintf(stderr, "strata-poly: batch-df2: %s\n", e.what());
                        std::printf("ERR %s\n", e.what());
                        std::fflush(stdout);
                        return false;
                    }
                    drain_lost(seq0_busy);
                    if (ss.trace_events) flush_batch_decode_window(!writing());
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                }
            }
        }
#elif !defined(STRATA_GPU_SYCL)
        // Native batched DFlash2 multi-slot verify + fixed-graph {2,4,6,8} prefix bucketing (CUDA/HIP).
        if (which.size() >= 2 && engine.batch_df2_active() && !guessing &&
            (int) which.size() <= strata::poly::DFlash2Drafter::kMaxBatchSlots) {
            static const strata::poly::PolyDf2BucketConfig kDf2BucketCfg =
                strata::poly::parse_poly_df2_buckets(std::getenv("STRATA_POLY_BATCH_DF2_BUCKETS"), /*default_on=*/true);
            const bool use_fixed_graph = strata::poly::poly_batch_fixed_graph_enabled();
            const int n_act = (int) which.size();
            std::vector<size_t> idle_pad;
            if (use_fixed_graph) {
                idle_pad.reserve(slots.size());
                for (size_t b = 0; b < slots.size(); ++b) {
                    if (!slots[b].active && slots[b].held.empty()) idle_pad.push_back(b);
                }
            }
            const int target_p =
                use_fixed_graph
                    ? strata::poly::poly_df2_prefix_bucket(n_act - 1, (int) slots.size(), n_act, /*min_active=*/2, 1)
                    : 0;
            const int P = (target_p > n_act && (target_p - n_act) <= (int) idle_pad.size() &&
                           target_p <= strata::poly::DFlash2Drafter::kMaxBatchSlots)
                              ? target_p
                              : n_act;
            const int block_cap = std::max(0, engine.batch_df2_block_size() - 1);
            const int max_rows = engine.batch_df2_max_rows();
            int W = strata::poly::poly_df2_bucket_extra(kDf2BucketCfg, P, block_cap, block_cap, block_cap, max_rows);
            if (W > 0 && P > 0) {
                for (size_t b : which) {
                    const int64_t room = engine.max_context() - (int64_t) slots[b].held.size() - 1;
                    if (room < 1 + W) W = std::max(0, (int) room - 1);
                }
            }
            if (W > 0) {
                // Pre-draft any ready active slot whose draft buffer is empty (first batch step after admit or solo).
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_seqs{};
                std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_anc{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_pos0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_nnew{};
                std::array<size_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_b{};
                int n_pre = 0;
                for (int i = 0; i < n_act; ++i) {
                    const size_t b = which[(size_t) i];
                    const int seq = (int) b + 1;
                    if (slots[b].df2_draft_n < W && engine.batch_df2_slot_ready(seq)) {
                        pre_seqs[(size_t) n_pre] = seq;
                        pre_anc[(size_t) n_pre] = slots[b].next;
                        pre_pos0[(size_t) n_pre] = (int64_t) slots[b].held.size();
                        pre_nnew[(size_t) n_pre] = 0;
                        pre_b[(size_t) n_pre] = b;
                        ++n_pre;
                    }
                }
                if (n_pre > 0) {
                    std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots * strata::poly::DFlash2Drafter::kMaxDrafts>
                        pre_d{};
                    std::array<float, strata::poly::DFlash2Drafter::kMaxBatchSlots * strata::poly::DFlash2Drafter::kMaxDrafts>
                        pre_p{};
                    if (engine.draft_batch_df2(pre_seqs.data(), pre_anc.data(), pre_pos0.data(), pre_nnew.data(), n_pre,
                                               W, pre_d.data(), pre_p.data(), false, nullptr)) {
                        for (int j = 0; j < n_pre; ++j) {
                            Slot& sl = slots[pre_b[(size_t) j]];
                            for (int d = 0; d < W; ++d) {
                                sl.df2_draft[(size_t) d] =
                                    pre_d[(size_t) j * strata::poly::DFlash2Drafter::kMaxDrafts + (size_t) d];
                                sl.df2_prob[(size_t) d] =
                                    pre_p[(size_t) j * strata::poly::DFlash2Drafter::kMaxDrafts + (size_t) d];
                            }
                            sl.df2_draft_n = W;
                        }
                    }
                }

                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_seqs{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_counts{};
                std::array<uint8_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_pad{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_first{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_pos0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_eff_w{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_kept{};
                std::vector<int32_t> b_toks((size_t) P * (size_t) (1 + W), 0);
                for (int i = 0; i < n_act; ++i) {
                    const size_t b = which[(size_t) i];
                    Slot& sl = slots[b];
                    int eff_w = std::min(W, sl.df2_draft_n);
                    if (eff_w > 0 && sl.grammar && sl.grammar->active()) {
                        eff_w = sl.grammar->prune_drafts(sl.df2_draft.data(), eff_w);
                    }
                    b_seqs[(size_t) i] = (int) b + 1;
                    b_counts[(size_t) i] = 1 + W;
                    b_pad[(size_t) i] = 0;
                    b_first[(size_t) i] = i * (1 + W);
                    b_pos0[(size_t) i] = (int64_t) sl.held.size();
                    b_eff_w[(size_t) i] = eff_w;
                    b_toks[(size_t) b_first[(size_t) i]] = sl.next;
                    for (int d = 0; d < W; ++d) {
                        b_toks[(size_t) (b_first[(size_t) i] + 1 + d)] =
                            (d < eff_w) ? sl.df2_draft[(size_t) d] : 0;
                    }
                }
                for (int i = n_act; i < P; ++i) {
                    b_seqs[(size_t) i] = (int) idle_pad[(size_t) (i - n_act)] + 1;
                    b_counts[(size_t) i] = 1 + W;
                    b_pad[(size_t) i] = 1;
                    b_first[(size_t) i] = i * (1 + W);
                    b_pos0[(size_t) i] = 0;
                    b_eff_w[(size_t) i] = 0;
                    b_kept[(size_t) i] = 0;
                }

                bool reclaimed_df2 = false;
            retry_step_df2:
                try {
                    if (on_card) engine.step_picks(any_grammar);
                    engine.step_batch(b_seqs.data(), b_toks.data(), b_counts.data(), P, b_pad.data());
                } catch (const strata::poly::BasinKvBlockLost& e) {
                    flush_batch_decode_window(true);
                    if (!e.before_change) engine.abandon_pending();
                    lost(e, seq0_busy);
                    for (size_t b : which) {
                        if (!e.before_change) {
                            end_slot(b);
                        } else if (slots[b].active) {
                            Slot& sl = slots[b];
                            emit_bdone(b, sl, "length");
                            sl.active = false;
                            sl.df2_draft_n = 0;
                            sl.grammar.reset();
                        }
                    }
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                } catch (const strata::poly::KvFull& e) {
                    if (engine.basinkv_paged() && !reclaimed_df2) {
                        reclaimed_df2 = true;
                        size_t freed = 0;
                        for (size_t b = 0; b < slots.size(); ++b) {
                            if (!slots[b].active && !slots[b].held.empty()) {
                                slots[b] = Slot{};
                                engine.bind((int) b + 1);
                                engine.reset();
                                ++freed;
                            }
                        }
                        engine.bind(0);
                        if (freed > 0) goto retry_step_df2;
                    }
                    std::fprintf(stderr, "strata-poly: batch-df2: %s; the step's %zu answers end here\n",
                                 e.what(), which.size());
                    flush_batch_decode_window(true);
                    for (size_t b : which) {
                        Slot& sl = slots[b];
                        emit_bdone(b, sl, "length");
                        sl.active = false;
                        sl.df2_draft_n = 0;
                        sl.grammar.reset();
                    }
                    if (engine.basinkv_paged()) bind0();
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                } catch (const strata::poly::BasinKvPoolExhausted& e) {
                    flush_batch_decode_window(true);
                    std::fprintf(stderr, "strata-poly: batch-df2: %s; the step's %zu answers end here\n",
                                 e.what(), which.size());
                    engine.abandon_pending();
                    for (size_t b : which) end_slot(b);
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                } catch (const std::exception& e) {
                    if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                    flush_batch_decode_window(true);
                    std::fprintf(stderr, "strata-poly: batch-df2: %s\n", e.what());
                    std::printf("ERR %s\n", e.what());
                    std::fflush(stdout);
                    return false;
                }

                // Per-slot verify (parallel across slots for non-greedy/grammar, direct for fast greedy).
                struct VerifyRes {
                    std::array<int32_t, strata::poly::DFlash2Drafter::kMaxDrafts + 1> toks{};
                    int n_toks = 0;
                    int kept = 1;
                    int acc = 0;
                    const char* fin = nullptr;
                };
                std::array<VerifyRes, strata::poly::DFlash2Drafter::kMaxBatchSlots> vres{};
                std::exception_ptr pick_err_df2;
                std::mutex pick_err_mu_df2;
                auto verify_one = [&](int i) {
                    try {
                        Slot& sl = slots[which[(size_t) i]];
                        Sampler& sp = samplers[which[(size_t) i]];
                        VerifyRes& vr = vres[(size_t) i];
                        const int row0 = b_first[(size_t) i];
                        const int eff_w = b_eff_w[(size_t) i];
                        sl.held.push_back(b_toks[(size_t) row0]);
                        const auto pick_and_accept = [&](int row) -> int32_t {
                            if (on_card) {
                                const int32_t g = engine.picked(row);
                                if (!sl.grammar || sl.grammar->try_accept_greedy(g)) return g;
                                const int32_t* m = sl.grammar->next_bitmask();
                                const int32_t tok = (int32_t) sp.pick(engine.logits_of_picked(row), engine.n_vocab(),
                                                                      sl.s, sl.held, sl.rng, m);
                                sl.grammar->accept(tok);
                                return tok;
                            }
                            const int32_t* m = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                            const int32_t tok = (int32_t) sp.pick(engine.logits_of(row), engine.n_vocab(), sl.s,
                                                                  sl.held, sl.rng, m);
                            if (sl.grammar) sl.grammar->accept(tok);
                            return tok;
                        };
                        auto finish_check = [&](int32_t t, long long prod) -> const char* {
                            return ss.is_eos(t) ? "stop" : sl.stop ? "cancel" : prod >= sl.max_new ? "length"
                                   : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
                        };
                        const bool lev = ss.leviathan && !on_card && sl.s.temperature > 0.f;
                        int k = 0;
                        int kept_n = 1;
                        int right = 0;
                        long long prod = sl.produced;
                        int32_t t = 0;
                        while (true) {
                            const bool have_draft = (k < eff_w);
                            bool matched = false;
                            if (lev && have_draft) {
                                const int32_t* m = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                                matched = sp.verify_leviathan(engine.logits_of(row0 + k), engine.n_vocab(), sl.s,
                                                              sl.held, sl.rng, b_toks[(size_t) (row0 + k + 1)],
                                                              nullptr, nullptr, 0, t, m);
                                if (sl.grammar) sl.grammar->accept(t);
                            } else {
                                t = pick_and_accept(row0 + k);
                                matched = have_draft && (t == b_toks[(size_t) (row0 + k + 1)]);
                            }
                            vr.toks[(size_t) vr.n_toks++] = t;
                            ++prod;
                            vr.fin = finish_check(t, prod);
                            if (vr.fin) {
                                if (matched) ++right;
                                break;
                            }
                            if (!matched) break;
                            ++right;
                            sl.held.push_back(t);
                            ++kept_n;
                            ++k;
                        }
                        vr.kept = kept_n;
                        vr.acc = right;
                        sl.next = t;
                        sl.produced = prod;
                        sl.drafts_off += eff_w;
                        sl.drafts_acc += right;
                        sl.df2_draft_n = 0;
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(pick_err_mu_df2);
                        if (!pick_err_df2) pick_err_df2 = std::current_exception();
                    }
                };
                if (on_card && !any_grammar) {
                    for (int i = 0; i < n_act; ++i) verify_one(i);
                } else {
                    engine.on_threads(n_act, verify_one);
                }
                if (pick_err_df2) {
                    flush_batch_decode_window(true);
                    engine.abandon_pending();
                    try {
                        std::rethrow_exception(pick_err_df2);
                    } catch (const std::exception& e) {
                        if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                        std::fprintf(stderr, "strata-poly: batch-df2: %s\n", e.what());
                        std::printf("ERR %s\n", e.what());
                    } catch (...) {
                        std::fprintf(stderr, "strata-poly: batch-df2: unknown error during token pick\n");
                        std::printf("ERR unknown error during token pick\n");
                    }
                    std::fflush(stdout);
                    return false;
                }

                for (int i = 0; i < n_act; ++i) {
                    const size_t b = which[(size_t) i];
                    Slot& sl = slots[b];
                    const VerifyRes& vr = vres[(size_t) i];
                    b_kept[(size_t) i] = vr.kept;
                    for (int j = 0; j < vr.n_toks; ++j) std::printf("BT %zu %d\n", b, (int) vr.toks[(size_t) j]);
                    if (vr.fin) {
                        emit_bdone(b, sl, vr.fin);
                        sl.active = false;
                        sl.df2_draft_n = 0;
                        sl.grammar.reset();
                    }
                }
                if (ss.trace_events) {
                    ++bdec_steps;
                    bdec_slots_max = std::max(bdec_slots_max, n_act);
                    for (int i = 0; i < n_act; ++i) {
                        bdec_tokens += vres[(size_t) i].n_toks;
                        bdec_drafts_off += b_eff_w[(size_t) i];
                        bdec_drafts_acc += vres[(size_t) i].acc;
                    }
                }
                try {
                    engine.keep_step_batch(b_kept.data());
                } catch (const std::exception& e) {
                    if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                    flush_batch_decode_window(true);
                    if (paged_error(e)) {
                        std::fprintf(stderr, "strata-poly: batch-df2: %s; the step's %zu sequences start again\n",
                                     e.what(), which.size());
                        engine.abandon_pending();
                        if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e))
                            lost(*bl, seq0_busy);
                        for (size_t b : which) end_slot(b);
                        std::fflush(stdout);
                        maybe_emit_cache();
                        return true;
                    }
                    std::fprintf(stderr, "strata-poly: batch-df2: %s\n", e.what());
                    std::printf("ERR %s\n", e.what());
                    std::fflush(stdout);
                    return false;
                }

                // Post-step batched DFlash2 context update + draft for all continuing active slots.
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_seqs{};
                std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_anc{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_pos0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_nnew{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_first{};
                std::array<size_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_b{};
                int n_post = 0;
                for (int i = 0; i < n_act; ++i) {
                    const size_t b = which[(size_t) i];
                    const Slot& sl = slots[b];
                    if (sl.active && !sl.stop && sl.produced < sl.max_new &&
                        (long long) sl.held.size() + 2 <= engine.max_context()) {
                        post_seqs[(size_t) n_post] = b_seqs[(size_t) i];
                        post_anc[(size_t) n_post] = sl.next;
                        post_pos0[(size_t) n_post] = b_pos0[(size_t) i];
                        post_nnew[(size_t) n_post] = b_kept[(size_t) i];
                        post_first[(size_t) n_post] = b_first[(size_t) i];
                        post_b[(size_t) n_post] = b;
                        ++n_post;
                    }
                }
                if (n_post > 0) {
                    const int next_tp =
                        use_fixed_graph
                            ? strata::poly::poly_df2_prefix_bucket(n_post - 1, (int) slots.size(), n_post, 2, 1)
                            : 0;
                    const int next_p = (next_tp > n_post) ? next_tp : n_post;
                    int next_w =
                        (n_post >= 2)
                            ? strata::poly::poly_df2_bucket_extra(kDf2BucketCfg, next_p, block_cap, block_cap,
                                                                  block_cap, max_rows)
                            : 1;
                    if (next_w > 0) {
                        std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots *
                                                strata::poly::DFlash2Drafter::kMaxDrafts>
                            post_d{};
                        std::array<float, strata::poly::DFlash2Drafter::kMaxBatchSlots *
                                              strata::poly::DFlash2Drafter::kMaxDrafts>
                            post_p{};
                        if (engine.draft_batch_df2(post_seqs.data(), post_anc.data(), post_pos0.data(),
                                                   post_nnew.data(), n_post, next_w, post_d.data(), post_p.data(),
                                                   true, post_first.data())) {
                            for (int j = 0; j < n_post; ++j) {
                                Slot& sl = slots[post_b[(size_t) j]];
                                for (int d = 0; d < next_w; ++d) {
                                    sl.df2_draft[(size_t) d] =
                                        post_d[(size_t) j * strata::poly::DFlash2Drafter::kMaxDrafts + (size_t) d];
                                    sl.df2_prob[(size_t) d] =
                                        post_p[(size_t) j * strata::poly::DFlash2Drafter::kMaxDrafts + (size_t) d];
                                }
                                sl.df2_draft_n = next_w;
                            }
                        }
                    }
                }

                drain_lost(seq0_busy);
                if (ss.trace_events) flush_batch_decode_window(!writing());
                std::fflush(stdout);
                maybe_emit_cache();
                return true;
            }
        }
#endif
        // --basinkv-pool-mib: a step the shared cold pool cannot take first gives it the blocks that finished slots
        // still hold for a later request (once), then ends the step's answers as below
        bool reclaimed = false;
    retry_step:
        try {
            if (guessing) {
                // #2005 batch MTP chain cap: only draft up to the slots the verify step can carry (and skip slots
                // already finishing on feed[i]), rotating fairly across active slots.
                guess.assign(seqs.size(), -1);
                const int row_budget = std::max(0, engine.step_rows_alone() - (int) seqs.size());
                const int cap = ss.batch_mtp_cap > 0 ? std::min(row_budget, ss.batch_mtp_cap) : row_budget;
                if (cap > 0 && !seqs.empty()) {
                    draft_seqs.clear();
                    draft_feed.clear();
                    draft_idx.clear();
                    const size_t n_act = seqs.size();
                    const size_t start = batch_mtp_rr % n_act;
                    for (size_t k = 0; k < n_act && (int) draft_seqs.size() < cap; ++k) {
                        const size_t idx = (start + k) % n_act;
                        const Slot& sl = slots[which[idx]];
                        if (sl.stop || sl.produced + 1 >= sl.max_new ||
                            (long long) sl.held.size() + 3 > engine.max_context())
                            continue;
                        draft_seqs.push_back(seqs[idx]);
                        draft_feed.push_back(feed[idx]);
                        draft_idx.push_back(idx);
                    }
                    if (!draft_seqs.empty()) {
                        draft_out.resize(draft_seqs.size());
                        engine.draft_many(draft_seqs.data(), draft_feed.data(), (int) draft_seqs.size(), draft_out.data());
                        for (size_t j = 0; j < draft_idx.size(); ++j) guess[draft_idx[j]] = draft_out[j];
                        batch_mtp_rr = (start + 1) % n_act;
                    }
                }
                for (size_t i = 0; i < which.size(); ++i) {
                    Slot& sl = slots[which[i]];
                    if (sl.grammar && sl.grammar->active() && guess[i] >= 0 &&
                        sl.grammar->prune_drafts(&guess[i], 1) == 0) {
                        guess[i] = -1;
                    }
                }
                if (on_card) engine.step_picks(any_grammar);
                engine.step(seqs.data(), feed.data(), (int) seqs.size(), guess.data());
            } else {
                if (on_card) engine.step_picks(any_grammar);
                engine.step(seqs.data(), feed.data(), (int) seqs.size());
            }
        } catch (const strata::poly::BasinKvBlockLost& e) {
            flush_batch_decode_window(true);
            if (!e.before_change) engine.abandon_pending();
            lost(e, seq0_busy);
            // Found before the step changed anything: the other slots keep their rows and their answers end
            // here (as for KvFull below).  Found inside the step: their sequences are in no known state.
            for (size_t b : which) {
                if (!e.before_change) {
                    end_slot(b);
                } else if (slots[b].active) {
                    Slot& sl = slots[b];
                    emit_bdone(b, sl, "length");
                    sl.active = false;
                    sl.grammar.reset();
                }
            }
            std::fflush(stdout);
            maybe_emit_cache();
            return true;
        } catch (const strata::poly::KvFull& e) {
            if (engine.basinkv_paged() && !reclaimed) {
                reclaimed = true;
                size_t freed = 0;
                for (size_t b = 0; b < slots.size(); ++b)
                    if (!slots[b].active && !slots[b].held.empty()) {
                        slots[b] = Slot{};
                        engine.bind((int) b + 1);
                        engine.reset();
                        ++freed;
                    }
                engine.bind(0);
                if (freed > 0) {
                    std::fprintf(stderr, "strata-poly: batch: %s; freed %zu finished slot(s) and tries the step again\n",
                                 e.what(), freed);
                    goto retry_step;
                }
            }
            // The attention caches could not grow for the step, and what they hold is as it was: the step's answers
            // end here, as at the end of the context, and the engine takes the next requests.
            std::fprintf(stderr, "strata-poly: batch: %s; the step's %zu answers end here\n", e.what(), which.size());
            flush_batch_decode_window(true);
            for (size_t b : which) {
                Slot& sl = slots[b];
                emit_bdone(b, sl, "length");
                sl.active = false;
                sl.grammar.reset();
            }
            if (engine.basinkv_paged()) bind0();   // (a throw may have left a slot's sequence bound)
            std::fflush(stdout);
            maybe_emit_cache();
            return true;
        } catch (const strata::poly::BasinKvPoolExhausted& e) {
            // The shared cold pool ran out inside the step (past its reservation): the step's sequences are in no
            // known state, so they start again empty and their answers end here.
            flush_batch_decode_window(true);
            std::fprintf(stderr, "strata-poly: batch: %s; the step's %zu answers end here\n", e.what(), which.size());
            engine.abandon_pending();
            for (size_t b : which) end_slot(b);
            std::fflush(stdout);
            maybe_emit_cache();
            return true;
        } catch (const std::exception& e) {
            if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
            flush_batch_decode_window(true);
            std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            return false;
        }
        kept.assign(which.size(), 1);
        row_of.resize(which.size());
        picked.resize(2 * which.size());
        for (size_t i = 0, row = 0; i < which.size(); ++i) {
            slots[which[i]].held.push_back(feed[i]);
            row_of[i] = (int) row;
            row += guessing && guess[i] >= 0 ? 2 : 1;
        }
        // whether a slot's answer ends with t, its next token
        const auto ends = [&](const Slot& sl, int32_t t) {
            return ss.is_eos(t) || sl.stop || sl.produced + 1 >= sl.max_new ||
                   (long long) sl.held.size() + 2 > engine.max_context();
        };
        // A slot's picks are its own (its sampler, history and generator), and a pick reads the whole vocabulary:
        // the CPU's threads take a slot each, where one thread took 1.1 ms of a 16-slot step.  A guess that is what
        // was picked has been through the model already, so the token after it is picked too, unless the answer ends
        // with the first; the token an answer ends with is shown and never fed, as without guesses.
        std::exception_ptr pick_err;
        std::mutex pick_err_mu;
        engine.on_threads((int) which.size(), [&](int i) {
            try {
                Slot& sl = slots[which[(size_t) i]];
                Sampler& sp = samplers[which[(size_t) i]];
                const auto pick_and_accept = [&](int row) -> int32_t {
                    if (on_card) {
                        const int32_t g = engine.picked(row);
                        if (!sl.grammar || sl.grammar->try_accept_greedy(g)) return g;
                        const int32_t* m = sl.grammar->next_bitmask();
                        const int32_t tok = (int32_t) sp.pick(engine.logits_of_picked(row), engine.n_vocab(), sl.s,
                                                              sl.held, sl.rng, m);
                        sl.grammar->accept(tok);
                        return tok;
                    }
                    const int32_t* m = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                    const int32_t tok =
                        (int32_t) sp.pick(engine.logits_of(row), engine.n_vocab(), sl.s, sl.held, sl.rng, m);
                    if (sl.grammar) sl.grammar->accept(tok);
                    return tok;
                };
                const bool lev =
                    ss.leviathan && !on_card && sl.s.temperature > 0.f && guessing && guess[(size_t) i] >= 0;
                int32_t t = 0;
                bool accepted = false;
                if (lev) {
                    const int32_t* mask1 = sl.grammar ? sl.grammar->next_bitmask() : nullptr;
                    accepted = sp.verify_leviathan(engine.logits_of(row_of[(size_t) i]), engine.n_vocab(), sl.s,
                                                   sl.held, sl.rng, guess[(size_t) i], nullptr, nullptr, 0, t, mask1);
                    if (sl.grammar) sl.grammar->accept(t);
                } else {
                    t = pick_and_accept(row_of[(size_t) i]);
                    accepted = guessing && guess[(size_t) i] == t;
                }
                picked[2 * (size_t) i] = t;
                picked[2 * (size_t) i + 1] = -1;
                if (!accepted || ends(sl, t)) return;
                sl.held.push_back(t);
                const int32_t t2 = pick_and_accept(row_of[(size_t) i] + 1);
                picked[2 * (size_t) i + 1] = t2;
                sl.held.pop_back();
            } catch (...) {
                std::lock_guard<std::mutex> lk(pick_err_mu);
                if (!pick_err) pick_err = std::current_exception();
            }
        });
        if (pick_err) {
            flush_batch_decode_window(true);
            try {
                std::rethrow_exception(pick_err);
            } catch (const std::exception& e) {
                if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "strata-poly: batch: unknown error during token pick\n");
                std::printf("ERR unknown error during token pick\n");
            }
            std::fflush(stdout);
            return false;
        }
        for (size_t i = 0; i < which.size(); ++i) {
            Slot& sl = slots[which[i]];
            if (guessing && guess[i] >= 0) {
                ++sl.drafts_off;
                if (!ends(sl, picked[2 * i]) && picked[2 * i + 1] >= 0) ++sl.drafts_acc;
            }
            // a token for the slot: false when its answer ends with it
            const auto emit = [&](int32_t t) {
                ++sl.produced;
                std::printf("BT %zu %d\n", which[i], (int) t);
                const char* fin = ss.is_eos(t) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
                if (fin) {
                    emit_bdone(which[i], sl, fin);
                    sl.active = false;
                    sl.grammar.reset();
                }
                return fin == nullptr;
            };
            int32_t t = picked[2 * i];
            if (emit(t) && picked[2 * i + 1] >= 0) {
                sl.held.push_back(t);
                kept[i] = 2;
                t = picked[2 * i + 1];
                emit(t);
            }
            sl.next = t;
        }
        if (ss.trace_events) {
            ++bdec_steps;
            bdec_slots_max = std::max(bdec_slots_max, (int) which.size());
            for (size_t i = 0; i < which.size(); ++i) {
                bdec_tokens += kept[i];   // one BT, and a second when the slot's guess let it go on
                if (guessing && guess[i] >= 0) {
                    ++bdec_drafts_off;
                    bdec_drafts_acc += guess[i] == picked[2 * i];   // (a match counts when it ends the answer)
                }
            }
        }
        if (guessing) {
            try {
                engine.keep_step(kept.data());
            } catch (const std::exception& e) {
                if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                flush_batch_decode_window(true);
                if (paged_error(e)) {
                    // The step's tokens are out; its sequences are in no known state: they start again.
                    std::fprintf(stderr, "strata-poly: batch: %s; the step's %zu sequences start again\n", e.what(),
                                 which.size());
                    engine.abandon_pending();   // keep_step() did not settle the step's rows
                    if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, seq0_busy);
                    for (size_t b : which) end_slot(b);
                    std::fflush(stdout);
                    maybe_emit_cache();
                    return true;
                }
                std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return false;
            }
        }
        drain_lost(seq0_busy);   // the step's own commits that lost a block (its readback finished them)
        if (ss.trace_events) flush_batch_decode_window(!writing());
        std::fflush(stdout);
        maybe_emit_cache();
        return true;
    };
    // A prompt that goes on from what a slot's sequence holds, further than from what sequence 0 holds, starts
    // from a copy of that: a request that left its slot to write alone again (with guesses), or the next turn of
    // a conversation a slot answered.
    const auto from_slot = [&](const std::vector<int32_t>& ids, int64_t* yielded_unread_out = nullptr,
                               size_t* yielded_slot_out = nullptr, bool allow_exact = false) {
        const auto common = [&](const std::vector<int32_t>& a) {
            size_t n = 0;
            while (n < a.size() && n < ids.size() && a[n] == ids[n]) ++n;
            return n;
        };
        ss.drain_completed_prefix_saves();
        size_t best = slots.size(), most = (size_t) std::max<int64_t>(0, ss.kept.max_reach(ids, allow_exact));
        for (size_t b = 0; b < slots.size(); ++b) {
            const std::vector<int32_t>& h = slots[b].held;
            if (!h.empty() && h.size() < ids.size() && common(h) == h.size() && h.size() > most) best = b, most = h.size();
        }
        if (best == slots.size()) return;
        if (yielded_unread_out) *yielded_unread_out = slots[best].yielded_unread;
        if (yielded_slot_out) *yielded_slot_out = best;
        engine.bind(0);
        ss.kept.leave();
        const auto reclaim_slot = [&](size_t b) -> size_t {
            slots[b] = Slot{};
            engine.bind((int) b + 1);
            engine.reset();
            try {
                return engine.release_kv();
            } catch (const std::exception&) {
                return 0;
            }
        };
        try {
            engine.copy_seq((int) best + 1, 0);
        } catch (const strata::poly::KvFull&) {
            size_t freed = 0;
            for (size_t b = 0; b < slots.size(); ++b) {
                if (b != best && !slots[b].active) freed += reclaim_slot(b);
            }
            engine.bind(0);
            bool copied = false;
            if (freed > 0) {
                try {
                    engine.copy_seq((int) best + 1, 0);
                    copied = true;
                } catch (const strata::poly::KvFull&) {
                }
            }
            if (!copied) {
                engine.bind(0);
                ss.kept.drop();
                engine.reset();
                try {
                    engine.release_kv();
                } catch (const std::exception&) {
                }
                if (!slots[best].active) {
                    reclaim_slot(best);
                    engine.bind(0);
                }
                return;
            }
        }
        ss.kept.adopt(slots[best].held, slots[best].origin_lineage, slots[best].origin_prompt,
                      slots[best].incomplete_prefill);
    };
    int admit = -1, gives_to = -1;
    // BCO <slot> <id,id,...> (Strata's protocol; STRATA_COALESCE_PREFILL on the server): a waiting request's prompt,
    // read into that idle slot's sequence in the same pass as the next BGEN's.  All but its last token: its own BGEN
    // finds the rest in the slot (from_slot()) and reads that one.  BCOK <slot> <tokens> says the slot holds them.
    struct CoReq {
        int slot;
        std::vector<int32_t> ids;
    };
    std::vector<CoReq> co_pending;
    size_t co_due = 0;   // the BGENs still to come of the slots the last BCOK named (kCoWaitMs)
    long long ids_n = 0;
    bool text = true, failed = false;
    Clock::time_point piece_t0;
    // The first progress callback of generate() starts a new prefill trace segment.
    int64_t resume = 0, pp_prev_at = 0, piece_start_at = 0;
    Clock::time_point pp_chunk_t0;
    strata::poly::Stats pp_prev_st;
    const auto all_cached_now = [&]() -> bool {
        const int tot = engine.total_experts();
        return tot > 0 && engine.cached_experts() >= tot;
    };
    // The BSTOPs waiting: one for an active slot stops it.  One for the slot being admitted stays queued, and is
    // applied once its admission ends (after BADM): it stops the request if it goes on in the slot.  The rest (a
    // bad index, an idle slot whose request is over) are dropped, so a late BSTOP never stops the next request
    // admitted into that slot.
    const auto drain_bstop_active = [&]() {
        for (const std::string& l : lines.take_if("BSTOP ", [&](const std::string& s) {
                 const int b = std::atoi(s.c_str() + 6);
                 return !(b >= 0 && b < (int) slots.size() && b == admit);
             })) {
            const int b = std::atoi(l.c_str() + 6);
            if (b >= 0 && b < (int) slots.size() && slots[(size_t) b].active) slots[(size_t) b].stop = true;
        }
    };
    const auto trace_prefill_chunk = [&](int64_t at, int64_t total) {
        const strata::poly::Stats cur = engine.stats();
        const double dms = ms_since(pp_chunk_t0);
        const int64_t dtok = std::max<int64_t>(0, at - pp_prev_at);
        char extra[256];
        if (ss.prefill_slice.enabled()) {
            std::snprintf(extra, sizeof(extra),
                          "\"tokens_done\":%lld,\"tokens_total\":%lld,\"chunk_tokens\":%lld,\"reused\":%lld,"
                          "\"slice_chunk\":%lld,\"slice_target_ms\":%.1f,\"slice_ewma_ms\":%.2f",
                          (long long) at, (long long) total, (long long) dtok, (long long) resume,
                          (long long) ss.piece_max_tokens, ss.prefill_slice.config().target_slice_ms,
                          ss.prefill_slice.ewma_chunk_ms());
        } else {
            std::snprintf(extra, sizeof(extra),
                          "\"tokens_done\":%lld,\"tokens_total\":%lld,\"chunk_tokens\":%lld,\"reused\":%lld",
                          (long long) at, (long long) total, (long long) dtok, (long long) resume);
        }
        emit_ttrace_stats("prefill_chunk", unix_ms_now(), dms, cur, pp_prev_st, extra);
        pp_prev_st = cur;
        pp_chunk_t0 = Clock::now();
        pp_prev_at = at;
    };
    // Note: opt-in STRATA_POLY_MIXED_BATCH=1 adapts prefill chunk size (multiples of 64 in [64, 512] when
    // all_cached) between decode steps. Changing chunk boundaries slightly alters FP reduction order across
    // WY-GDN chunks and MoE tile shapes, so Room B's prefill logits can vary within FP tolerance with schedule.
    const std::function<bool(int64_t)> between = [&](int64_t at) {
        drain_bstop_active();
        const bool cached = all_cached_now();
        int to = -1;
        for (const std::string& l : lines.take("BYIELD")) to = l.size() > 7 ? std::atoi(l.c_str() + 7) : -1;
        const int64_t piece_lim = ss.piece_max_tokens > 0 ? ss.piece_max_tokens : (int64_t) engine.max_rows();
        const int64_t yield_min = ss.prefill_slice.byield_min_remaining(piece_lim, cached);
        if (to >= 0 && to < (int) slots.size() && !slots[(size_t) to].active && (admit < 0 || to == admit) && text &&
            ids_n - at > yield_min) {
            gives_to = to;
            return false;
        }
        const double piece_ms = ms_since(piece_t0);
        const int64_t piece_toks = std::max<int64_t>(0, at - piece_start_at);
        if (writing()) ss.prefill_slice.observe_chunk(piece_toks, piece_ms, engine.max_rows(), cached);
        const Clock::time_point t0 = Clock::now();
        bool traced_between = false;
        int burst_steps = 0;
        while (writing() && ss.prefill_slice.decode_burst_continue(burst_steps, ms_since(t0), piece_ms, cached)) {
            if (burst_steps > 0) drain_bstop_active();
            if (ss.trace_events && !traced_between) {
                // Close the prompt segment before decoding. PP may have just traced this same boundary.
                if (at > pp_prev_at) {
                    trace_prefill_chunk(at, ids_n);
                    std::fflush(stdout);
                }
                traced_between = true;
            }
            if (!step(/*seq0_busy=*/true)) {
                failed = true;
                throw std::runtime_error("a batch step failed");
            }
            if (seq0_lost) {   // the paged cold pool lost a block of the read's own sequence: the read fails
                flush_batch_decode_window(true);
                flush_solo_df2_decode_window(true);
                seq0_lost = false;
                throw std::runtime_error("the BasinKV paged cold pool lost a block of this prompt's sequence");
            }
            ++burst_steps;
            ss.maybe_shrink_host_ram(false);
        }
        ss.maybe_shrink_host_ram(false);
        ss.piece_calls = writing() ? 1 : kPiece;
        ss.piece_max_tokens = ss.prefill_slice.next_chunk(engine.max_rows(), writing(), all_cached_now());
        if (traced_between) {
            flush_batch_decode_window(true);
            flush_solo_df2_decode_window(true);
            // The next prompt segment starts after the decode burst, with fresh counters and time.
            pp_prev_st = engine.stats();
            pp_chunk_t0 = Clock::now();
        }
        piece_start_at = at;
        piece_t0 = Clock::now();
        return true;
    };
    bool cvec_cached = true;   // the cvec state the conversation in the engine was computed with

    for (;;) {
        std::string line;
        if (!writing()) {
            if (!lines.pop_for(line, 250.0)) {
                ss.maybe_shrink_host_ram(false);
                if (engine.mind_vram_idle([&]() { return lines.has_waiting(); }, 1)) {
                    ss.sync_policy_all_cached();
                    maybe_emit_cache();
                }
                continue;
            }
        } else if (!lines.try_pop(line) && !(co_due > 0 && lines.pop_for(line, kCoWaitMs))) {
            co_due = 0;   // (they stopped coming: the slots go on)
            if (!step(/*seq0_busy=*/false)) return 1;
            ss.maybe_shrink_host_ram(false);
            continue;
        }
        // a command can read a prompt or wait: the batch steps' trace window ends before it
        if (ss.trace_events && !line.empty()) {
            flush_batch_decode_window(true);
            flush_solo_df2_decode_window(true);
        }
        std::vector<int32_t> bin_ids = lines.take_last_ids();
        if (line == "QUIT") break;
        if (line.empty()) continue;
        // GSTOP <id1>,<id2>,... : configure stop token IDs for the grammar compiler.
        if (line == "GSTOP" || line.rfind("GSTOP ", 0) == 0) {
            if (!ss.grammar_engine) {
                std::printf("GSTOP_ERR grammar is disabled\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> sids;
            const char* arg = line.size() > 6 ? line.c_str() + 6 : "";
            if (!parse_ids(arg, sids)) {
                std::printf("GSTOP_ERR expected: GSTOP <id1>,<id2>,...\n");
                std::fflush(stdout);
                continue;
            }
            std::string gerr;
            if (!ss.grammar_engine->set_stop_tokens(sids, gerr)) {
                std::printf("GSTOP_ERR %s\n", sanitize_proto_err(gerr).c_str());
            } else {
                std::printf("GSTOP_OK\n");
            }
            std::fflush(stdout);
            continue;
        }
        // GCOMP <gid> <kind> <strict> <byte_len> + raw payload bytes : compile and cache a grammar.
        if (line == "GCOMP" || line.rfind("GCOMP ", 0) == 0) {
            const GrammarFrame frame = lines.take_last_grammar();
            const char* gid = frame.gid.empty() ? "-" : frame.gid.c_str();
            double compile_ms = 0.0;
            std::string gerr;
            if (!frame.valid) {
                std::printf("GCOMP_ERR %s expected: GCOMP <gid> <kind> <0|1> <byte_len>\n", gid);
            } else if (frame.length > GrammarFrame::kMaxPayload) {
                std::printf("GCOMP_ERR %s payload exceeds 512 KiB\n", gid);
            } else if (!ss.grammar_engine) {
                std::printf("GCOMP_ERR %s grammar is disabled\n", gid);
            } else if (lines.stop_seq.load() != frame.stop_seq) {
                std::printf("GCOMP_ERR %s cancelled\n", gid);
            } else if (!ss.grammar_engine->compile(frame.gid, frame.kind, frame.strict, frame.payload, compile_ms, gerr)) {
                std::printf("GCOMP_ERR %s %s\n", gid, sanitize_proto_err(gerr).c_str());
            } else {
                std::printf("GCOMP_OK %s %.2f\n", gid, compile_ms);
            }
            std::fflush(stdout);
            continue;
        }
        // BSTOP <slot>: the slot ends with its next token.  BYIELD: a long read gives way to a shorter one in the
        // other engine only; this one reads it to its end.
        if (line.rfind("BSTOP ", 0) == 0) {   // (for an idle slot: dropped; its admission starts it afresh)
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) slots.size() && slots[(size_t) b].active) slots[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) continue;
        if (line.rfind("BCO ", 0) == 0) {   // kept for the next BGEN; one it cannot take says nothing
            CoReq cr;
            char* e1 = nullptr;
            cr.slot = (int) std::strtol(line.c_str() + 4, &e1, 10);
            if (!bin_ids.empty()) {
                while (e1 && *e1 == ' ') ++e1;
                if (e1 && *e1 == '\0' &&
                    std::all_of(bin_ids.begin(), bin_ids.end(), [&](int32_t t) { return t >= 0 && t < engine.n_vocab(); })) {
                    cr.ids = std::move(bin_ids);
                }
            } else {
                for (const char* q = e1; q != nullptr && *q != '\0';) {
                    while (*q == ' ' || *q == ',') ++q;
                    if (*q == '\0') break;
                    char* e2 = nullptr;
                    const long long t = std::strtoll(q, &e2, 10);
                    if (e2 == q || t < 0 || t >= engine.n_vocab()) {
                        cr.ids.clear();
                        break;
                    }
                    cr.ids.push_back((int32_t) t);
                    q = e2;
                }
            }
            if (cr.slot >= 0 && cr.slot < (int) slots.size() && cr.ids.size() >= 3) co_pending.push_back(std::move(cr));
            continue;
        }
        lines.clear_stale_stop(line);   // a STOP that came between requests is stale unless for a queued GEN (#8275)
        // BGEN <slot> <max_new> ... reads the prompt and picks its first token as GEN 1 does, then the request goes
        // on in that slot (BADM <slot> 1), or ends there (BADM <slot> 0)
        admit = -1;
        gives_to = -1;
        long long admit_max = 0;
        std::vector<CoReq> co_set = std::move(co_pending);   // the BCOs before this line are this line's alone
        co_pending.clear();
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            co_due -= co_due > 0;
            const bool img = line[4] == 'I';
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (img ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", (int) slots.size());
                std::fflush(stdout);
                continue;
            }
            admit = (int) b;
            admit_max = mn;
            line = std::string(img ? "GENI 1" : "GEN 1") + e2;
        }
        long long max_new = 0;
        Sampling s;
        std::vector<int32_t> ids;
        int32_t pad = -1;
        int64_t turn_at = -1, prefix_at = -1;
        std::string file;
        // VRAM [reserve_mib], the server's POST /v1/vram: the expert cache sized again between requests, to leave
        // that much VRAM to other programs; alone, back to what the engine started with
        if (line.rfind("VRAM", 0) == 0 && (line.size() == 4 || line[4] == ' ')) {
            if (writing()) {
                std::printf("ERR VRAM: not while batch slots are writing\n");
                std::fflush(stdout);
                continue;
            }
            char* end = nullptr;
            const bool bare = line.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? -1 : std::strtoll(line.c_str() + 4, &end, 10);
            if (!bare && (end == line.c_str() + 4 || reserve < 0 || reserve > (1LL << 24))) {
                std::printf("ERR expected: VRAM [reserve_mib]\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const Clock::time_point t0 = Clock::now();
                const int before = engine.cached_experts();
                // The operator's resize is the one thing a freeze gives way to (STRATA_FREEZE_EXPERTS):
                // the cache it leaves is what every request after reads, and stays frozen again.
                engine.unfreeze_experts();
                engine.resize_cache((int) reserve);
                engine.refreeze_experts();
                ss.sync_policy_all_cached();
                const long long free_mib = (long long) engine.vram_free_mib();
                std::fprintf(stderr, "strata-poly: VRAM %d MiB kept free: the expert cache %d -> %d of %d experts "
                                     "(%.2f of %.2f GiB), %lld MiB free now, in %.0f ms\n",
                             engine.reserve_mib(), before, engine.cached_experts(), engine.full_experts(),
                             engine.cached_gib(), engine.full_gib(), free_mib, ms_since(t0));
                const int total_exp = engine.total_experts();
                const int cached_exp = engine.cached_experts();
                std::printf("VRAM reserve_mib=%d expert_slots=%d expert_slots_full=%d experts=%d all_cached=%d expert_cache_mib=%lld "
                            "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%d\n",
                            engine.reserve_mib(), cached_exp, engine.full_experts(), total_exp,
                            (total_exp == 0 || cached_exp >= total_exp) ? 1 : 0,
                            (long long) (engine.cached_gib() * 1024.0), (long long) (engine.full_gib() * 1024.0),
                            free_mib, engine.max_rows());
                sync_cstat_seen();
            } catch (const std::exception& e) {
                if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                std::printf("ERR VRAM: %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        // A refusal is in the session protocol's own words: a bare ERR is a reply out of step there, and the server
        // ended this engine for it (issue 114).
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            if (!session_file(ss, save, line.substr(save ? 5 : 8), !slots.empty())) return 1;
            continue;
        }
        // PIN <path>: the start's --pinned-session, between requests (a server that has just saved the prompt).
        // PINNED <tokens> <bytes> <ms>, or SERR as a session file's
        if (line.rfind("PIN ", 0) == 0) {
            const Clock::time_point t0 = Clock::now();
            bool io = false;
            if (!writing()) ss.maybe_shrink_host_ram(true);
            const std::string why = !writing() ? pin_session(ss, line.substr(4), io)
                                               : "PIN requires all --batch slots to be idle";
            if (why.empty()) {
                std::printf("PINNED %lld %zu %.1f\n", (long long) ss.kept.pinned_tokens(""), ss.kept.pinned_bytes(""),
                            ms_since(t0));
            } else {
                std::fprintf(stderr, "strata-poly: session pin %s: %s\n", line.c_str() + 4, why.c_str());
                std::printf("SERR %s 0 %s\n", io ? "io" : "invalid", why.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        // PIN_CUR <name> [resident=ram|disk|spill] [save=0|1] [path=<file>]: capture the current KV prefix into a
        // named slot (`ram`: resident in host RAM + persisted `<pin-dir>/<name>.bin`; `disk` / compat `spill`:
        // persisted to `<pin-dir>/disk/<name>.bin` and immediately dehydrated to 0 RAM with lazy SSD loading).
        if (line.rfind("PIN_CUR ", 0) == 0) {
            const Clock::time_point t0 = Clock::now();
            const auto refuse = [&](strata::core::SessionError kind, const std::string& why) {
                std::fprintf(stderr, "strata-poly: pin_cur: %s\n", why.c_str());
                std::printf("SERR %s 0 %s\n", strata::core::session_error_name(kind), why.c_str());
                std::fflush(stdout);
            };
            if (writing()) {
                refuse(strata::core::SessionError::invalid, "PIN_CUR requires all --batch slots to be idle");
                continue;
            }
            std::string rest = line.substr(8);
            size_t p = 0;
            while (p < rest.size() && rest[p] == ' ') ++p;
            size_t sp = rest.find(' ', p);
            const std::string slot_name = sp == std::string::npos ? rest.substr(p) : rest.substr(p, sp - p);
            if (!is_valid_pin_name(slot_name)) {
                refuse(strata::core::SessionError::invalid, "invalid pin name");
                continue;
            }
            bool resident = true;
            bool want_disk_only = false;
            int save_mode = -1;
            std::string save_path;
            bool bad_opt = false;
            for (size_t cur_pos = sp == std::string::npos ? rest.size() : sp + 1; cur_pos < rest.size();) {
                while (cur_pos < rest.size() && rest[cur_pos] == ' ') ++cur_pos;
                if (cur_pos >= rest.size()) break;
                if (rest.rfind("path=", cur_pos) == cur_pos) {
                    save_path = rest.substr(cur_pos + 5);
                    if (save_path.empty()) bad_opt = true;
                    break;
                }
                const size_t nxt = rest.find(' ', cur_pos);
                const std::string opt = nxt == std::string::npos ? rest.substr(cur_pos) : rest.substr(cur_pos, nxt - cur_pos);
                if (opt == "resident=ram") {
                    resident = true;
                    want_disk_only = false;
                } else if (opt == "resident=disk") {
                    resident = false;
                    want_disk_only = true;
                } else if (opt == "resident=spill") {
                    resident = false;
                    want_disk_only = false;
                } else if (opt == "save=1") save_mode = 1;
                else if (opt == "save=0") save_mode = 0;
                else {
                    bad_opt = true;
                    break;
                }
                cur_pos = nxt == std::string::npos ? rest.size() : nxt + 1;
            }
            if (bad_opt) {
                refuse(strata::core::SessionError::invalid, "invalid PIN_CUR option");
                continue;
            }
            if (!slots.empty()) engine.bind(0);
            if ((long long) ss.kept.seq().size() != engine.pos() || ss.kept.seq().empty()) {
                refuse(strata::core::SessionError::invalid, "no active conversation to pin");
                continue;
            }
            if (want_disk_only && save_mode == 0) {
                refuse(strata::core::SessionError::invalid, "resident=disk cannot be combined with save=0");
                continue;
            }
            std::filesystem::path disk_path;
            if (!save_path.empty()) disk_path = session_path(save_path);
            else if (save_mode != 0 && !ss.pin_dir.empty()) {
                disk_path = resident ? (session_path(ss.pin_dir) / (slot_name + ".bin"))
                                     : (session_path(ss.pin_dir) / "disk" / (slot_name + ".bin"));
            }
            if (want_disk_only && disk_path.empty()) {
                refuse(strata::core::SessionError::invalid, "resident=disk requires --pin-dir or path=");
                continue;
            }
            if (save_mode == 1 && disk_path.empty()) {
                refuse(strata::core::SessionError::invalid, "save=1 needs --pin-dir or path=");
                continue;
            }
            if (!resident && !disk_path.empty()) {
                // SSD-only disk pin: stream directly from VRAM to SSD (no 200+ MiB Spill allocation), index token
                // sequence lazily with 0 KV/state RAM payload bytes, and drop cur_ + release grown KV so subsequent
                // warm-ups never park it into RAM.
                const std::string disk_path_utf8 = path_utf8(disk_path);
                Conversations<Engine>::PinDiskInfo existing_disk;
                const bool seq_matched = ss.kept.match_pinned_current(slot_name, &existing_disk);
                uint64_t cur_size = 0;
                int64_t cur_mtime = 0;
                const bool disk_ok = seq_matched && existing_disk.verified && existing_disk.path == disk_path_utf8 &&
                                     stat_pin_file(disk_path, cur_size, cur_mtime) &&
                                     cur_size == existing_disk.size && cur_mtime == existing_disk.mtime_ns;
                bool pin_reused = false;
                uint64_t disk_bytes = cur_size;
                if (disk_ok) {
                    pin_reused = true;
                    ss.kept.dehydrate_pinned(slot_name, disk_path_utf8, cur_size, cur_mtime, true);
                } else {
                    strata::core::SessionError kind = strata::core::SessionError::io;
                    std::string why;
                    bool saved_ok = false;
                    try {
                        saved_ok = save_pin_file(ss, disk_path, kind, why);
                    } catch (const std::exception& e) {
                        if (!paged_error(e)) throw;
                        if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, false);
                        refuse(strata::core::SessionError::memory, e.what());
                        continue;
                    }
                    if (!saved_ok) {
                        refuse(kind, why);
                        continue;
                    }
                    uint64_t saved_size = 0;
                    int64_t saved_mtime = 0;
                    const bool st_ok = stat_pin_file(disk_path, saved_size, saved_mtime);
                    disk_bytes = saved_size;
                    std::vector<int32_t> seq_copy = ss.kept.seq();
                    if (!ss.kept.register_disk_pin(slot_name, std::move(seq_copy), disk_path_utf8, saved_size,
                                                   saved_mtime, st_ok)) {
                        refuse(strata::core::SessionError::invalid, "no active conversation to pin");
                        continue;
                    }
                }
                if (save_path.empty() && !ss.pin_dir.empty()) {
                    std::error_code rm_ec;
                    const std::filesystem::path stale_ram = session_path(ss.pin_dir) / (slot_name + ".bin");
                    std::filesystem::remove(stale_ram, rm_ec);
                    ss.kept.invalidate_pinned_disk_path(path_utf8(stale_ram));
                }
                ss.kept.drop();
                engine.reset();
                try {
                    (void) engine.release_kv();
                } catch (const std::exception& e) {
                    if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                }
                const long long tok = ss.kept.pinned_tokens(slot_name);
                const size_t bytes = ss.kept.pinned_bytes(slot_name);
                std::fprintf(stderr,
                             "strata-poly: pinned slot '%s': %lld tokens, %zu MiB KV/state RAM (%llu MiB disk, "
                             "disk%s) in %.1f ms\n",
                             slot_name.c_str(), tok, bytes >> 20, (unsigned long long) (disk_bytes >> 20),
                             pin_reused ? ", reused" : "", ms_since(t0));
                std::printf("PINNED %lld %zu %.1f\n", tok, bytes, ms_since(t0));
                std::fflush(stdout);
                continue;
            }
            bool pin_reused = false;
            Conversations<Engine>::PinDiskInfo existing_disk;
            Conversations<Engine>::Restored r = Conversations<Engine>::Restored::other;
            try {
                r = ss.kept.pin_current(slot_name, resident, &pin_reused, &existing_disk);
            } catch (const std::exception& e) {
                if (!paged_error(e)) throw;
                // --basinkv-pool-mib: the cold pool cannot save the rows; the conversation stays as it is
                if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, false);
                refuse(strata::core::SessionError::memory, e.what());
                continue;
            }
            if (r == Conversations<Engine>::Restored::memory) {
                refuse(strata::core::SessionError::memory, "no memory for pinned prefix");
                continue;
            }
            if (r != Conversations<Engine>::Restored::ok) {
                refuse(strata::core::SessionError::invalid, "no active conversation to pin");
                continue;
            }
            if (!disk_path.empty()) {
                const std::string disk_path_utf8 = path_utf8(disk_path);
                uint64_t cur_size = 0;
                int64_t cur_mtime = 0;
                const bool disk_ok = pin_reused && existing_disk.verified && existing_disk.path == disk_path_utf8 &&
                                     stat_pin_file(disk_path, cur_size, cur_mtime) &&
                                     cur_size == existing_disk.size && cur_mtime == existing_disk.mtime_ns;
                if (!disk_ok) {
                    strata::core::SessionError kind = strata::core::SessionError::io;
                    std::string why;
                    bool saved_ok = false;
                    try {
                        saved_ok = save_pin_file(ss, disk_path, kind, why);
                    } catch (const std::exception& e) {
                        if (!paged_error(e)) throw;
                        if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, false);
                        refuse(strata::core::SessionError::memory, e.what());
                        continue;
                    }
                    if (!saved_ok) {
                        refuse(kind, why);
                        continue;
                    }
                    uint64_t saved_size = 0;
                    int64_t saved_mtime = 0;
                    const bool st_ok = stat_pin_file(disk_path, saved_size, saved_mtime);
                    ss.kept.set_pinned_disk_path(slot_name, disk_path_utf8, saved_size, saved_mtime, st_ok);
                }
                if (resident && save_path.empty() && !ss.pin_dir.empty()) {
                    std::error_code rm_ec;
                    const std::filesystem::path stale_disk = session_path(ss.pin_dir) / "disk" / (slot_name + ".bin");
                    std::filesystem::remove(stale_disk, rm_ec);
                    ss.kept.invalidate_pinned_disk_path(path_utf8(stale_disk));
                }
            }
            const long long tok = ss.kept.pinned_tokens(slot_name);
            const size_t bytes = ss.kept.pinned_bytes(slot_name);
            std::fprintf(stderr, "strata-poly: pinned slot '%s': %lld tokens, %zu MiB (%s%s) in %.1f ms\n",
                         slot_name.c_str(), tok, bytes >> 20, resident ? "ram" : "spill",
                         pin_reused ? ", reused" : "", ms_since(t0));
            std::printf("PINNED %lld %zu %.1f\n", tok, bytes, ms_since(t0));
            std::fflush(stdout);
            continue;
        }
        // PIN_LOAD <name> [resident=ram|disk|spill] <path>: load a persisted session file into a named RAM slot
        // (default) or index it lazily as an SSD-only disk pin (`resident=disk` / compat `resident=spill`).
        if (line.rfind("PIN_LOAD ", 0) == 0) {
            const Clock::time_point t0 = Clock::now();
            if (writing()) {
                std::printf("SERR invalid 0 PIN_LOAD requires all --batch slots to be idle\n");
                std::fflush(stdout);
                continue;
            }
            const std::string rest = line.substr(9);
            size_t p = 0;
            while (p < rest.size() && rest[p] == ' ') ++p;
            const size_t sp = rest.find(' ', p);
            const std::string slot_name = sp == std::string::npos ? rest.substr(p) : rest.substr(p, sp - p);
            std::string file_path = sp == std::string::npos ? std::string() : rest.substr(sp + 1);
            size_t fp = 0;
            while (fp < file_path.size() && file_path[fp] == ' ') ++fp;
            file_path = file_path.substr(fp);
            bool resident = true;
            const size_t opt_sp = file_path.find(' ');
            if (opt_sp != std::string::npos) {
                const std::string maybe_opt = file_path.substr(0, opt_sp);
                if (maybe_opt == "resident=ram" || maybe_opt == "resident=disk" || maybe_opt == "resident=spill") {
                    resident = (maybe_opt == "resident=ram");
                    size_t next_p = opt_sp + 1;
                    while (next_p < file_path.size() && file_path[next_p] == ' ') ++next_p;
                    file_path = file_path.substr(next_p);
                }
            }
            if (!is_valid_pin_name(slot_name) || file_path.empty()) {
                std::printf("SERR invalid 0 expected: PIN_LOAD <name> [resident=ram|disk] <path>\n");
                std::fflush(stdout);
                continue;
            }
            if (resident) ss.maybe_shrink_host_ram(true);
            bool io = false;
            const std::string why = resident ? pin_session_named(ss, slot_name, true, file_path, io)
                                             : index_disk_pin_named(ss, slot_name, file_path, io);
            if (why.empty()) {
                std::printf("PINNED %lld %zu %.1f\n", (long long) ss.kept.pinned_tokens(slot_name),
                            ss.kept.pinned_bytes(slot_name), ms_since(t0));
            } else {
                std::fprintf(stderr, "strata-poly: PIN_LOAD %s: %s\n", slot_name.c_str(), why.c_str());
                std::printf("SERR %s 0 %s\n", io ? "io" : "invalid", why.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (line == "UNPIN" || line.rfind("UNPIN ", 0) == 0) {
            if (line == "UNPIN") {
                ss.kept.unpin();
            } else {
                std::string name = line.substr(6);
                bool unlink_disk = false;
                const size_t sp = name.find(' ');
                if (sp != std::string::npos) {
                    const std::string opt = name.substr(sp + 1);
                    name = name.substr(0, sp);
                    unlink_disk = opt == "unlink=1";
                }
                if (is_valid_pin_name(name)) {
                    const std::string recorded_path = unlink_disk ? ss.kept.pinned_disk_path(name) : std::string();
                    ss.kept.unpin_named(name);
                    if (unlink_disk) {
                        std::error_code ec;
                        if (!recorded_path.empty()) {
                            std::filesystem::remove(session_path(recorded_path), ec);
                            ss.kept.invalidate_pinned_disk_path(recorded_path);
                        }
                        if (!ss.pin_dir.empty()) {
                            const std::filesystem::path p = session_path(ss.pin_dir) / (name + ".bin");
                            std::filesystem::remove(p, ec);
                            ss.kept.invalidate_pinned_disk_path(path_utf8(p));
                            const std::filesystem::path pd = session_path(ss.pin_dir) / "disk" / (name + ".bin");
                            std::filesystem::remove(pd, ec);
                            ss.kept.invalidate_pinned_disk_path(path_utf8(pd));
                        }
                    }
                }
            }
            std::printf("UNPINNED %lld %zu\n", (long long) ss.kept.pinned_tokens(), ss.kept.pinned_bytes());
            std::fflush(stdout);
            continue;
        }
        // FLUSH_CACHE [timeout_ms=N] (or alias FLUSH_CONV): persist all completed conversations resident in VRAM
        // (`cur_` and idle `--batch` slots) and RAM (`parked`) to the active conversation disk tier (`.bcs`
        // DiskConversationStore and/or legacy `POLYCNV1`), and drain async disk writers.
        // Never touches actively decoding `--batch` slots (skips them).
        if (line == "FLUSH_CACHE" || line.rfind("FLUSH_CACHE ", 0) == 0 ||
            line == "FLUSH_CONV" || line.rfind("FLUSH_CONV ", 0) == 0) {
            const Clock::time_point t0 = Clock::now();
            int64_t timeout_ms = 2500;
            const size_t sp = line.find(' ');
            if (sp != std::string::npos) {
                const std::string opt = line.substr(sp + 1);
                if (opt.rfind("timeout_ms=", 0) == 0) {
                    const int64_t parsed = std::clamp<int64_t>(std::atoll(opt.c_str() + 11), 0, 30000);
                    timeout_ms = parsed > 0 ? parsed : 2500;
                }
            }
            const Clock::time_point deadline = t0 + std::chrono::milliseconds(timeout_ms);
            const auto remaining_ms = [&]() -> int64_t {
                const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
                return left > 0 ? left : 0;
            };
            size_t total_flushed = 0, total_skipped = 0;
            bool timed_out = false;
            bool has_disk_store = false;
#if STRATA_POLY_HAVE_DISK_STORE
            has_disk_store = ss.kept.disk_enabled();
#endif
            const bool has_conv_disk = !ss.conv_cache_dir.empty() || has_disk_store;
            int64_t batch_min_tok = std::max<int64_t>(ss.flags.o.park_min, 1);
            if (has_disk_store) {
                const int64_t disk_min = std::max<int64_t>(ss.flags.o.disk_min_tokens, 1);
                batch_min_tok = ss.conv_cache_dir.empty() ? disk_min : std::min(batch_min_tok, disk_min);
            }
            bool skip_cur = false;
            // 1. Flush completed, idle `--batch` VRAM slots (1..batch); never touch active slots.
            if (!slots.empty() && has_conv_disk) {
                for (size_t b = 0; b < slots.size(); ++b) {
                    const Slot& sl = slots[b];
                    if (sl.active) {
                        ++total_skipped;
                        continue;
                    }
                    if (sl.held.empty() || sl.yielded_unread > 0 || (int64_t) sl.held.size() < batch_min_tok) continue;
                    if (remaining_ms() <= 0) {
                        timed_out = true;
                        ++total_skipped;
                        continue;
                    }
                    bool ok = false;
                    try {
                        engine.bind((int) b + 1);
                        ok = ss.kept.flush_bound_sequence_to_disk(sl.held);
                    } catch (const std::exception& e) {
                        if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                        if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, false);
                        ok = false;
                    }
                    bind0();
                    if (ok) {
                        ++total_flushed;
                        if (!skip_cur && ss.kept.current_is_prefix_of(sl.held)) skip_cur = true;
                    } else {
                        ++total_skipped;
                    }
                }
            }
            // 2. Flush VRAM `seq 0` (`cur_`, unless already covered as a prefix of a flushed batch slot)
            //    and RAM `parked` conversations in `ss.kept`.
            if (has_conv_disk) {
                if (!slots.empty()) bind0();
                try {
                    const int64_t rem = remaining_ms();
                    if (rem <= 0) {
                        timed_out = true;
                    } else {
                        const auto fr = ss.kept.flush_to_disk(rem, skip_cur, /*drain_disk_tier=*/false);
                        total_flushed += fr.flushed;
                        total_skipped += fr.skipped;
                        timed_out = timed_out || fr.timed_out;
                    }
                } catch (const std::exception& e) {
                    if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                    if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, false);
                    ++total_skipped;
                }
            }
            // 3. Drain in-flight async conversation and shared-prefix disk writers within remaining budget.
            if (ss.conv_disk_writer) {
                if (!ss.conv_disk_writer->flush_for(std::chrono::milliseconds(remaining_ms()))) timed_out = true;
            }
            if (!ss.shared_prefix_dir.empty()) {
                if (!ss.shared_prefix_writer.flush_for(std::chrono::milliseconds(remaining_ms()))) timed_out = true;
                ss.drain_completed_prefix_saves();
            }
#if STRATA_POLY_HAVE_DISK_STORE
            if (ss.kept.disk_enabled()) {
                if (!ss.kept.flush_disk_for(std::chrono::milliseconds(remaining_ms()))) timed_out = true;
            }
#endif
            std::printf("FLUSHED %zu %zu %d %.1f\n", total_flushed, total_skipped, timed_out ? 1 : 0, ms_since(t0));
            std::fflush(stdout);
            continue;
        }
        if (line == "PINS") {
            const auto items = ss.kept.pinned_info();
            for (const auto& item : items) {
                const char* tier = item.resident ? "ram" : (item.disk_lazy ? "disk" : "spill");
                std::printf("PIN_ITEM %s %lld %zu %s\n", item.name.empty() ? "-" : item.name.c_str(),
                            (long long) item.tokens, item.bytes, tier);
            }
            std::printf("PINS %zu %lld %zu\n", items.size(), (long long) ss.kept.pinned_tokens(),
                        ss.kept.pinned_bytes());
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> image_pad=<id> <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        bool req_prefill_only = false;
        bool req_ephemeral = false;
        std::vector<uint64_t> img_keys;
        int req_cvec = 1;
        std::vector<int64_t> extra_marks;
        GenGrammarReq gen_gram;
        if (!parse_gen(line, max_new, s, pad, turn_at, prefix_at, file, ids, req_prefill_only, req_ephemeral,
                       img_keys, req_cvec, extra_marks, gen_gram, &bin_ids)) {
            std::printf("ERR bad request\n");
            std::fflush(stdout);
            continue;
        }
        if (req_prefill_only && writing()) {
            std::printf("ERR prefill=1 requires all --batch slots to be idle\n");
            std::fflush(stdout);
            continue;
        }
        const long long n = (long long) ids.size();
        if (n + max_new > engine.max_context()) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%d)\n", n, max_new,
                        engine.max_context());
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t < 0 || t >= engine.n_vocab(); })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        std::unique_ptr<PolyGrammarState> req_grammar;
        if (gen_gram.enabled()) {
            if (!ss.grammar_engine) {
                std::printf("ERR grammar is disabled\n");
                std::fflush(stdout);
                continue;
            }
            const bool bad_trig =
                gen_gram.trig.open_id >= engine.n_vocab() || gen_gram.trig.end_id >= engine.n_vocab() ||
                gen_gram.trig.tool_open_id >= engine.n_vocab() || gen_gram.trig.tool_close_id >= engine.n_vocab() ||
                ((gen_gram.trig.tool_open_id >= 0) != (gen_gram.trig.tool_close_id >= 0)) ||
                (gen_gram.trig.tool_open_id >= 0 && gen_gram.trig.tool_open_id == gen_gram.trig.tool_close_id);
            const bool bad_ban = std::any_of(gen_gram.trig.ban_while_thinking.begin(),
                                             gen_gram.trig.ban_while_thinking.end(),
                                             [&](int32_t t) { return t < 0 || t >= engine.n_vocab(); });
            if (bad_trig || bad_ban) {
                std::printf("ERR grammar trigger or ban token id is outside the vocabulary\n");
                std::fflush(stdout);
                continue;
            }
            if (gen_gram.replay_tokens < 0 || gen_gram.replay_tokens > n) {
                std::printf("ERR grammar replay count exceeds prompt length\n");
                std::fflush(stdout);
                continue;
            }
            req_grammar = ss.grammar_engine->create_state(gen_gram.gid, gen_gram.trig);
            if (!req_grammar) {
                std::printf("ERR grammar_miss %s\n", gen_gram.gid.c_str());
                std::fflush(stdout);
                continue;
            }
            if (gen_gram.replay_tokens > 0) {
                const size_t replay_start = ids.size() - static_cast<size_t>(gen_gram.replay_tokens);
                bool replay_ok = true;
                for (size_t ri = replay_start; ri < ids.size(); ++ri) {
                    if (!req_grammar->accept(ids[ri])) {
                        replay_ok = false;
                        break;
                    }
                }
                if (!replay_ok) {
                    std::printf("ERR grammar_replay_failed\n");
                    std::fflush(stdout);
                    continue;
                }
            }
        }
        std::string wrong;
        if (file.empty()) pictures = Pictures{};
        else if (!engine.sees()) wrong = "this model does not read pictures";
        else wrong = take_pictures(file, pad, engine.n_embd(), ids, pictures, img_keys);
        if (!wrong.empty()) {
            pictures.release_views();
            std::printf("ERR %s\n", wrong.c_str());
            std::fflush(stdout);
            continue;
        }

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        // Per-request cvec switch: a loaded vector follows cvec=0|1; drop the held conversation when it flips,
        // so no residual computed with the other setting is reused.  cvec_set_enabled syncs all devices, so only
        // call it on a change (between requests, never inside a graph).
        const bool want_cvec = strata::kernels::cvec().loaded() ? (req_cvec != 0) : true;
        if (want_cvec != cvec_cached) {
            if (req_ephemeral) {
                pictures.release_views();
                std::printf("ERR ephemeral_would_evict\n");
                std::fflush(stdout);
                continue;
            }
            // A cvec switch makes every held KV/GDN state stale, not just the current conversation: parked,
            // pinned and batch slots may all hold a prefix computed with the other setting. Drop them all and
            // reset every GPU sequence before changing the device flag, so no steered residual is ever restored.
            ss.kept.drop_all();
            for (auto& bslot : slots) bslot = Slot{};
            const int bound_before = engine.bound();
            for (int b = 0; b < engine.sequences(); ++b) { engine.bind(b); engine.reset(); }
            engine.bind(bound_before);
            cvec_cached = want_cvec;
            if (strata::kernels::cvec().loaded()) strata::kernels::cvec_set_enabled(want_cvec);
        }
#else
        (void) req_cvec;
        (void) cvec_cached;
#endif
        const strata::poly::Stats before = engine.stats();
        resume = 0;
        Session::Result r;
        int32_t first = -1;   // the token BGEN's read picks
        std::vector<const CoReq*> co_used;
        bool co_ok = false;   // and the BCO prompts went with it: their last tokens go in a step after its BADM
        // A BGEN whose slot holds its whole prompt, read with another's and its last token in the step after that
        // (Slot::first), reads nothing: its first token is picked from what that step left
        const bool ahead = admit >= 0 && !slots[(size_t) admit].first.empty() && slots[(size_t) admit].held == ids &&
                           pictures.at.empty();
        int64_t resumed_yielded_unread = 0;
        size_t yielded_slot = slots.size();
        try {
            if (ahead) {
                r.resume = n;
                std::printf("RESUME %lld\n", n);
                if (s.seed != 0) ss.rng.seed(s.seed);
                const int32_t* gmask = req_grammar ? req_grammar->next_bitmask() : nullptr;
                first = (int32_t) ss.sampler.pick(slots[(size_t) admit].first.data(), engine.n_vocab(), s, ids, ss.rng,
                                                  gmask);
                if (req_grammar) req_grammar->accept(first);
                std::printf("T %d\n", (int) first);
                std::fflush(stdout);
                r.produced = 1;
                r.finish = ss.is_eos(first) ? "stop" : lines.stop.load() ? "cancel" : "length";
            } else {
                engine.bind(0);
                if (!req_ephemeral) from_slot(ids, &resumed_yielded_unread, &yielded_slot, req_prefill_only);
                if (resumed_yielded_unread == 0 && admit >= 0 && (size_t) admit < slots.size() &&
                    slots[(size_t) admit].yielded_unread > 0 && slots[(size_t) admit].held.size() < ids.size() &&
                    std::equal(slots[(size_t) admit].held.begin(), slots[(size_t) admit].held.end(), ids.begin())) {
                    resumed_yielded_unread = slots[(size_t) admit].yielded_unread;
                    yielded_slot = (size_t) admit;
                }
                // The BCO prompts of idle slots go with this read when it is text and they all fit in the read with
                // it.  A slot's sequence starts again for its prompt: what it held is gone (the server gave the slot
                // to them).
                ss.co_read.clear();
                ss.co_done = false;
                int64_t co_rows = n;
                for (const CoReq& c : co_set) {
                    if (admit < 0 || !pictures.at.empty() || !engine.co_reads() || c.slot == admit ||
                        slots[(size_t) c.slot].active || co_rows + (int64_t) c.ids.size() - 1 > engine.max_read() ||
                        (int64_t) c.ids.size() + 1 > engine.max_context() ||
                        std::any_of(co_used.begin(), co_used.end(), [&](const CoReq* u) { return u->slot == c.slot; }))
                        continue;
                    engine.bind(c.slot + 1);
                    engine.images(nullptr, 0);
                    engine.reset();
                    slots[(size_t) c.slot] = Slot{};
                    co_used.push_back(&c);
                    co_rows += (int64_t) c.ids.size() - 1;
                    ss.co_read.push_back({c.slot + 1, c.ids.data(), (int) c.ids.size() - 1});
                }
                engine.bind(0);
                ids_n = n;
                text = pictures.at.empty();
                ss.piece_calls = writing() ? 1 : kPiece;
                ss.piece_max_tokens = ss.prefill_slice.next_chunk(engine.max_rows(), writing(), all_cached_now());
                piece_start_at = 0;
                piece_t0 = Clock::now();
                if (!req_ephemeral) ss.maybe_shrink_host_ram(false);
                const int had = engine.cached_experts();
#if defined(STRATA_GPU_METAL)
                const bool vram_changed = engine.mind_vram(/*allow_grow=*/false);
#else
                const bool vram_changed = engine.mind_vram(/*allow_grow=*/true);
#endif
                if (vram_changed) {
                    ss.sync_policy_all_cached();
                    std::fprintf(stderr, "strata-poly: the expert cache %d -> %d experts (%.2f GiB) for the VRAM free "
                                         "now, %lld MiB left\n",
                                 had, engine.cached_experts(), engine.cached_gib(), (long long) engine.vram_free_mib());
                }
                maybe_emit_cache();
                pp_prev_st = ss.trace_events ? engine.stats() : strata::poly::Stats{};
                pp_chunk_t0 = Clock::now();
                pp_prev_at = 0;
                std::function<void()> capture_prefix;
                if (!req_ephemeral && ss.flags.o.auto_prefix_mib > 0 && pictures.at.empty() &&
                    ((prefix_at > 0 && prefix_at < n) || ss.flags.o.radix_prefix)) {
                    capture_prefix = [&]() {
                      try {
                        ss.drain_completed_prefix_saves();
                        auto try_auto_pin = [&](int64_t at) -> bool {
                            bool captured_new = false;
                            bool explicit_pin_hit = false;
                            std::string existing_disk;
                            if (ss.kept.pin_auto_prefix(at, &captured_new, &existing_disk, &explicit_pin_hit) !=
                                Conversations<Engine>::Restored::ok) {
                                return false;
                            }
                            if (!explicit_pin_hit && !ss.shared_prefix_dir.empty()) {
                                if (captured_new || existing_disk.empty()) {
                                    save_shared_prefix_file(ss, at, ids);
                                } else {
                                    std::error_code tec;
                                    std::filesystem::last_write_time(session_path(existing_disk),
                                                                     std::filesystem::file_time_type::clock::now(),
                                                                     tec);
                                }
                            }
                            return true;
                        };
                        int64_t pinned_deep = -1;
                        if (prefix_at > 0 && prefix_at < n && try_auto_pin(prefix_at)) pinned_deep = prefix_at;
                        if (ss.flags.o.radix_prefix) {
                            const int64_t fork_pos = ss.kept.active_fork_pos();
                            if (fork_pos >= ss.flags.o.auto_prefix_min && fork_pos < n && fork_pos != prefix_at &&
                                try_auto_pin(fork_pos)) {
                                pinned_deep = std::max(pinned_deep, fork_pos);
                            }
                            const int64_t branch_pos = ss.kept.reused_branch_pos();
                            if (branch_pos >= ss.flags.o.auto_prefix_min && branch_pos < n &&
                                branch_pos > pinned_deep) {
                                (void) try_auto_pin(branch_pos);
                            }
                        }
                      } catch (const std::exception& e) {
                        // --basinkv-pool-mib: no blocks for the capture's rows: no shared prefix this time, the
                        // request goes on (a lost block of this sequence still fails it)
                        if (!engine.basinkv_paged() || dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e) ||
                            !paged_error(e))
                            throw;
                        if (!paged_capture_skip_logged) {
                            std::fprintf(stderr, "strata-poly: shared prefix cache: capture skipped (%s); logged once\n",
                                         e.what());
                            paged_capture_skip_logged = true;
                        }
                      }
                    };
                }
                // the answer's tokens: generate() flushes after each one it shows on its own and once after the
                // tokens a verify step accepts, before the answer can end
                const std::function<void()> flush_stdout = []() { std::fflush(stdout); };
                r = ss.generate(
                    ids, pictures, pad, turn_at, max_new, s, lines.stop,
                    [&](int32_t t) {
                        first = t;
                        std::printf("T %d\n", (int) t);
                    },
                    [&](int64_t at, int64_t total, double ms, bool first) {
                        if (first) {
                            resume = at;
                            pp_prev_at = at;
                            piece_start_at = at;
                            if (ss.trace_events) {
                                pp_prev_at = at;
                                pp_prev_st = engine.stats();
                                pp_chunk_t0 = Clock::now();
                            }
                            std::printf("RESUME %lld\n", (long long) at);
                        } else {
                            if (ss.trace_events) trace_prefill_chunk(at, total);
                            std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                                        ms > 0.0 ? 1000.0 * (double) (at - resume) / ms : 0.0);
                        }
                        std::fflush(stdout);
                    },
                    (slots.empty() || req_prefill_only) ? nullptr : &between, req_prefill_only, prefix_at,
                    resumed_yielded_unread, capture_prefix ? &capture_prefix : nullptr, &flush_stdout,
                    &on_cache_change, extra_marks.empty() ? nullptr : &extra_marks, req_grammar.get(), req_ephemeral);
                co_ok = ss.co_done;
                ss.co_read.clear();
                if (r.ephemeral_refused) {
                    pictures.release_views();
                    std::printf("ERR ephemeral_would_evict\n");
                    std::fflush(stdout);
                    continue;
                }
                ss.kept.mark_cur_ephemeral(req_ephemeral);
                if (!req_ephemeral && ss.flags.o.auto_prefix_mib > 0 && r.gave_way < 0 && std::strcmp(r.finish, "cancel") != 0 &&
                    pictures.at.empty() && prefix_at > 0 && prefix_at < n) {
                    (void) ss.kept.pin_auto_prefix(prefix_at);
                }
                pictures.release_views();
            }
            if (r.gave_way >= 0) {
                const int64_t orig_unread =
                    std::max<int64_t>(resumed_yielded_unread, std::max<int64_t>(0, n - r.resume));
                engine.copy_seq(0, gives_to + 1);
                slots[(size_t) gives_to] = Slot{};
                slots[(size_t) gives_to].held = ss.kept.seq();
                slots[(size_t) gives_to].yielded_unread = orig_unread;
                slots[(size_t) gives_to].origin_lineage = ss.kept.current_lineage();
                slots[(size_t) gives_to].origin_prompt = ss.kept.current_turn_prompt_end();
                slots[(size_t) gives_to].incomplete_prefill = true;
                std::printf("YIELDED %d %lld\n", gives_to, (long long) r.gave_way);
            } else if (yielded_slot < slots.size()) {
                slots[yielded_slot].yielded_unread = 0;
            }
        } catch (const std::exception& e) {
            if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
            pictures.release_views();
            if (failed) return 1;   // step() said ERR: the slots' sequences are in no known state
            // --basinkv-pool-mib: other sequences the pool lost blocks of start again too (sequence 0 below)
            if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, true);
            seq0_lost = false;
            // the engine's state is unknown now: the conversation it was reading is lost
            ss.kept.drop();
            try { engine.end_read(); } catch (const std::exception& ce) {
                if (is_fatal_gpu_exception(ce)) exit_poly_fatal_gpu(ce.what());
            }
            try { engine.reset(); } catch (const std::exception& ce) {
                if (is_fatal_gpu_exception(ce)) exit_poly_fatal_gpu(ce.what());
            }
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        // STRATA_REQUEST_LINES=1: one stdout line per finished request, like Strata's own engine (the same summary, to
        // the log on stderr so echo_requests picks it up): prompts, cached, fresh tokens read, and both rates.  Any
        // drafts go in the tail (the server reads them from that; DONE below is what it uses for its figures).
        const double pp = r.prompt_ms > 0 ? 1000.0 * r.read / r.prompt_ms : 0.0;
        const double tg = r.decode_ms > 0 ? 1000.0 * r.produced / r.decode_ms : 0.0;
        std::fprintf(stderr, "strata serve: prompt %lld tokens = %lld reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s)",
                     n, (long long) r.resume, (long long) r.read, r.prompt_ms, pp, (long long) r.produced, r.decode_ms, tg);
        if (r.guessed > 0)   // MTP drafts: the ones guessed right of the total guesses made
            std::fprintf(stderr, ", drafts accepted %lld of %lld\n", (long long) r.guessed_right, (long long) r.guessed);
        else
            std::fprintf(stderr, "\n");
        // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
        //      <experts from VRAM> <experts> <RAM blobs> <file blobs> <file MB> <prompt tokens read> <offloaded>
        const strata::poly::Stats& now = engine.stats();
        const auto emit_single_request_done = [&]() {
            if (!ss.trace_events) return;
            char extra[384];
            std::snprintf(extra, sizeof(extra),
                          "\"prompt_tokens\":%lld,\"reused\":%lld,\"prompt_read\":%lld,"
                          "\"prompt_ms\":%.2f,\"generated\":%lld,\"decode_ms\":%.2f,\"finish\":\"%s\","
                          "\"drafts_offered\":%lld,\"drafts_accepted\":%lld",
                          (long long) n, (long long) r.resume, (long long) r.read, r.prompt_ms,
                          (long long) r.produced, r.decode_ms, r.finish ? r.finish : "",
                          (long long) r.guessed, (long long) r.guessed_right);
            emit_ttrace_stats("request_done", unix_ms_now(), r.prompt_ms + r.decode_ms, now, before, extra);
        };
        if (admit < 0) emit_single_request_done();
        // the cache's share of the experts looked up while answering: a prompt batch's go through VRAM either way
        const long long hits = now.gpu_experts - before.gpu_experts;
        const long long misses = now.cpu_experts - before.cpu_experts;
        std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld 0 0 0.0 %lld 0\n", (long long) r.produced, n,
                    r.prompt_ms, r.decode_ms, r.finish, (long long) r.guessed_right, (long long) r.guessed,
                    (long long) r.resume, hits, hits + misses, (long long) r.read);
        std::fflush(stdout);
        engine.trim();
        maybe_emit_cache();
        ss.kept.release();
        if (admit >= 0) {
            Slot& sl = slots[(size_t) admit];
            bool goes_on = std::strcmp(r.finish, "length") == 0 && first >= 0 && admit_max > 1 &&
                                 n + 2 <= engine.max_context();
            sl = Slot{};
            try {
                if (!ahead) engine.copy_seq(0, admit + 1);   // (one read ahead is in its slot's sequence already)
                sl.held = ahead ? ids : ss.kept.seq();
                sl.origin_lineage = ahead ? 0 : ss.kept.current_lineage();
                sl.origin_prompt = ahead ? n : ss.kept.current_turn_prompt_end();
                sl.incomplete_prefill = false;
            } catch (const std::exception& e) {
                if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                if (paged_error(e)) {
                    // The answer is done (DONE above); the slot cannot hold its sequence for a next turn: it starts
                    // again empty and the answer does not go on in it (BADM <slot> 0).
                    std::fprintf(stderr, "strata-poly: batch: %s; slot %d starts again\n", e.what(), admit);
                    if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, false);
                    end_slot((size_t) admit);
                    goes_on = false;
                } else {
                    std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                    std::printf("ERR %s\n", e.what());
                    std::fflush(stdout);
                    return 1;
                }
            }
            if (goes_on) {
                sl.active = true;
                sl.df2_draft_n = 0;
                sl.next = first;
                sl.produced = 1;
                sl.max_new = admit_max;
                sl.drafts_off = sl.drafts_acc = 0;
                sl.s = s;
                if (s.seed != 0) sl.rng.seed(s.seed + 1);
                sl.grammar = std::move(req_grammar);
                sl.t0 = Clock::now();
                sl.prompt_tokens = n;
                sl.reused = r.resume;
                sl.prompt_read = r.read;
                sl.prompt_ms = r.prompt_ms;
                sl.trace_start_st = before;
            } else {
                emit_single_request_done();
            }
            std::printf("BADM %d %d\n", admit, goes_on ? 1 : 0);
            std::fflush(stdout);
            admit = -1;
            drain_bstop_active();   // a BSTOP that came while it was admitted stops it now (or is dropped)
        }
        // The BCO prompts read with this one: their last tokens in one step, so that each slot holds its whole prompt
        // and the logits of its first token (Slot::first).  Each on its own in its BGEN took 14 ms of Qwen3.6 at
        // 12 GB, and the slots waited for all of them.
        if (co_ok && !co_used.empty()) {
            std::vector<int> seqs;
            std::vector<int32_t> last;
            for (const CoReq* c : co_used) {
                seqs.push_back(c->slot + 1);
                last.push_back(c->ids.back());
            }
            const bool guessing = engine.steps_guesses();
            std::vector<std::vector<float>> first_logits(co_used.size());
            try {
                if (guessing) {
                    std::vector<int32_t> no_guess(seqs.size(), -1);
                    std::vector<int> ones(seqs.size(), 1);
                    engine.step(seqs.data(), last.data(), (int) seqs.size(), no_guess.data());
                    for (size_t i = 0; i < co_used.size(); ++i) {
                        const float* lg = engine.logits_of((int) i);
                        first_logits[i].assign(lg, lg + engine.n_vocab());
                    }
                    engine.keep_step(ones.data());
                } else {
                    engine.step(seqs.data(), last.data(), (int) seqs.size());
                    for (size_t i = 0; i < co_used.size(); ++i) {
                        const float* lg = engine.logits_of((int) i);
                        first_logits[i].assign(lg, lg + engine.n_vocab());
                    }
                }
            } catch (const std::exception& e) {
                if (is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
                if (paged_error(e)) {
                    // The co-read slots are in no known state: they start again empty and get no BCOK, so their
                    // BGENs read their prompts alone.
                    std::fprintf(stderr, "strata-poly: batch: %s; the co-read slots start again\n", e.what());
                    engine.abandon_pending();   // the step's rows were not kept
                    if (const auto* bl = dynamic_cast<const strata::poly::BasinKvBlockLost*>(&e)) lost(*bl, false);
                    for (const CoReq* c : co_used) end_slot((size_t) c->slot);
                    std::fflush(stdout);
                    co_used.clear();
                } else {
                    std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                    std::printf("ERR %s\n", e.what());
                    std::fflush(stdout);
                    return 1;
                }
            }
            for (size_t i = 0; i < co_used.size(); ++i) {
                Slot& sl = slots[(size_t) co_used[i]->slot];
                sl.held = co_used[i]->ids;
                sl.first = std::move(first_logits[i]);
                std::printf("BCOK %d %zu\n", co_used[i]->slot, sl.held.size());
            }
            std::fflush(stdout);
            co_due = co_used.size();
        }
        if (ms_since(saved) >= kProfileSaveMs) {
            try {
                engine.save_profile();
            } catch (const std::exception& e) {   // the next start's cache is the worse for it, this run is not
                std::fprintf(stderr, "strata-poly: %s\n", e.what());
            }
            saved = Clock::now();
        }
    }
    std::fprintf(stderr, "strata-poly: %lld of %lld prompt tokens were not read again (%.1f%%); %zu conversations "
                         "parked in %zu MiB, %zu pushed out; %lld MiB of VRAM free at the end\n",
                 ss.reused, ss.asked, ss.asked > 0 ? 100.0 * (double) ss.reused / (double) ss.asked : 0.0,
                 ss.kept.parked(), ss.kept.parked_bytes() >> 20, ss.kept.evictions(), (long long) engine.vram_free_mib());
    return 0;
}

// The n most likely next tokens with their probabilities, to hold against another engine's on the same prompt.
void print_top(const float* logits, int n_vocab, int n) {
    std::vector<int> order((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[(size_t) i] = i;
    n = std::min(n, n_vocab);
    std::partial_sort(order.begin(), order.begin() + n, order.end(),
                      [logits](int a, int b) { return logits[a] > logits[b]; });
    const float top = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) (logits[i] - top));
    std::fprintf(stderr, "top");
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, " %d:%.6g", order[(size_t) i], std::exp((double) (logits[order[(size_t) i]] - top)) / sum);
    std::fprintf(stderr, "\n");
}

int once(Session& ss, const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, long long max_new,
         const Sampling& s, int top_probs, PolyGrammarState* grammar = nullptr) {
    std::atomic<bool> stop{false};
    std::string out;
    ss.reads_logits = top_probs > 0;
    const Session::Result r = ss.generate(
        ids, pictures, pad, -1, max_new, s, stop,
        [&](int32_t t) {
            if (top_probs > 0) print_top(ss.picked_from, ss.engine.n_vocab(), top_probs);
            out += (out.empty() ? "" : ",") + std::to_string(t);
        },
        [](int64_t, int64_t, double, bool) {}, nullptr, false, -1, 0, nullptr, nullptr, nullptr, nullptr, grammar);
    std::printf("%s\n", out.c_str());
    const strata::poly::Stats& st = ss.engine.stats();
    const double experts = (double) std::max<int64_t>(st.gpu_experts + st.cpu_experts, 1);
    std::fprintf(stderr,
                 "prompt %lld tokens %.1f tok/s, generated %lld tokens %.2f tok/s (%s); experts from VRAM %.1f%%, "
                 "CPU experts %.1f ms/token, router wait %.1f ms/token, %lld experts swapped into VRAM, "
                 "%lld experts uploaded ahead for %lld uses, %lld left out, %lld of %lld guessed tokens right\n",
                 (long long) r.read, r.prompt_ms > 0 ? 1000.0 * (double) r.read / r.prompt_ms : 0.0,
                 (long long) r.produced, r.decode_ms > 0 ? 1000.0 * (double) (r.produced - 1) / r.decode_ms : 0.0,
                 r.finish, 100.0 * (double) st.gpu_experts / experts, st.cpu_ms / (double) std::max<int64_t>(st.tokens, 1),
                 st.route_wait_ms / (double) std::max<int64_t>(st.tokens, 1), (long long) st.swapped_experts,
                 (long long) st.ahead_sent, (long long) st.ahead_used, (long long) st.tail_experts,
                 (long long) r.guessed_right, (long long) r.guessed);
    if (st.tmac_cpu_experts > 0)
        std::fprintf(stderr, "strata-poly: cold T-MAC LUT handled %lld of %lld CPU expert calls (%.1f%%)\n",
                     (long long) st.tmac_cpu_experts, (long long) st.cpu_experts,
                     100.0 * (double) st.tmac_cpu_experts / (double) std::max<int64_t>(st.cpu_experts, 1));
    if (st.deferred_experts > 0)
        std::fprintf(stderr, "strata-poly: deferred %lld CPU expert evaluations\n", (long long) st.deferred_experts);
    return 0;
}

// --check-batch K: K prompts, the --tokens one without its first 0, 1, ... K-1 tokens, each answered greedily on
// its own and then all of them together in their own sequences (Engine::step()).  With --check-stagger the
// sequences differ in all but the model: sequence j's prompt is the first n >> 3 (K - 1 - j) tokens of --tokens' n
// (at least 16), it is read once the others have taken j * max_new / (2K) steps, and it writes max_new - j * max_new
// / K tokens, so that the last steps are the first sequence's alone.  Returns 1 when a token differs.
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new, bool stagger,
                int batch_mtp_cap = 0) {
    const auto read = [&](const std::vector<int32_t>& p) {
        engine.reset();
        for (size_t i = 0; i < p.size(); i += (size_t) engine.max_rows()) {
            const int m = (int) std::min(p.size() - i, (size_t) engine.max_rows());
            engine.eval(p.data() + i, m, i + (size_t) m == p.size());
        }
        return (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
    };
    std::vector<std::vector<int32_t>> want((size_t) k), got((size_t) k), prompt((size_t) k);
    std::vector<long long> wants((size_t) k, max_new), joins((size_t) k, 0);
    for (int j = 0; j < k; ++j) {
        if (!stagger) {
            prompt[(size_t) j].assign(ids.begin() + j, ids.end());
            continue;
        }
        const int shift = std::min(3 * (k - 1 - j), 63);   // (k of 23 or more would shift by 64 or more)
        const size_t n = std::min(ids.size(), std::max<size_t>(16, ids.size() >> shift));
        prompt[(size_t) j].assign(ids.begin(), ids.begin() + (std::ptrdiff_t) n);
        wants[(size_t) j] = max_new - j * max_new / k;
        joins[(size_t) j] = j * max_new / (2 * k);
    }
    std::vector<int32_t> next((size_t) k);
    for (int j = 0; j < k; ++j) {
        engine.bind(0);
        int32_t t = read(prompt[(size_t) j]);
        for (long long n = 0; n < wants[(size_t) j]; ++n) {
            want[(size_t) j].push_back(t);
            engine.eval(&t, 1, true);
            t = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
        }
    }
    // a sequence's prompt is read on its own sequence when it joins: before the first step, or between two steps of
    // the others
    double read_ms = 0;
    std::vector<bool> joined((size_t) k, false);
    const auto join = [&](long long step) {
        const Clock::time_point t0 = Clock::now();
        for (int j = 0; j < k; ++j)
            if (!joined[(size_t) j] && joins[(size_t) j] <= step) {
                engine.bind(j + 1);
                next[(size_t) j] = read(prompt[(size_t) j]);
                joined[(size_t) j] = true;
            }
        engine.bind(0);
        read_ms += ms_since(t0);
    };
    join(0);
    const Clock::time_point t1 = Clock::now();
    // --batch-mtp: each sequence guesses the token after its next one, a step checks the guesses, and a sequence
    // that has its max_new tokens leaves the steps.
    // Native batched DFlash2: multi-slot draft_slots() + fixed-graph {2,4,6,8} bucketing + RO verify.
    const bool guessing = engine.steps_guesses();
    const bool use_batch_df2 = !guessing && engine.batch_df2_active();
    const strata::poly::PolyDf2BucketConfig df2_cfg =
        strata::poly::parse_poly_df2_buckets(std::getenv("STRATA_POLY_BATCH_DF2_BUCKETS"), /*default_on=*/true);
    const bool use_fixed_graph = strata::poly::poly_batch_fixed_graph_enabled();
    long long steps = 0, offered = 0, right = 0;
    std::vector<int> live, kept, draft_live;
    std::vector<int32_t> feed, guess, draft_feed, draft_out;
    std::vector<size_t> draft_idx;
    std::vector<std::array<int32_t, strata::poly::DFlash2Drafter::kMaxDrafts>> slot_df2_d((size_t) k);
    std::vector<int> slot_df2_n((size_t) k, 0);
    std::vector<int64_t> slot_pos((size_t) k, 0);
    for (int j = 0; j < k; ++j) slot_pos[(size_t) j] = (int64_t) prompt[(size_t) j].size();
    size_t rr = 0;
    long long tokens = 0;
    while (true) {
        if (stagger) join(steps);
        live.clear();
        feed.clear();
        guess.clear();
        for (int j = 0; j < k; ++j)
            if (joined[(size_t) j] && (long long) got[(size_t) j].size() < wants[(size_t) j]) {
                live.push_back(j + 1);
                feed.push_back(next[(size_t) j]);
            }
        if (live.empty()) break;
        if (use_batch_df2 && (int) live.size() >= 2 &&
            (int) live.size() <= strata::poly::DFlash2Drafter::kMaxBatchSlots) {
            const int n_live = (int) live.size();
            const int total_slots = std::max(k, engine.sequences() - 1);
            std::vector<int> pad_seqs;
            if (use_fixed_graph) {
                for (int s = 1; s <= total_slots; ++s) {
                    const int j = s - 1;
                    if (j >= k || !joined[(size_t) j]) pad_seqs.push_back(s);
                }
            }
            const int target_p =
                use_fixed_graph
                    ? strata::poly::poly_df2_prefix_bucket(n_live - 1, total_slots, n_live, /*min_active=*/2, 1)
                    : 0;
            const int P = (target_p > n_live && (target_p - n_live) <= (int) pad_seqs.size() &&
                           target_p <= strata::poly::DFlash2Drafter::kMaxBatchSlots)
                              ? target_p
                              : n_live;
            const int block_cap = std::max(0, engine.batch_df2_block_size() - 1);
            const int max_rows = engine.batch_df2_max_rows();
            const int W = strata::poly::poly_df2_bucket_extra(df2_cfg, P, block_cap, block_cap, block_cap, max_rows);
            if (W > 0) {
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_s{};
                std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_a{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_p0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_nn{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> pre_j{};
                int n_pre = 0;
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    if (slot_df2_n[(size_t) j] < W && engine.batch_df2_slot_ready(live[(size_t) i])) {
                        pre_s[(size_t) n_pre] = live[(size_t) i];
                        pre_a[(size_t) n_pre] = next[(size_t) j];
                        pre_p0[(size_t) n_pre] = slot_pos[(size_t) j];
                        pre_nn[(size_t) n_pre] = 0;
                        pre_j[(size_t) n_pre] = j;
                        ++n_pre;
                    }
                }
                if (n_pre > 0) {
                    std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots *
                                            strata::poly::DFlash2Drafter::kMaxDrafts>
                        pre_d{};
                    if (engine.draft_batch_df2(pre_s.data(), pre_a.data(), pre_p0.data(), pre_nn.data(), n_pre, W,
                                               pre_d.data(), nullptr, false, nullptr)) {
                        for (int m = 0; m < n_pre; ++m) {
                            const int j = pre_j[(size_t) m];
                            for (int d = 0; d < W; ++d)
                                slot_df2_d[(size_t) j][(size_t) d] =
                                    pre_d[(size_t) m * strata::poly::DFlash2Drafter::kMaxDrafts + (size_t) d];
                            slot_df2_n[(size_t) j] = W;
                        }
                    }
                }
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_seqs{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_counts{};
                std::array<uint8_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_pad{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_first{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_pos0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_eff_w{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> b_kept{};
                std::vector<int32_t> b_toks((size_t) P * (size_t) (1 + W), 0);
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    const int eff_w = std::min(W, slot_df2_n[(size_t) j]);
                    b_seqs[(size_t) i] = live[(size_t) i];
                    b_counts[(size_t) i] = 1 + W;
                    b_pad[(size_t) i] = 0;
                    b_first[(size_t) i] = i * (1 + W);
                    b_pos0[(size_t) i] = slot_pos[(size_t) j];
                    b_eff_w[(size_t) i] = eff_w;
                    b_toks[(size_t) b_first[(size_t) i]] = next[(size_t) j];
                    for (int d = 0; d < W; ++d) {
                        b_toks[(size_t) (b_first[(size_t) i] + 1 + d)] =
                            (d < eff_w) ? slot_df2_d[(size_t) j][(size_t) d] : 0;
                    }
                }
                for (int i = n_live; i < P; ++i) {
                    b_seqs[(size_t) i] = pad_seqs[(size_t) (i - n_live)];
                    b_counts[(size_t) i] = 1 + W;
                    b_pad[(size_t) i] = 1;
                    b_first[(size_t) i] = i * (1 + W);
                    b_pos0[(size_t) i] = 0;
                    b_eff_w[(size_t) i] = 0;
                    b_kept[(size_t) i] = 0;
                }
                engine.step_picks();
                engine.step_batch(b_seqs.data(), b_toks.data(), b_counts.data(), P, b_pad.data());
                ++steps;
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    const int row0 = b_first[(size_t) i];
                    const int eff_w = b_eff_w[(size_t) i];
                    got[(size_t) j].push_back(next[(size_t) j]);
                    ++tokens;
                    int kept_n = 1;
                    int32_t t = engine.picked(row0);
                    offered += eff_w;
                    for (int d = 0; d < eff_w; ++d) {
                        if ((long long) got[(size_t) j].size() >= wants[(size_t) j]) {
                            if (t == b_toks[(size_t) (row0 + 1 + d)]) ++right;
                            break;
                        }
                        if (t != b_toks[(size_t) (row0 + 1 + d)]) break;
                        got[(size_t) j].push_back(t);
                        ++tokens;
                        ++right;
                        ++kept_n;
                        t = engine.picked(row0 + 1 + d);
                    }
                    next[(size_t) j] = t;
                    b_kept[(size_t) i] = kept_n;
                    slot_pos[(size_t) j] += kept_n;
                    slot_df2_n[(size_t) j] = 0;
                }
                engine.keep_step_batch(b_kept.data());
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_s{};
                std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_a{};
                std::array<int64_t, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_p0{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_nn{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_f{};
                std::array<int, strata::poly::DFlash2Drafter::kMaxBatchSlots> post_j{};
                int n_post = 0;
                for (int i = 0; i < n_live; ++i) {
                    const int j = live[(size_t) i] - 1;
                    if ((long long) got[(size_t) j].size() < wants[(size_t) j]) {
                        post_s[(size_t) n_post] = b_seqs[(size_t) i];
                        post_a[(size_t) n_post] = next[(size_t) j];
                        post_p0[(size_t) n_post] = b_pos0[(size_t) i];
                        post_nn[(size_t) n_post] = b_kept[(size_t) i];
                        post_f[(size_t) n_post] = b_first[(size_t) i];
                        post_j[(size_t) n_post] = j;
                        ++n_post;
                    }
                }
                if (n_post > 0) {
                    const int next_tp =
                        use_fixed_graph ? strata::poly::poly_df2_prefix_bucket(n_post - 1, total_slots, n_post, 2, 1)
                                        : 0;
                    const int next_p = (next_tp > n_post) ? next_tp : n_post;
                    const int next_w =
                        (n_post >= 2)
                            ? strata::poly::poly_df2_bucket_extra(df2_cfg, next_p, block_cap, block_cap, block_cap,
                                                                  max_rows)
                            : 1;
                    if (next_w > 0) {
                        std::array<int32_t, strata::poly::DFlash2Drafter::kMaxBatchSlots *
                                                strata::poly::DFlash2Drafter::kMaxDrafts>
                            post_d{};
                        if (engine.draft_batch_df2(post_s.data(), post_a.data(), post_p0.data(), post_nn.data(), n_post,
                                                   next_w, post_d.data(), nullptr, true, post_f.data())) {
                            for (int m = 0; m < n_post; ++m) {
                                const int j = post_j[(size_t) m];
                                for (int d = 0; d < next_w; ++d)
                                    slot_df2_d[(size_t) j][(size_t) d] =
                                        post_d[(size_t) m * strata::poly::DFlash2Drafter::kMaxDrafts + (size_t) d];
                                slot_df2_n[(size_t) j] = next_w;
                            }
                        }
                    }
                }
                continue;
            }
        }
        for (size_t i = 0; i < live.size(); ++i) got[(size_t) live[i] - 1].push_back(feed[i]);
        if (guessing) {
            // #2005 batch MTP chain cap: pre-filter slots that still want another token and fit in step_rows_alone()
            guess.assign(live.size(), -1);
            const int row_budget = std::max(0, engine.step_rows_alone() - (int) live.size());
            const int cap = batch_mtp_cap > 0 ? std::min(row_budget, batch_mtp_cap) : row_budget;
            if (cap > 0 && !live.empty()) {
                draft_live.clear();
                draft_feed.clear();
                draft_idx.clear();
                const size_t n_live = live.size();
                const size_t start = rr % n_live;
                for (size_t m = 0; m < n_live && (int) draft_live.size() < cap; ++m) {
                    const size_t idx = (start + m) % n_live;
                    if ((long long) got[(size_t) live[idx] - 1].size() >= wants[(size_t) live[idx] - 1]) continue;
                    draft_live.push_back(live[idx]);
                    draft_feed.push_back(feed[idx]);
                    draft_idx.push_back(idx);
                }
                if (!draft_live.empty()) {
                    draft_out.resize(draft_live.size());
                    engine.draft_many(draft_live.data(), draft_feed.data(), (int) draft_live.size(), draft_out.data());
                    for (size_t m = 0; m < draft_idx.size(); ++m) {
                        guess[draft_idx[m]] = draft_out[m];
                        offered += draft_out[m] >= 0;
                    }
                    rr = (start + 1) % n_live;
                }
            }
            engine.step_picks();
            engine.step(live.data(), feed.data(), (int) live.size(), guess.data());
        } else {
            engine.step_picks();
            engine.step(live.data(), feed.data(), (int) live.size());
        }
        ++steps;
        tokens += (long long) live.size();
        kept.assign(live.size(), 1);
        for (size_t i = 0, row = 0; i < live.size(); ++i) {
            const size_t j = (size_t) live[i] - 1;
            int32_t t = engine.picked((int) row);
            const bool guessed = guessing && guess[i] >= 0;
            if (guessed && t == guess[i]) {
                got[j].push_back(t);
                kept[i] = 2;
                ++right;
                t = engine.picked((int) row + 1);
            }
            next[j] = t;
            slot_pos[j] += kept[i];
            slot_df2_n[j] = 0;
            row += guessed ? 2 : 1;
        }
        if (guessing) engine.keep_step(kept.data());
    }
    for (int j = 0; j < k; ++j) got[(size_t) j].resize((size_t) wants[(size_t) j]);
    const double step_ms = ms_since(t1);
    if (guessing)
        std::fprintf(stderr, "check-batch: --batch-mtp: %lld steps, %lld of %lld guesses right\n", steps, right,
                     offered);
    else if (use_batch_df2 && offered > 0)
        std::fprintf(stderr, "check-batch: batch-df2: %lld steps, %lld of %lld drafts right (%.1f%%)\n", steps, right,
                     offered, 100.0 * (double) right / (double) offered);
    int rc = 0;
    for (int j = 0; j < k; ++j) {
        size_t same = 0;
        while (same < want[(size_t) j].size() && want[(size_t) j][same] == got[(size_t) j][same]) ++same;
        std::fprintf(stderr, "check-batch: sequence %d: the first %zu of %lld tokens as on its own\n", j + 1, same,
                     wants[(size_t) j]);
        if (same < want[(size_t) j].size()) rc = 1;
    }
    if (stagger)   // the steps' time with the prompts read between them
        std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %lld tokens in all in %.0f ms\n",
                     k, read_ms, steps, tokens, step_ms);
    else
        std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %lld tokens in %.0f ms (%.1f tok/s "
                             "together)\n",
                     k, read_ms, steps, tokens, step_ms, step_ms > 0 ? 1000.0 * (double) tokens / step_ms : 0.0);
    return rc;
}

void usage() {
#if defined(STRATA_GPU_METAL)
    std::fprintf(stderr, "Metal defaults: optimized expert overlap and compact MMQ (disable: --no-metal-optimize), "
                         "--metal-memory legacy|balanced (default balanced)\n");
#endif
    std::fprintf(stderr,
                 "usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "  --shard PATH           further GGUF file of the model, repeatable: a renamed or\n"
                 "                         metadata-stripped split the loader cannot derive from the\n"
                 "                         split metadata (each named file is opened as a shard)\n"
                 "  --max-context N        tokens the attention caches hold (default 8192)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: 70%% of the usable\n"
                 "                         CPUs; all of them in a container with a CPU quota)\n"
                 "  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a\n"
                 "                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,\n"
                 "                         when the PC's free RAM is within 4 GiB of the model's files, and then\n"
                 "                         kept whole; else half of it after the first request)\n"
                 "  --max-vram-mib N       opt-in per-model VRAM ceiling in MiB (0 disables; also\n"
                 "                         STRATA_MAX_VRAM_MIB; CLI overrides env)\n"
                 "  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,\n"
                 "                         which is then the margin left outside), keep it for the whole run and move\n"
                 "                         it between the expert cache and the attention caches as the context grows\n"
                 "                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)\n"
                 "  --vram-physical        size the expert cache (and --vram-pool) and the runtime pressure guard\n"
                 "                         from the card's physical free VRAM (NVML on Windows NVIDIA) rather than\n"
                 "                         the Windows DXGI budget, which keeps about 1 GB of an 8 GB card unused\n"
                 "                         (also STRATA_VRAM_PHYSICAL=1; --vram-pool-physical is the same); only\n"
                 "                         for a GPU that drives no display (auto-enabled on single-GPU Windows\n"
                 "                         NVIDIA compute-only hybrid GPUs when unset; STRATA_VRAM_PHYSICAL=0 disables)\n"
                 "  --layer-split S        the model's layers across the CUDA devices this process sees, in their\n"
                 "                         order: S is auto (by each card's free VRAM) or the first layer of each\n"
                 "                         later card, as 20 or 20,30 (default: the first card alone)\n"
                 "  --expert-gpu N         Inkling 2: CUDA device N holds the routed experts the first card has no room\n"
                 "                         for, as many as fit, and computes them for an answer's tokens; the CPU\n"
                 "                         takes the rest (default: none)\n"
                 "  --expert-gpu-reserve-mib N  VRAM that device keeps free beside them (default 512)\n"
                 "  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n"
                 "                         exit and by --serve after an answer, every 10 s at most\n"
                 "  --no-gpu-experts       keep every routed expert on the CPU\n"
                 "  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n"
                 "                         (default: on the node whose memory holds most of the experts)\n"
                 "  --pin-workers MODE     Linux: keep each CPU thread on one CPU.  auto: one thread a performance\n"
                 "                         core but the first, then the efficiency cores; or a list such as 2,4,6-9\n"
                 "                         (default off: the system places them; also STRATA_POLY_PIN_WORKERS)\n"
                 "  --window N             the most tokens that go through the model at once while an answer is\n"
                 "                         written: the one that is known and guesses at the ones after it, which\n"
                 "                         count when they turn out right (1 = no guesses; default 8, of which\n"
                 "                         the block guesses 3, and 4 for GLM 5.3 Flash)\n"
                 "  --lookup N             guess what followed an earlier repeat of the last N or more tokens\n"
                 "                         (default 3, 0 = never)\n"
                 "  --partial-window N     Metal, when not every expert fits in memory and --window is not given:\n"
                 "                         a window of N (3 to 8) in place of the automatic 2.  The draft block's\n"
                 "                         guesses start at 2 tokens an answer and widen while they are right; a\n"
                 "                         repeat of the conversation may fill all N.  Costs two more snapshots of\n"
                 "                         the recurrent state (Qwen4 35B: +126 MiB, +63 with --snap-dtype fp16)\n"
                 "                         (default 0 = off)\n"
                 "  --no-draft             do not run the block that guesses ahead\n"
                 "  --draft-model PATH     external draft block (.gguf), Gemma 4 assistant (.gguf), or Qwen4 DFlash2\n"
                 "                         drafter (directory with config.json + model.safetensors, or .safetensors)\n"
                 "  --dflash2 PATH         alias for --draft-model PATH (Qwen4 DFlash2 speculative drafter)\n"
                 "  --dmtp DIR             opt-in Qwen4 DMTP cascade drafter directory (config.json + model.safetensors;\n"
                 "                         co-loads with native MTP; also STRATA_POLY_DMTP_DIR; strictly opt-in)\n"
                 "  --dmtp-weights FMT     DMTP projection weight format: auto (default: nvfp4 on sm_120+, q8 on sm_80/89\n"
                 "                         and HIP), nvfp4, q8, or bf16 (also STRATA_POLY_DMTP_WEIGHTS)\n"
                 "  --dmtp-full-window N   DMTP layer-4 full-attention window cap: auto (default), 0 (uncapped), or N >= 1\n"
                 "                         (also STRATA_POLY_DMTP_FULL_WINDOW)\n"
                 "  --dmtp-conf-cut F      DMTP cumulative confidence cutoff base in [0, 1] (default auto = 0.35 with 0.65x\n"
                 "                         adaptive scale; 0 or off = disabled; also STRATA_POLY_DMTP_CONF_CUT)\n"
                 "  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n"
                 "                         131072 for Qwen3.6, Ornith and Tiel, all of it for the others; 0 = all)\n"
                 "  --draft-vocab-file PATH  opt-in curated draft vocabulary file of raw int32 token ids (e.g.\n"
                 "                         terminal/data/draft_vocab.bin, 106K EN+CJK; qwen4exp DFlash2/MTP;\n"
                 "                         also STRATA_QWEN4_DRAFT_VOCAB_FILE; target head untouched)\n"
                 "  --draft-head-q4        opt-in 4-bit (Q4_0) draft LM head copy for qwen4exp DFlash2/MTP\n"
                 "                         (CUDA/HIP; also STRATA_QWEN4_DRAFT_HEAD_Q4=1; target head untouched)\n"
                 "  --hc-fp8               opt-in Qwen4 row-scaled FP8 E4M3 Hyper-Connection rows on CUDA SM89+\n"
                 "                         (quantizes eligible HC weights at load before expert cache; also\n"
                 "                         STRATA_POLY_HC_FP8=1; default off)\n"
                 "  --draft-screen         opt-in universal 2-bit shortlist + exact rescoring draft head\n"
                 "                         (CUDA/HIP; DFlash2, DMTP & MTP; also STRATA_POLY_DRAFT_SCREEN=1;\n"
                 "                         full 248K vocab, target head untouched)\n"
                 "  --mtp-window N         MTP draft block window size (1..--window; default: 8 on Qwen4 when --window>=8,\n"
                 "                         else 4; also STRATA_POLY_MTP_WINDOW; 4 = legacy rollback)\n"
                 "  --leviathan            opt-in exact Leviathan lossless rejection sampling for temperature > 0\n"
                 "                         speculative decode (DFlash2, DMTP & MTP; also STRATA_POLY_LEVIATHAN=1)\n"
                 "  --stochastic-mtp       enable stochastic top-16 MTP drafting under --leviathan (implies --leviathan;\n"
                 "                         --no-stochastic-mtp or STRATA_POLY_STOCHASTIC_MTP=0 rolls back to one-hot MTP)\n"
                 "  --draw-temp F          draft draw temperature scale under --leviathan (default 0.4;\n"
                 "                         also STRATA_POLY_DRAW_TEMP; STRATA_POLY_MTP_DRAW_TEMP overrides MTP)\n"
                 "  --batch-mtp-cap N      cap drafted slots per --batch-mtp step (0 = auto row budget; also\n"
                 "                         STRATA_POLY_BATCH_MTP_CAP)\n"
                 "  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n"
                 "                         as a CUDA graph and replayed)\n"
                 "  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n"
                 "                         the conversation grows, the expert cache having the rest until then)\n"
                 "  --kv-resident N        attention-cache cells kept resident in VRAM, streaming the rest from host\n"
                 "                         RAM (default: 0 = all of them in VRAM; with --kv-whole, fully resident)\n"
                 "  --kv-block-cache [N]   Qwen4, --kv fp16, q8_0, q4_0 or nvfp4, CUDA or HIP: keep the attention cache in pinned RAM behind a VRAM cache of\n"
                 "                         N 4-cell blocks a layer (a multiple of 32, default 4096; the ring is 4096 rows). A\n"
                 "                         prompt is read with the whole cache in VRAM and the cache is cut when it ends, so decode\n"
                 "                         leaves VRAM to the experts: the same bits as the same --kv format without it\n"
                 "                         (with the default-on fused kernels rolled back; see docs). Not with --kv-resident or --basinkv\n"
                 "  --kv-block-stage-above N  with --kv-block-cache: cut the cache only when a prompt ends at N tokens or more\n"
                 "                         (default 1024; 0 = never stage: the block cache is used from the start)\n"
                 "  --basinkv              opt-in BasinKV sparse KV offload + lookahead prefetch (qwen35moe / clover_moe / qwen4exp /\n"
                 "                         inkling2, CUDA/HIP/Metal; alias: --kv-sparse). Keeps a fixed FP16 hot slab in VRAM and\n"
                 "                         offloads full history to pinned RAM with GPU block summary index\n"
                 "  --basinkv-resident N   BasinKV hot-slab tokens per layer, multiple of 256 >= 256 (default 2048)\n"
                 "  --basinkv-cap N        BasinKV max cold blocks admitted per KV head per step, 1..64 (default 8)\n"
                 "  --basinkv-index M      BasinKV GPU block index: quest (INT8 shrunk-box, default) or sphere (INT4 WHT)\n"
                 "  --basinkv-kv-quant Q   BasinKV host KV storage format: int8 (default) or wht_int4\n"
                 "  --basinkv-hot-quant Q  opt-in BasinKV GPU hot-slab format: fp16 (default) or q8_0 (~47%% less hot VRAM)\n"
                 "  --basinkv-qsa          pick BasinKV's blocks with the model's own QSA indexer instead of the quest /\n"
                 "                         sphere index (qwen4exp; keeps trunk indexers resident; eager decode, no CUDA graph)\n"
                 "  --basinkv-pool-mib X   opt-in, CUDA/Metal: one shared pool of BasinKV cold blocks for all sequences,\n"
                 "                         X MiB, auto, or 0/off (default off: each sequence keeps its own full cold area)\n"
                 "  --basinkv-paged        the same as --basinkv-pool-mib auto\n"
                 "  --basinkv-alpha F      BasinKV Quest shrunk-box radius weight in [0, 1] (default -1 = auto:\n"
                 "                         0.25 for head_dim >= 256, 1.0 below)\n"
                 "  --basinkv-beta F       BasinKV SphereIndex subspace radius weight >= 0 (default 0.10)\n"
                 "  --ple-direct           opt-in: read a qwen4exp PLE n-gram table's rows straight from disk through the\n"
                 "                         Direct n-gram row reader the Flash Next engine uses (unbuffered reads / F_NOCACHE\n"
                 "                         on macOS, a ~100 MB row cache sized by STRATA_PLE_CACHE_ROWS, SSD keep-alive) in\n"
                 "                         place of a host map of its file (also STRATA_PLE_DIRECT=1)\n"
                 "  --ple-mmap             map the qwen4exp PLE table on host (the default, except on SYCL, where\n"
                 "                         --ple-direct is; also STRATA_PLE_DIRECT=0).\n"
                 "                         STRATA_PLE_DIRECT=auto: the direct reader when host RAM is under the\n"
                 "                         table plus 8 GiB, else the map.  A flag overrides the variable\n"
                 "  --ple-gguf PATH        opt-in: take a qwen4exp PLE n-gram table (per_layer_token_embd.weight) from\n"
                 "                         this GGUF instead of the model shards (format and width read from the file)\n"
                 "  --kv fmt               the K and V attention caches' format, opt-in: fp16 (default,\n"
                 "                         unchanged); q8_0 (ggml Q8_0 blocks: half the KV VRAM, slightly\n"
                 "                         different answers; qwen35moe's, kolibri1's, Flint's and Inkling 2's,\n"
                 "                         which takes it on CUDA and HIP, not Metal); q4_0 (ggml Q4_0\n"
                 "                         blocks: 4-bit KV cache, 47%% smaller Host/PCIe footprint with --kv-resident);\n"
                 "                         nvfp4 (alias fp4, Qwen4 on CUDA SM80+: native unrotated E2M1 + UE4M3 per\n"
                 "                         16 values, 576 B/cell, ~47%% smaller KV VRAM than q8_0);\n"
                 "                         int8 / int8k (Gemma 4's:\n"
                 "                         the same Q8_0 rule with the codes and their deltas in two arrays, so a\n"
                 "                         reader takes four codes to a load; int8k keeps the keys' side\n"
                 "                         quantized and the values' in fp16); fp8 (Inkling 2's: the caches in\n"
                 "                         8 bits, about 0.7 GB less VRAM at a 32K context)\n"
#if defined(STRATA_GPU_METAL)
                 "                         Metal default: q8_0 for a compatible Qwen35MoE geometry, else fp16\n"
#endif
                 "  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n"
                 "                         into VRAM, in place of cached ones it uses less (default 64, Inkling 2: 128;\n"
                 "                         up to 256; 0 = the cache stays as it was loaded)\n"
                 "  --swap-adaptive        opt-in: throttle follow() expert swap bursts by available host RAM to avoid\n"
                 "                         unified-memory swap stalls (default off; STRATA_METAL_SWAP_ADAPTIVE=1)\n"
                 "  --ram-experts-mib N    hold N MiB of RAM for the experts outside VRAM, during answers too: the ones\n"
                 "                         used most lately; the rest stay in the file cache for other programs to take,\n"
                 "                         and are read back when a token needs them (default: all of them when they\n"
                 "                         fit in the RAM that is free, else what is free less 4 GiB; -1: all of them)\n"
                 "  --pool-uncached        opt-in: read cold experts outside VRAM into the bounded RAM pool bypassing\n"
                 "                         the OS file cache (F_NOCACHE on macOS, O_DIRECT on Linux). The pool uses\n"
                 "                         the RAM budget left after any cold LUT reservation. Pair with\n"
                 "                         --ram-experts-mib N. --no-pool-uncached turns the opt-in off;\n"
                 "                         STRATA_POOL_UNCACHED overrides both flags\n"
                 "  --lock-experts         keep the experts outside VRAM in RAM, so the system cannot give it to other\n"
                 "                         programs: with --ram-experts-mib N, pins up to N MiB (clamped to safe RAM)\n"
                 "                         into --cold-lut / pool; else pins into pinned memory or locked file pages\n"
                 "  --cold-lut-cache MODE  auto caches beside the GGUF (default), off uses heap, PATH selects a cache file\n"
                 "                         STRATA_COLD_LUT_CACHE sets the default for both cold LUT modes\n"
                 "  --cold-lut             use native-tier T-MAC bit-plane weights for CPU experts\n"
                 "  --cold-q2-lut          use 2-bit T-MAC weights for CPU experts\n"
                 "  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n"
                 "  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n"
                 "                         128 on an NVIDIA card where a longer read widens it, else 2048; never more\n"
                 "                         than a layer's experts take); with less, more of them are copied after the\n"
                 "                         layer has routed\n"
                 "  --stage-fit            fit cold trunk experts in the Metal balanced staging buffer. A positive\n"
                 "                         --stage-mib overrides this. Use --no-stage-fit to disable it.\n"
                 "  --moe-agg              group prompt batches by expert on Metal. Use --no-moe-agg to disable it.\n"
                 "                         Both default on with Metal optimization and autotuning.\n"
                 "  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n"
                 "                         0 = never)\n"
                 "  --stage-ring 0|1       a batch's staged experts go through the staging buffer's two halves in turn,\n"
                 "                         each round copied while the one before it is multiplied. On Metal the CLI\n"
                 "                         overrides STRATA_METAL_STAGE_RING, then STRATA_POLY_STAGE_RING, then\n"
                 "                         --metal-optimize. Other backends require --stage-ahead.\n"
                 "  --stage-next 0|1       with --stage-ring 1, a read of one or two batches widens the staging buffer\n"
                 "                         to two layers' experts, and the next layer's are copied while a layer is\n"
                 "                         multiplied; without it, a read's layer copies the next layer's experts\n"
                 "                         behind its last batch, gathered meanwhile into pinned memory where there is\n"
                 "                         no pinned copy of them (about 2x the staging buffer of RAM) (default 0;\n"
                 "                         also STRATA_POLY_STAGE_NEXT=1)\n"
                 "  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at\n"
                 "                         most a layer's experts, two with --stage-next 1) with VRAM the expert cache\n"
                 "                         lends it until the answer starts (default 2048 with the 128 MiB --stage-mib\n"
                 "                         default; 0 = never)\n"
                 "  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n"
                 "                         ones the fewest tokens chose (default: as the times say; 0 = none)\n"
                 "  --prompt-cache N       checkpoints kept of a conversation, about 150 MB of RAM each (default 6;\n"
                 "                         0 = a prompt is read from its start unless it goes on from the last token)\n"
                 "  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end\n"
                 "                         (default 2048, 0 = none)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560 MiB, or 1/16 of RAM with a 512 MiB minimum on Apple Silicon\n"
                 "                         Macs with less than 32 GiB of unified memory)\n"
                 "  --conversation-cache-disk-dir DIR   opt-in directory for non-blocking async 4096-cell disk-tier\n"
                 "                         conversation parking (default off; also STRATA_POLY_CONV_DISK_DIR)\n"
                 "  --conversation-cache-dir DIR --serve: disk spill directory for evicted parked conversations\n"
                 "                         (default off; writes conversation token IDs and KV/checkpoint state to\n"
                 "                         0600 files in a 0700 single-owner locked directory, cleared by LRU or\n"
                 "                         manual deletion; requires --conversation-cache-mib > 0)\n"
                 "  --conversation-cache-disk-mib N     on-disk conversation cache budget in MiB (also\n"
                 "                         STRATA_POLY_CONV_DISK_MIB; default 16384 for --conversation-cache-disk-dir,\n"
                 "                         2048 for --conversation-cache-dir)\n"
                 "  --conversation-cache-disk-queue-mib N max RAM in MiB held by in-flight async disk writes (default 4096;\n"
                 "                         also STRATA_POLY_CONV_DISK_QUEUE_MIB)\n"
                 "  --conversation-cache-disk-min-tokens N minimum tokens before parking to disk (default 1024;\n"
                 "                         also STRATA_POLY_CONV_DISK_MIN_TOKENS)\n"
                 "  --conversation-cache-prefault-mib N opt-in prefaulted host buffer pool in MiB for async disk parking\n"
                 "                         (default 0 = off; also STRATA_POLY_CONV_PREFAULT_MIB)\n"
                 "  --checkpoint-dtype FMT host checkpoint recurrent-state dtype: f32 (default, byte-identical),\n"
                 "                         bf16 (lossy, 2 bytes per float), or q8_0 (lossy, 32 signed INT8\n"
                 "                         values and a BF16 scale per block). Extra state bytes stay unchanged.\n"
                 "  --park-checkpoints N   non-shared checkpoints kept per parked conversation (default 0 = keep all;\n"
                 "                         valid 0 or 2..64; always preserves tip, last turn, and shared prefixes)\n"
                 "  --pinned-session FILE  --serve: a session file (SAVE) whose conversation stays for the whole run,\n"
                 "                         a system prompt read once: a prompt that starts with it goes on from\n"
                 "                         its end, whatever took the engine since; it is never pushed out\n"
                 "  --pin-dir DIR          --serve: directory for named <name>.bin prefix pins persisted by PIN_CUR\n"
                 "                         and auto-reloaded at startup\n"
                 "  --pin-cache-mib N      RAM limit in MiB for named pinned prefixes (default 0 = unlimited)\n"
                 "  --shared-prefix-mib N  --serve: RAM/spill budget in MiB for automatically captured shared prefixes\n"
                 "                         across single-seq and --batch requests (default 0 = off)\n"
                 "  --shared-prefix-dir DIR --serve: persistent disk cache directory for auto-captured shared prefixes\n"
                 "                         (requires --shared-prefix-mib > 0; lazy reload on restart; default off)\n"
                 "  --radix-prefix         --serve: opt-in dynamic Radix fork-point checkpointing, hot-node shared-prefix\n"
                 "                         promotion, and multi-breakpoint extra_marks honoring (--no-radix-prefix turns\n"
                 "                         it off; default off; STRATA_RADIX_PREFIX=0|1)\n"
                 "  --radix-fork-min N     --serve: minimum additional matched tokens beyond resumed_at to arm a dynamic\n"
                 "                         Radix fork-point checkpoint (>= 1, default 128)\n"
                 "  --batch N              N answers written together, each in a sequence of its own with its own\n"
                 "                         state and attention rows (default 0 = one at a time; at most 16);\n"
                 "                         --slots N is the same\n"
                 "  --batch-mtp [MODE]     with --batch and a draft block: each answer written together guesses its\n"
                 "                         next token and the step checks it, a guess right gives two tokens\n"
                 "                         (MODE: off [default], on [bare --batch-mtp], or auto [hit-rate-gated\n"
                 "                         partial-cache speculation]; STRATA_BATCH_MTP=0|1|on|off|auto)\n"
                 "  --batch-mtp-max-seqs N max active sequences speculating in partial-cache --batch-mtp auto\n"
                 "                         (1..16, default 2; STRATA_BATCH_MTP_MAX_SEQS)\n"
                 "  --batch-mtp-min-hit F  minimum decode VRAM expert hit rate for partial-cache --batch-mtp auto\n"
                 "                         (0..1, default 0.60; STRATA_BATCH_MTP_MIN_HIT)\n"
                 "  --snap-dtype FMT       recurrent rollback snapshot dtype for speculative decoding: f32\n"
                 "                         (default, byte-identical), fp16 (half VRAM, auto-switches to bf16 on\n"
                 "                         overflow), or bf16 (half VRAM, full F32 range; STRATA_SNAP_DTYPE)\n"
                 "  --draft-cache-boost F  VRAM expert cache priority multiplier for the MTP draft layer\n"
                 "                         (1.0..16.0, default 1.0 = off; STRATA_DRAFT_CACHE_BOOST)\n"
                 "  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and\n"
                 "                         then together, compared token by token (takes --kv-whole and\n"
                 "                         --cpu-share 0 and freezes the experts' split, so the expert cache stays as\n"
                 "                         it is)\n"
                 "  --check-stagger        with --check-batch: prompts of different lengths (the first n >> 3 (K-1-j)\n"
                 "                         tokens), read while the others write, and answers of different lengths\n"
                 "  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n"
                 "  --no-grammar           disable XGrammar constrained decoding (also STRATA_POLY_GRAMMAR=0)\n"
                 "  --json-schema S|@FILE  with --tokens: constrain generation to a JSON Schema (inline JSON or @FILE)\n"
                 "  --json-object          with --tokens: constrain generation to any valid JSON object\n"
                 "  --grammar-trigger ID   with --json-schema/--json-object: thinking gate <end_id> or <open_id>:<end_id>\n"
                 "  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n"
                 "  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them\n"
                 "  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n"
                 "  --dump-layers          print a checksum of every layer's stages to stderr\n"
                 "  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n"
                 "  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n"
                 "                         --top-probs of the same answer under other settings (--tokens, --follow\n"
                 "                         and --eos-ids also take @FILE: the list in that file)\n"
                 "  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n"
                 "                         or later among its experts is left out: faster, and the answers move a\n"
                 "                         little (default 0 = none is; setup gives Qwen3.6 6)\n"
                 "  --defer-rank N         opt-in Expert Deferral: a CPU-missed expert whose min rank in a decode /\n"
                 "                         verify call is >= N overlaps asynchronously with the next layer (-1 = off,\n"
                 "                         byte-identical; >= 0 is approximate overlap: N = 0 defers all CPU misses and at\n"
                 "                         low VRAM may alter strict JSON/tool formatting; STRATA_DEFER_RANK=N overrides)\n"
                 "  --route-top N          a token's experts from place N+1 on are left out, in VRAM or not, where\n"
                 "                         the host routes (default 0 = none is)\n"
                 "  --attn-requant TYPE    Inkling 2: its attention's matrices quantized again to TYPE (q5_k, q6_k,\n"
                 "                         q5_0, q4_0 or iq4_nl) at load: fewer bytes a token, and the answers move\n"
                 "                         a little (default: the file's types; setup gives an 8 GB card q5_k); off\n"
                 "                         or none says the default (the last --attn-requant counts)\n"
                 "  --dense-requant SPEC   Qwen4: opt-in load-time dense weight requantization to SPEC (q4_k, q4_0,\n"
                 "                         q5_0, q5_k or iq4_nl, with optional +head suffix for output.weight): lower\n"
                 "                         per-token memory traffic and more VRAM for routed experts (never upsizes\n"
                 "                         smaller tensors; default: off; off or none disables it)\n"
                 "  --loop-bf16            Inkling 2: its loop controllers' matrices in BF16, not F32;\n"
                 "                         --no-loop-bf16 says the default (F32; the last one counts)\n"
                 "  --loopcd-hidden F      Inkling 2 & Looped Qwen4: optional LoopCD-Hidden extrapolation weight at loop exit\n"
                 "                         (0 to 1, default 0 = off; Inkling 2: STRATA_INK_LOOPCD_HIDDEN=F overrides it)\n"
                 "  --loop-adapter PATH    Qwen4 (opt-in): Looped Qwen4 pure-recurrence sidecar (dir with\n"
                 "                         loop_adapter_mlx.json + loop_adapter_mlx.safetensors, or .safetensors)\n"
                 "  --loop-passes N        Qwen4: override loop pass count T (alias --loop-depth N; 1 = stock T=1 control)\n"
                 "  --loopcd-ref MODE      Qwen4: LoopCD-Hidden reference state ('first' = s_0 or 'prev' = s_{T-2})\n"
                 "  --prompt-int8          Inkling 2, Gemma 4, or Qwen4 on an RTX 20 (Turing): prompt products on the\n"
                 "                         int8 tensor cores as on RTX 30 and newer, not as halves and cuBLAS (default\n"
                 "                         OFF on Turing): faster prompts, activations int8 per 32 values;\n"
                 "                         32 values; --no-prompt-int8 says the default (on an AMD RDNA3 / RDNA4\n"
                 "                         card the int8 kernel is the default and --no-prompt-int8 turns it off);\n"
                 "                         STRATA_PF_I8MMA=0 turns the int8 kernel off on every card; on\n"
                 "                         Turing with it, a prompt batch's experts in VRAM go in one launch a class\n"
                 "                         of rows, the same numbers in fewer launches\n"
                 "                         (STRATA_POLY_EXPERT_TILES=0: a launch a run of slots again)\n"
                 "  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a\n"
                 "                         window weighs under F of its experts' weight is left out (default 0 = off)\n"
                 "  --prefill-skip-weight F opt-in prefill tail-cold pruning threshold in [0, 1) (default -1:\n"
                 "                         inherit --skip-weight only while --prefill-cache-bias is active; 0: off;\n"
                 "                         >0: prune cold rank >= 2 on all batched prefills)\n"
                 "  --gpu-skip-weight F    opt-in GPU-native pruning: drop experts whose normalized routing weight\n"
                 "                         is under F (subject to --gpu-skip-min; range [0, 1), default 0 = off;\n"
                 "                         STRATA_GPU_SKIP_WEIGHT=F overrides)\n"
                 "  --gpu-route-top N      opt-in GPU-native pruning: cap kept experts to top N in GPU routing\n"
                 "                         (0 = off; STRATA_GPU_ROUTE_TOP=N overrides)\n"
                 "  --gpu-skip-min K       minimum experts kept per token when --gpu-skip-weight > 0 (default 2;\n"
                 "                         >= 1; STRATA_GPU_SKIP_MIN=K overrides)\n"
                 "  --tail-renorm          renormalize remaining kept experts' weights after pruning to preserve\n"
                 "                         original routing energy (--no-tail-renorm turns it off; STRATA_TAIL_RENORM=1)\n"
                 "  --cache-bias F         qwen35moe, qwen4exp and Inkling 2: a token's router scores (Inkling 2: its gate\n"
                 "                         plus bias) get F added for each expert in VRAM before it picks, as it\n"
                 "                         comes a few at a time; the weights stay the router's own: fewer\n"
                 "                         experts on the CPU, and the answers move (default 0 = off)\n"
                 "  --prefill-cache-bias F qwen35moe and qwen4exp: opt-in short-increment prefill cache bias in [0, 16]\n"
                 "                         added to VRAM-resident experts when a request's total unread prompt tokens\n"
                 "                         are <= --prefill-cache-bias-max; weights stay unbiased (default 0 = off)\n"
                 "  --prefill-cache-bias-max N  max unread prompt tokens for --prefill-cache-bias, 0 (unlimited) or 32..1048576 (default 256)\n"
                 "  --prefill-prefetch     opt-in async page prefetch advisory (macOS F_RDADVISE / POSIX madvise) for\n"
                 "                         the first upcoming cold-expert staging round in prefill (default off)\n"
                 "  --cache-bias-from-rank K  qwen35moe and qwen4exp: keep the top K expert slots (0..K-1) completely\n"
                 "                         unbiased and apply --cache-bias / --consensus-bias only to tail slots k >= K\n"
                 "                         (recommended: 2; default 0 = legacy flat --cache-bias on all slots)\n"
                 "  --consensus-bias F     qwen35moe and qwen4exp: opt-in two-pass batch-consensus routing in multi-row\n"
                 "                         step() (R >= 2, non-speculative): tail slots k >= K bias VRAM by --cache-bias\n"
                 "                         and cold experts forced by any row's unbiased Top-K (C_forced) by F;\n"
                 "                         requires --cache-bias-from-rank K >= 1 (default 0 = off)\n"
                 "environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n"
                 "environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n"
                 "                         and the CPU still, so the same request gives the same greedy answer\n"
                 "                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n");
}

}  // namespace

// Windows holds the threads of a process it takes for background work to the efficiency cores (power throttling):
// on a laptop with both kinds an answer after a long prompt came at 39 tokens/s where 58.  serve/winjob.py takes the
// engines the server starts out of it; this does the same for an engine anything else starts.
void no_power_throttling() {
#ifdef _WIN32
    for (const ULONG speed_and_timer : {0x1ul | 0x4ul, 0x1ul}) {   // Windows 10 knows the first bit only
        PROCESS_POWER_THROTTLING_STATE off{PROCESS_POWER_THROTTLING_CURRENT_VERSION, speed_and_timer, 0};
        if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &off, sizeof(off))) return;
    }
#endif
}

// An exception that nothing catches (on a thread other than main()'s, whose catch says what it was) ends the process
// through std::terminate, which writes nothing: the log of such an engine just stops.  The default handler aborts too.
void on_terminate() {
    std::string why = "std::terminate() without an exception";
    if (const std::exception_ptr e = std::current_exception()) {
        why = "an exception that nothing caught";
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& x) {
            why += ": ";
            why += x.what();
        } catch (...) {
        }
    }
    std::fprintf(stderr, "strata-poly: %s; the engine ends\n", why.c_str());
    std::fflush(stderr);
    std::abort();
}

// Load llama.cpp-compatible control vectors (--control-vector*) and upload them to the kernel tables.
// Called after the model is opened, before any CUDA graph is captured.
static bool poly_load_control_vectors(const Options& o, std::string& err) {
    if (o.cvec_files.empty()) return true;
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    err = "--control-vector is supported on CUDA and HIP builds only";
    return false;
#else
    int64_t L = 0, N = 0, hc = 4;
    try {
        strata::GgufFile mg(o.model);
        const strata::MetaValue* nb = mg.get("qwen4exp.block_count");
        const strata::MetaValue* ne = mg.get("qwen4exp.embedding_length");
        const strata::MetaValue* nh = mg.get("qwen4exp.hyper_connection.count");
        if (!nb || !ne) { err = "cannot read qwen4exp.block_count / embedding_length from the model GGUF"; return false; }
        L = (int64_t) nb->u;
        N = (int64_t) ne->u;
        if (nh) hc = (int64_t) nh->u;
    } catch (const std::exception& e) { err = e.what(); return false; }
    if (L <= 1 || N <= 0) { err = "bad qwen4exp geometry (layers/embedding)"; return false; }

    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (!arch || arch->s != "controlvector") {
                err = path + ": general.architecture is not 'controlvector'"; return false;
            }
            const strata::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint && hint->s != "qwen4exp")
                std::fprintf(stderr, "strata-poly: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32"; return false;
                }
                const uint64_t need = (uint64_t) N * sizeof(float);
                const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
                if (t.offset > payload || need > payload - t.offset) {
                    err = path + ": " + t.name + " is truncated"; return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (!found) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) { err = e.what(); return false; }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": no direction for that layer"; return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (!steered) { err = "no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!strata::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, hc, err)) return false;
    if (!strata::kernels::cvec_replicate(err)) return false;
    std::fprintf(stderr, "strata-poly: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer",
                 first, last, steered);
    return true;
#endif
}


int main(int argc, char** argv) {
    std::set_terminate(on_terminate);
    no_power_throttling();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // The cached experts' warp kernel and 32 of them a launch (native_mmvq_slots_wide()), the HIP build's default,
    // here too unless STRATA_SLOTS_WARP says otherwise: the same bits, and on lab-pro6000 (RTX PRO 6000) Qwen3.6
    // UD-Q3_K_M wrote 380-391 tokens/s where 353-360 with every expert in VRAM, 267-269 where 232-238 held to 12 GB.
    if (!std::getenv("STRATA_SLOTS_WARP")) {
#ifdef _WIN32
        _putenv_s("STRATA_SLOTS_WARP", "1");
#else
        setenv("STRATA_SLOTS_WARP", "1", 0);
#endif
    }
    // STRATA_POLY_TRIM_STACK (default ON on CUDA; set =0 to roll back): shrink cuBLAS default workspace pool before
    // any handle is created (every strata-poly cuBLAS handle attaches an explicit workspace after cublasSetStream).
    if (const char* ts = std::getenv("STRATA_POLY_TRIM_STACK");
        !(ts && ts[0] == '0') && !std::getenv("CUBLAS_WORKSPACE_CONFIG")) {
#ifdef _WIN32
        _putenv_s("CUBLAS_WORKSPACE_CONFIG", ":16:8");
#else
        setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 0);
#endif
    }
#endif
    Options o;
    CacheFlags cache;
#if defined(STRATA_GPU_METAL) && defined(__APPLE__) && defined(__aarch64__)
    // Set the default before option parsing so an explicit floor, including zero, always wins.
    cache.min_free_mib = strata::poly::poly_default_conversation_min_free_mib(Engine::metal_system_ram_bytes(), true);
#endif
    Sampling s;
    bool want_serve = false;
    bool want_grammar = true;
    if (const char* v = std::getenv("STRATA_POLY_GRAMMAR"); v && *v) {
        std::string g(v);
        for (char& c : g) c = (char) std::tolower((unsigned char) c);
        if (g == "0" || g == "false" || g == "off" || g == "no") want_grammar = false;
    }
    std::string cli_json_schema;
    bool cli_json_object = false;
    std::string cli_grammar_trigger;
    long long max_new = 32;
    int top_probs = 0, lookup = 3, image_pad = -1, check = 0;
    bool stagger = false;   // --check-stagger
    bool want_trace_events = env_flag_truthy("STRATA_TRACE_EVENTS");
    bool want_draft_screen = env_flag_truthy("STRATA_POLY_DRAFT_SCREEN");
    bool want_leviathan = env_flag_truthy("STRATA_POLY_LEVIATHAN");
    bool want_stochastic_mtp = true;
    if (const char* v = std::getenv("STRATA_POLY_STOCHASTIC_MTP"); v && *v) {
        want_stochastic_mtp = !(v[0] == '0' && v[1] == '\0') && std::strcmp(v, "false") != 0 &&
                              std::strcmp(v, "off") != 0;
        if (want_stochastic_mtp) want_leviathan = true;
    }
    int req_mtp_window = -1;   // -1 = auto (8 for Qwen4 when --window>=8, else 4)
    if (const char* v = std::getenv("STRATA_POLY_MTP_WINDOW"); v && *v) req_mtp_window = std::atoi(v);
    float draw_temp_scale = 0.4f;
    if (const char* v = std::getenv("STRATA_POLY_DRAW_TEMP"); v && *v) {
        const float x = std::strtof(v, nullptr);
        if (std::isfinite(x) && x >= 0.f) draw_temp_scale = x;
    }
    float mtp_draw_temp_scale = -1.f;
    if (const char* v = std::getenv("STRATA_POLY_MTP_DRAW_TEMP"); v && *v) {
        const float x = std::strtof(v, nullptr);
        if (std::isfinite(x) && x >= 0.f) mtp_draw_temp_scale = x;
    }
    const bool want_lookup_aimd = env_flag_truthy("STRATA_POLY_LOOKUP_AIMD");
    int batch_mtp_cap = 0;
    if (const char* v = std::getenv("STRATA_POLY_BATCH_MTP_CAP"); v && *v) batch_mtp_cap = std::max(0, std::atoi(v));
    std::string images, pinned, pin_dir;
    std::vector<int32_t> ids, eos, follow;
    if (const char* v = std::getenv("STRATA_BATCH_MTP"); v && *v) {
        BatchMtpMode m = BatchMtpMode::kOff;
        if (!parse_batch_mtp_mode(v, m)) {
            std::fprintf(stderr, "strata-poly: STRATA_BATCH_MTP=%s: expected off, on, auto, 0, or 1\n", v);
            return 2;
        }
        o.batch_mtp_mode = m;
        o.batch_mtp = m != BatchMtpMode::kOff;
    }
    if (const char* v = std::getenv("STRATA_MAX_VRAM_MIB"); v && *v) {   // --max-vram-mib overrides it
        int parsed_mib = 0;
        if (!strata::poly::parse_max_vram_mib(v, parsed_mib)) {
            std::fprintf(stderr, "strata-poly: STRATA_MAX_VRAM_MIB=%s: expected a non-negative integer MiB\n", v);
            return 2;
        }
        o.max_vram_mib = parsed_mib;
    }
    if (const char* v = std::getenv("STRATA_PLE_DIRECT"); v && *v) {   // --ple-direct / --ple-mmap override it
        std::string m(v);
        for (char& c : m) c = (char) std::tolower((unsigned char) c);
        if (m == "1" || m == "on" || m == "true") o.ple_direct = 1;
        else if (m == "0" || m == "off" || m == "false") o.ple_direct = 0;
        else if (m == "auto") o.ple_direct = -1;
        else std::fprintf(stderr, "strata-poly: STRATA_PLE_DIRECT=%s: expected 0, 1 or auto; the table is mapped\n", v);
    }
    if (const char* v = std::getenv("STRATA_BATCH_MTP_MAX_SEQS"); v && *v) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || n < 1 || n > 16) {
            std::fprintf(stderr, "strata-poly: STRATA_BATCH_MTP_MAX_SEQS=%s: expected integer in 1..16\n", v);
            return 2;
        }
        o.batch_mtp_max_seqs = (int) n;
    }
    if (const char* v = std::getenv("STRATA_BATCH_MTP_MIN_HIT"); v && *v) {
        char* end = nullptr;
        const float x = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
            std::fprintf(stderr, "strata-poly: STRATA_BATCH_MTP_MIN_HIT=%s: expected finite float in [0, 1]\n", v);
            return 2;
        }
        o.batch_mtp_min_hit = x;
    }
    if (const char* v = std::getenv("STRATA_SNAP_DTYPE"); v && *v) {
        SnapDtype dt = SnapDtype::kF32;
        if (!parse_snap_dtype(v, dt)) {
            std::fprintf(stderr, "strata-poly: STRATA_SNAP_DTYPE=%s: expected f32, fp16, or bf16\n", v);
            return 2;
        }
        o.snap_dtype = dt;
    }
    if (const char* v = std::getenv("STRATA_DRAFT_CACHE_BOOST"); v && *v) {
        char* end = nullptr;
        const float x = std::strtof(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(x) || x < 1.f || x > 16.f) {
            std::fprintf(stderr, "strata-poly: STRATA_DRAFT_CACHE_BOOST=%s: expected finite float in [1, 16]\n", v);
            return 2;
        }
        o.draft_cache_boost = x;
    }
    if (const char* v = std::getenv("STRATA_RADIX_PREFIX"); v && *v) {
        bool on = false;
        if (!parse_bool_flag(v, on)) {
            std::fprintf(stderr, "strata-poly: STRATA_RADIX_PREFIX=%s: expected 0, 1, false, true, off, on, no, or yes\n",
                         v);
            return 2;
        }
        cache.o.radix_prefix = on;
    }
    int kv_block_stage_arg = -1;   // --kv-block-stage-above N; -1 = not given (then the cache is cut when a prompt ends)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-poly: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        bool cli_handled = true;
        if (a == "--model") o.model = val();
        else if (a == "--shard") o.shards.push_back(val());
        else if (a == "--control-vector") o.cvec_files.push_back({val(), 1.0f});
        else if (a == "--control-vector-scaled") {
            std::stringstream list(val());
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f
                                 : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 ||
                    end == item.c_str() + colon + 1 || *end != '\0') {
                    std::fprintf(stderr, "strata-poly: --control-vector-scaled: expected FILE:SCALE, got '%s'\n", item.c_str());
                    return 2;
                }
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--control-vector-layer-range") {
            o.cvec_first = std::atoi(val());
            o.cvec_last = std::atoi(val());
        }
        else if (a == "--cvec-mode") {
            const std::string m = val();
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else { std::fprintf(stderr, "strata-poly: --cvec-mode: add or project\n"); return 2; }
        }
        else if (a == "--cvec-dir") {
            const std::string d = val();
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
            else { std::fprintf(stderr, "strata-poly: --cvec-dir: per-layer or single:L\n"); return 2; }
        }
        else if (a == "--serve") want_serve = true;
#if defined(STRATA_GPU_METAL)
        else if (a == "--metal-optimize") o.metal_optimize = true;
        else if (a == "--no-metal-optimize") o.metal_optimize = false;
        else if (a == "--metal-memory") {
            const std::string policy = val();
            if (policy != "legacy" && policy != "balanced") {
                std::fprintf(stderr, "strata-poly: --metal-memory requires legacy or balanced\n");
                return 2;
            }
            o.metal_balanced = policy == "balanced";
        }
#endif
        else if (a == "--max-context") o.max_context = std::atoi(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(val());
        else if (a == "--max-vram-mib") {
            const char* raw = val();
            int parsed_mib = 0;
            if (!strata::poly::parse_max_vram_mib(raw, parsed_mib)) {
                std::fprintf(stderr, "strata-poly: --max-vram-mib %s: expected a non-negative integer MiB\n", raw);
                return 2;
            }
            o.max_vram_mib = parsed_mib;
        }
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--vram-physical" || a == "--vram-pool-physical") o.vram_physical = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--pinned-session") pinned = val();
        else if (a == "--pin-dir") pin_dir = val();
        else if (a == "--pin-cache-mib") cache.o.pin_mib = std::atoll(val());
        else if (a == "--shared-prefix-mib") {
            const char* raw = val();
            char* end = nullptr;
            const long long x = std::strtoll(raw, &end, 10);
            if (end == raw || *end != '\0' || x < 0 || x > (1LL << 24)) {
                std::fprintf(stderr, "strata-poly: --shared-prefix-mib %s: expected a non-negative integer MiB\n", raw);
                return 2;
            }
            cache.o.auto_prefix_mib = x;
        }
        else if (a == "--shared-prefix-dir") cache.shared_prefix_dir = val();
        else if (a == "--radix-prefix") cache.o.radix_prefix = true;
        else if (a == "--no-radix-prefix") cache.o.radix_prefix = false;
        else if (a == "--radix-fork-min") {
            const char* raw = val();
            char* end = nullptr;
            errno = 0;
            const long long x = std::strtoll(raw, &end, 10);
            if (errno != 0 || end == raw || *end != '\0' || x < 1 || x > (1LL << 24)) {
                std::fprintf(stderr, "strata-poly: --radix-fork-min %s: expected a positive integer >= 1\n", raw);
                return 2;
            }
            cache.o.radix_fork_min = x;
        }
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--pin-workers") o.pin_workers = val();
        else if (a == "--lock-experts") o.lock_experts = true;
        else if (a == "--cold-lut") o.cold_lut = true;
        else if (a == "--cold-lut-cache") o.cold_lut_cache = val();
        else if (a == "--cold-q2-lut") o.cold_q2_lut = true;
        else if (a == "--trace-events") want_trace_events = true;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv-resident") o.kv_resident = std::atoi(val());
        else if (a == "--kv-block-cache") {   // a switch; the size is optional: --kv-block-cache or --kv-block-cache 8192
            o.kv_block_cache = kDefaultBlockCache;
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') o.kv_block_cache = std::atoi(argv[++i]);
        }
        else if (a == "--kv-block-stage-above") {
            const char* v = val();
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end == v || *end != 0 || n < 0 || n > 0x7fffffff) {
                std::fprintf(stderr, "strata-poly: --kv-block-stage-above N needs N >= 0 (tokens), got '%s'\n", v);
                return 2;
            }
            kv_block_stage_arg = (int) n;
        }
        else if (a == "--basinkv" || a == "--kv-sparse") o.basinkv = true;
        else if (a == "--basinkv-resident") o.basinkv_resident = std::atoi(val());
        else if (a == "--basinkv-cap") o.basinkv_cap = std::atoi(val());
        else if (a == "--basinkv-index") o.basinkv_index = val();
        else if (a == "--basinkv-kv-quant") o.basinkv_kv_quant = val();
        else if (a == "--basinkv-hot-quant") o.basinkv_hot_quant = val();
        else if (a == "--basinkv-qsa") o.basinkv_qsa = true;
        else if (a == "--basinkv-paged") o.basinkv_pool_mib = -1;
        else if (a == "--basinkv-pool-mib") {
            try {
                o.basinkv_pool_mib = strata::poly::basinkv_parse_pool_mib(val());
            } catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "strata-poly: %s\n", e.what());
                return 2;
            }
        }
        else if (a == "--basinkv-alpha") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || (x >= 0.f && x > 1.f)) {
                std::fprintf(stderr, "strata-poly: --basinkv-alpha %s: expected < 0 (auto) or [0, 1]\n", raw);
                return 2;
            }
            o.basinkv_alpha = x;
        }
        else if (a == "--basinkv-beta") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f) {
                std::fprintf(stderr, "strata-poly: --basinkv-beta %s: expected a finite number >= 0\n", raw);
                return 2;
            }
            o.basinkv_beta = x;
        }
        else if (a == "--ple-direct") o.ple_direct = 1;
        else if (a == "--ple-mmap") o.ple_direct = 0;
        else if (a == "--ple-gguf") o.ple_gguf = val();
        else if (a == "--kv") {
            const std::string fmt = val();
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else if (fmt == "q4_0") o.kv_format = KvFmt::kQ4_0;
            else if (fmt == "int8") o.kv_format = KvFmt::kInt8;
            else if (fmt == "int8k") o.kv_format = KvFmt::kInt8K;
            else if (fmt == "fp8") o.kv_format = KvFmt::kFp8;
            else if (fmt == "nvfp4" || fmt == "fp4") o.kv_format = KvFmt::kNvfp4;
            else {
                std::fprintf(stderr, "strata-poly: --kv %s: unknown format (use fp16, q8_0, q4_0, nvfp4, int8, int8k or fp8)\n",
                             fmt.c_str());
                std::exit(2);
            }
        }
        else if (a == "--window") o.window = std::atoi(val());
        else if (a == "--lookup") lookup = std::atoi(val());
        else if (a == "--partial-window") o.partial_window = std::atoi(val());
        else if (a == "--no-draft") o.draft = false;
        else if (a == "--draft-model" || a == "--dflash2") o.draft_model = val();
        else if (a == "--dmtp") o.dmtp_dir = val();
        else if (a == "--dmtp-weights") {
            std::string wf = val();
            for (char& c : wf) c = (char) std::tolower((unsigned char) c);
            if (wf != "auto" && wf != "nvfp4" && wf != "q8" && wf != "bf16") {
                std::fprintf(stderr, "strata-poly: --dmtp-weights %s: expected auto, nvfp4, q8, or bf16\n", wf.c_str());
                return 2;
            }
            o.dmtp_weights = wf;
        }
        else if (a == "--dmtp-full-window") {
            const char* raw = val();
            if (std::strcmp(raw, "auto") == 0) {
                o.dmtp_full_window = -1;
            } else {
                char* end = nullptr;
                const long n = std::strtol(raw, &end, 10);
                if (end == raw || *end != '\0' || n < 0 || n > (1L << 24)) {
                    std::fprintf(stderr, "strata-poly: --dmtp-full-window %s: expected auto or an integer >= 0\n", raw);
                    return 2;
                }
                o.dmtp_full_window = (int) n;
            }
        }
        else if (a == "--dmtp-conf-cut") {
            const char* raw = val();
            if (std::strcmp(raw, "auto") == 0) {
                o.dmtp_conf_cut = -1.f;
            } else if (std::strcmp(raw, "off") == 0 || std::strcmp(raw, "none") == 0) {
                o.dmtp_conf_cut = 0.f;
            } else {
                char* end = nullptr;
                const float x = std::strtof(raw, &end);
                if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
                    std::fprintf(stderr, "strata-poly: --dmtp-conf-cut %s: expected auto, off, or a float in [0, 1]\n",
                                 raw);
                    return 2;
                }
                o.dmtp_conf_cut = x;
            }
        }
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--swap-adaptive") o.swap_adaptive = true;
        else if (a == "--ram-experts-mib") o.ram_experts_mib = std::atoll(val());
        else if (a == "--pool-uncached") o.pool_uncached = true;
        else if (a == "--no-pool-uncached") o.pool_uncached = false;
        else if (a == "--tail-skip") o.tail_skip = std::atoi(val());
        else if (a == "--defer-rank") {
            const std::string v = val();
            o.defer_rank = (v == "off" || v == "none") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--route-top") o.route_top = std::atoi(val());
        else if (a == "--attn-requant") {
            // off / none: the file's types, so a flag appended to a run config can undo setup's q5_k
            std::string t = val(), low = t;
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            o.attn_requant = (low == "off" || low == "none") ? std::string() : t;
        }
        else if (a == "--dense-requant") {
            std::string low = val();
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            o.dense_requant = (low == "off" || low == "none") ? std::string() : low;
        }
        else if (a == "--loop-bf16") o.loop_bf16 = true;
        else if (a == "--no-loop-bf16") o.loop_bf16 = false;
        else if (a == "--loopcd-hidden") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
                std::fprintf(stderr, "strata-poly: --loopcd-hidden %s: expected a number from 0 to 1\n", raw);
                std::exit(2);
            }
            o.loopcd_hidden = x;
            o.loopcd_set = true;
        }
        else if (a == "--loop-adapter") o.loop_adapter = val();
        else if (a == "--loop-passes" || a == "--loop-depth") o.loop_passes = std::atoi(val());
        else if (a == "--loopcd-ref") o.loopcd_ref = val();
        else if (a == "--prompt-int8") o.prompt_int8 = 1;
        else if (a == "--no-prompt-int8") o.prompt_int8 = 0;
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--prefill-skip-weight") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) ||
                !(x == -1.f || (x >= 0.f && x < 1.f))) {
                std::fprintf(stderr,
                             "strata-poly: --prefill-skip-weight %s: expected -1 (default) or a finite number in [0, 1)\n",
                             raw);
                return 2;
            }
            o.prefill_skip_weight = x;
        }
        else if (a == "--gpu-skip-weight") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x >= 1.f) {
                std::fprintf(stderr, "strata-poly: --gpu-skip-weight %s: expected a number in [0, 1)\n", raw);
                std::exit(2);
            }
            o.gpu_skip_weight = x;
        }
        else if (a == "--gpu-route-top") {
            const char* raw = val();
            char* end = nullptr;
            const long x = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || x < 0 || x > INT_MAX) {
                std::fprintf(stderr, "strata-poly: --gpu-route-top %s: expected a non-negative integer\n", raw);
                std::exit(2);
            }
            o.gpu_route_top = (int) x;
        }
        else if (a == "--gpu-skip-min") {
            const char* raw = val();
            char* end = nullptr;
            const long x = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || x < 1 || x > INT_MAX) {
                std::fprintf(stderr, "strata-poly: --gpu-skip-min %s: expected an integer >= 1\n", raw);
                std::exit(2);
            }
            o.gpu_skip_min = (int) x;
        }
        else if (a == "--tail-renorm") o.tail_renorm = true;
        else if (a == "--no-tail-renorm") o.tail_renorm = false;
        else if (a == "--cache-bias") o.cache_bias = (float) std::atof(val());
        else if (a == "--cache-bias-from-rank") o.cache_bias_from_rank = std::atoi(val());
        else if (a == "--consensus-bias") o.consensus_bias = (float) std::atof(val());
        else if (a == "--prefill-cache-bias") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 16.f) {
                std::fprintf(stderr, "strata-poly: --prefill-cache-bias %s: expected a finite number in [0, 16]\n", raw);
                return 2;
            }
            o.prefill_cache_bias = x;
        }
        else if (a == "--prefill-cache-bias-max") {
            const char* raw = val();
            char* end = nullptr;
            const long x = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' ||
                (x != 0 && (x < Engine::kPrefillBiasMinTokens || x > Engine::kPrefillBiasMaxTokens))) {
                std::fprintf(stderr,
                             "strata-poly: --prefill-cache-bias-max %s: expected 0 (unlimited) or an integer in %d..%d\n",
                             raw, Engine::kPrefillBiasMinTokens, Engine::kPrefillBiasMaxTokens);
                return 2;
            }
            o.prefill_cache_bias_max = (int) x;
        }
        else if (a == "--prefill-prefetch") o.prefill_prefetch = true;
        else if (a == "--layer-split") o.layer_split = val();
        else if (a == "--expert-gpu") o.expert_gpu = std::atoi(val());
        else if (a == "--expert-gpu-reserve-mib") o.expert_gpu_reserve_mib = std::atoi(val());
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(val());
        else if (a == "--batch-mtp") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const char* raw = argv[++i];
                BatchMtpMode m = BatchMtpMode::kOff;
                if (!parse_batch_mtp_mode(raw, m)) {
                    std::fprintf(stderr, "strata-poly: --batch-mtp %s: expected off, on, or auto\n", raw);
                    return 2;
                }
                o.batch_mtp_mode = m;
                o.batch_mtp = m != BatchMtpMode::kOff;
            } else {
                o.batch_mtp_mode = BatchMtpMode::kOn;
                o.batch_mtp = true;
            }
        } else if (a.rfind("--batch-mtp=", 0) == 0) {
            const std::string raw = a.substr(12);
            BatchMtpMode m = BatchMtpMode::kOff;
            if (!parse_batch_mtp_mode(raw, m)) {
                std::fprintf(stderr, "strata-poly: --batch-mtp=%s: expected off, on, or auto\n", raw.c_str());
                return 2;
            }
            o.batch_mtp_mode = m;
            o.batch_mtp = m != BatchMtpMode::kOff;
        } else if (a == "--batch-mtp-max-seqs") {
            const char* raw = val();
            char* end = nullptr;
            const long n = std::strtol(raw, &end, 10);
            if (end == raw || *end != '\0' || n < 1 || n > 16) {
                std::fprintf(stderr, "strata-poly: --batch-mtp-max-seqs %s: expected integer in 1..16\n", raw);
                return 2;
            }
            o.batch_mtp_max_seqs = (int) n;
        } else if (a == "--batch-mtp-min-hit") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f || x > 1.f) {
                std::fprintf(stderr, "strata-poly: --batch-mtp-min-hit %s: expected finite float in [0, 1]\n", raw);
                return 2;
            }
            o.batch_mtp_min_hit = x;
        } else if (a == "--snap-dtype") {
            const char* raw = val();
            SnapDtype dt = SnapDtype::kF32;
            if (!parse_snap_dtype(raw, dt)) {
                std::fprintf(stderr, "strata-poly: --snap-dtype %s: expected f32, fp16, or bf16\n", raw);
                return 2;
            }
            o.snap_dtype = dt;
        } else if (a == "--draft-cache-boost") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 1.f || x > 16.f) {
                std::fprintf(stderr, "strata-poly: --draft-cache-boost %s: expected finite float in [1, 16]\n", raw);
                return 2;
            }
            o.draft_cache_boost = x;
        } else {
            cli_handled = false;
        }
        if (cli_handled) continue;
        if (a == "--check-batch") check = std::atoi(val());
        else if (a == "--check-stagger") stagger = true;
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--draft-vocab-file") o.draft_vocab_file = val();
        else if (a == "--draft-head-q4") o.draft_head_q4 = true;
        else if (a == "--hc-fp8") o.hc_fp8 = true;
        else if (a == "--no-hc-fp8") o.hc_fp8 = false;
        else if (a == "--draft-screen") want_draft_screen = true;
        else if (a == "--mtp-window") req_mtp_window = std::atoi(val());
        else if (a == "--leviathan") want_leviathan = true;
        else if (a == "--stochastic-mtp") {
            want_stochastic_mtp = true;
            want_leviathan = true;
        }
        else if (a == "--no-stochastic-mtp") want_stochastic_mtp = false;
        else if (a == "--draw-temp") {
            const char* raw = val();
            char* end = nullptr;
            const float x = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.f) {
                std::fprintf(stderr, "strata-poly: --draw-temp %s: expected a finite number >= 0\n", raw);
                return 2;
            }
            draw_temp_scale = x;
        }
        else if (a == "--batch-mtp-cap") batch_mtp_cap = std::max(0, std::atoi(val()));
        else if (a == "--prompt-batch") { o.prompt_batch = std::atoi(val()); o.prompt_batch_explicit = true; }
        else if (a == "--stage-mib") o.stage_mib = std::atoi(val());
        else if (a == "--stage-fit") { o.stage_fit = true; o.stage_fit_explicit = true; }
        else if (a == "--no-stage-fit") { o.stage_fit = false; o.stage_fit_explicit = true; }
        else if (a == "--moe-agg") { o.moe_agg = true; o.moe_agg_explicit = true; }
        else if (a == "--no-moe-agg") { o.moe_agg = false; o.moe_agg_explicit = true; }
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-ring") {
            o.stage_ring = std::atoi(val()) != 0;
            o.stage_ring_explicit = true;
        }
        else if (a == "--stage-next") o.stage_next = std::atoi(val()) != 0;
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--prompt-cache") cache.o.checkpoints = std::atoi(val());
        else if (a == "--prompt-cache-every") cache.o.every = std::atoll(val());
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        else if (a == "--conversation-cache-disk-dir") cache.o.disk_dir = val();
        else if (a == "--conversation-cache-disk-mib") {
            const int64_t m = std::atoll(val());
            cache.o.disk_mib = m;
            cache.conv_cache_disk_mib = m;
        }
        else if (a == "--conversation-cache-disk-queue-mib") cache.o.disk_queue_mib = std::atoll(val());
        else if (a == "--conversation-cache-disk-min-tokens") cache.o.disk_min_tokens = std::atoll(val());
        else if (a == "--conversation-cache-prefault-mib") cache.o.prefault_mib = std::atoll(val());
        else if (a == "--checkpoint-dtype") {
            const char* raw = val();
            CheckpointDtype dt = CheckpointDtype::kF32;
            if (!parse_checkpoint_dtype(raw, dt)) {
                std::fprintf(stderr, "strata-poly: --checkpoint-dtype %s: expected f32, bf16, or q8_0\n", raw);
                return 2;
            }
            o.checkpoint_dtype = dt;
        }
        else if (a == "--park-checkpoints") cache.o.park_checkpoints = std::atoi(val());
        else if (a == "--conversation-cache-dir") cache.conv_cache_dir = val();
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--no-grammar") want_grammar = false;
        else if (a == "--json-schema") cli_json_schema = val();
        else if (a == "--json-object") cli_json_object = true;
        else if (a == "--grammar-trigger") cli_grammar_trigger = val();
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            // @FILE: the list is that file's text (a long prompt's list outgrows Windows' 32K command line)
            std::string v = val();
            if (v.size() > 1 && v[0] == '@') {
                std::ifstream f(v.substr(1));
                v.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                while (!v.empty() && (v.back() == '\n' || v.back() == '\r' || v.back() == ' ')) v.pop_back();
            }
            if (!parse_ids(v.c_str(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "strata-poly: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a == "--help" || a == "-h") {
                usage();
                return 2;
            }
            std::fprintf(stderr, "strata-poly: unknown option %s (run with --help to list supported options)\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty() || (!want_serve && ids.empty()) || max_new < 1) {
        if (argc <= 1) {
            usage();
            return 2;
        }
        if (o.model.empty()) {
            std::fprintf(stderr, "strata-poly: missing --model FILE.gguf (run with --help for usage)\n");
        } else if (!want_serve && ids.empty()) {
            std::fprintf(stderr, "strata-poly: pass --serve or --tokens ID,ID,... (run with --help for usage)\n");
        } else {
            std::fprintf(stderr, "strata-poly: --max-new must be at least 1\n");
        }
        return 2;
    }
    if (o.batch < 0 || o.batch > 16 || check < 0 || check > o.batch || (check > 0 && (int) ids.size() <= check)) {
        std::fprintf(stderr, "strata-poly: --batch takes 0 to 16, and --check-batch at most --batch prompts, each "
                             "with tokens left of --tokens\n");
        return 2;
    }
    if (!o.draft) {
        o.draft_model.clear();
        o.dmtp_dir.clear();
    }
    if (want_draft_screen) {
#ifdef _WIN32
        _putenv_s("STRATA_POLY_DRAFT_SCREEN", "1");
#else
        setenv("STRATA_POLY_DRAFT_SCREEN", "1", 1);
#endif
        // Under the universal 2-bit shortlist head, bind the full target vocab (248K) automatically for DFlash2
        // unless the user explicitly passed --draft-vocab / --draft-vocab-file / --draft-head-q4.
        auto ends_gguf = [](const std::string& p) {
            if (p.size() < 5) return false;
            std::string tail = p.substr(p.size() - 5);
            for (char& c : tail) c = (char) std::tolower((unsigned char) c);
            return tail == ".gguf";
        };
        if (!o.draft_model.empty() && o.dmtp_dir.empty() && !ends_gguf(o.draft_model) && !o.draft_head_q4 &&
            o.draft_vocab < 0 && o.draft_vocab_file.empty()) {
            o.draft_vocab = 0;
        }
    }
#if defined(__linux__) && defined(PR_SET_PTRACER) && defined(PR_SET_PTRACER_ANY)
    if (want_trace_events) (void) prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
#endif
    // --check-batch: K sequences growing together would take VRAM from the expert cache that the single runs had,
    // and an expert moved to the CPU rounds differently (issue 55).  Their attention rows get VRAM at load instead.
    // The cache moves between prompts too, --expert-swaps 0 or not: it takes a prompt's buffers between reads
    // (Engine::lend_prompt()), and a long read takes them and a wider staging buffer back.  So the split is frozen
    // for the run, and a prompt's experts go to the CPU by no share of the time it took (--cpu-share 0): with them,
    // Qwen3.6 UD-Q3_K_M at 12 GiB wrote 1 to 47 of 64 tokens as alone, poly.10 64 of 64; frozen, 64 of 64.
    if (check > 0) {
        o.kv_grow = false;
        o.freeze_experts = true;
        o.cpu_share = 0;
    }
    if (o.kv_block_cache > 0 || kv_block_stage_arg >= 0) {
        // The block cache has its own ring, like --basinkv has its own hot slab: --kv-resident keeps its meaning, so the two
        // are not combined.
        if (o.kv_resident > 0) {
            std::fprintf(stderr, "strata-poly: --kv-block-cache and --kv-block-stage-above cannot be combined with --kv-resident "
                                 "(the block cache has its own ring)\n");
            return 2;
        }
        if (o.basinkv) {
            std::fprintf(stderr, "strata-poly: --kv-block-cache and --kv-block-stage-above cannot be combined with --basinkv "
                                 "(both manage the attention cache)\n");
            return 2;
        }
        if (o.kv_block_cache <= 0) {
            std::fprintf(stderr, "strata-poly: --kv-block-stage-above N needs --kv-block-cache\n");
            return 2;
        }
        if (o.kv_format != KvFmt::kQ8_0 && o.kv_format != KvFmt::kQ4_0 && o.kv_format != KvFmt::kFp16 && o.kv_format != KvFmt::kNvfp4) {
            std::fprintf(stderr, "strata-poly: --kv-block-cache needs --kv fp16, q8_0, q4_0 or nvfp4 (the other KV formats are not supported)\n");
            return 2;
        }
        if (o.kv_block_cache < 1024 || o.kv_block_cache % 32 != 0 || o.kv_block_cache > (1 << 20)) {
            std::fprintf(stderr, "strata-poly: --kv-block-cache N needs N to be a multiple of 32, at least 1,024 and at most 1,048,576 (default %d)\n",
                         kDefaultBlockCache);
            return 2;
        }
        o.kv_stage_above = kv_block_stage_arg >= 0 ? kv_block_stage_arg : kDefaultStageAbove;
        if (!o.kv_grow || o.batch > 0) {
            std::fprintf(stderr, "strata-poly: %s takes precedence over --kv-block-cache (caches fully resident in VRAM); "
                                 "--kv-block-cache and --kv-block-stage-above are off\n", !o.kv_grow ? "--kv-whole" : "--batch");
            o.kv_block_cache = o.kv_stage_above = 0;
        } else {
            // kv_resident counts every row the attention arrays hold in VRAM: the ring, then the cache and its bypass
            o.kv_resident = kBlockRing + 4 * (o.kv_block_cache + o.kv_block_bypass);
        }
    }
    if (!o.kv_grow && o.kv_resident > 0) {
        std::fprintf(stderr, "strata-poly: --kv-whole takes precedence over --kv-resident (caches fully resident in VRAM)\n");
        o.kv_resident = 0;
    }
    if (o.batch > 0 && o.kv_resident > 0) {
        std::fprintf(stderr, "strata-poly: --batch takes precedence over --kv-resident (caches resident in VRAM)\n");
        o.kv_resident = 0;
    }
    // over --tail-skip, as Strata's engine reads it: =0 turns a model's default off
    if (const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP")) o.tail_skip = std::atoi(v);
    if (const char* v = std::getenv("STRATA_DEFER_RANK"); v && *v) {
        const std::string s(v);
        o.defer_rank = (s == "off" || s == "none") ? -1 : std::atoi(v);
    }
    const long long most = 1LL << 24;   // MiB: 16 TiB
    if (cache.o.checkpoints < 0 || cache.o.every < 0 || cache.o.park_mib < 0 || cache.o.park_mib > most ||
        cache.o.pin_mib < 0 || cache.o.pin_mib > most || cache.o.auto_prefix_mib < 0 || cache.o.auto_prefix_mib > most ||
        cache.o.radix_fork_min < 1 || cache.o.radix_fork_min > most ||
        cache.o.park_slots < 0 || cache.o.park_slots > 1024 || cache.o.park_min < 0 || cache.min_free_mib < 0 ||
        cache.min_free_mib > most || cache.o.disk_mib < 0 || cache.o.disk_mib > most ||
        cache.o.disk_queue_mib < 0 || cache.o.disk_queue_mib > most || cache.o.disk_min_tokens < 0 ||
        cache.o.prefault_mib < 0 || cache.o.prefault_mib > most) {
        std::fprintf(stderr, "strata-poly: a cache option is negative or too large\n");
        return 2;
    }
    if (cache.o.park_checkpoints < 0 || cache.o.park_checkpoints == 1 || cache.o.park_checkpoints > 64) {
        std::fprintf(stderr, "strata-poly: --park-checkpoints must be 0 (keep all) or 2..64\n");
        return 2;
    }
    if (!cache.shared_prefix_dir.empty() && cache.o.auto_prefix_mib <= 0) {
        std::fprintf(stderr, "strata-poly: --shared-prefix-dir requires --shared-prefix-mib > 0\n");
        return 2;
    }
    if (cache.conv_cache_dir.empty() && cache.o.disk_dir.empty() && cache.conv_cache_disk_mib > 0) {
        std::fprintf(stderr,
                     "strata-poly: --conversation-cache-disk-mib requires --conversation-cache-dir or "
                     "--conversation-cache-disk-dir\n");
        return 2;
    }
    if (cache.conv_cache_disk_mib < -1 || cache.conv_cache_disk_mib > most ||
        (!cache.conv_cache_dir.empty() && cache.conv_cache_disk_mib == 0)) {
        std::fprintf(stderr, "strata-poly: --conversation-cache-disk-mib must be positive (1..%lld)\n", most);
        return 2;
    }
    if (!cache.conv_cache_dir.empty() && cache.o.park_mib <= 0 && !cache.park_auto) {
        std::fprintf(stderr, "strata-poly: --conversation-cache-dir requires --conversation-cache-mib > 0 (or auto)\n");
        return 2;
    }

    if (want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0 && cache.o.park_mib > 0) {
        o.conversation_cache_mib = cache.o.park_mib;
    }

    std::unique_ptr<Engine> loaded;
    try {
        check_options_abi(o, "main");
        // Upload control vectors before Engine::open() captures any CUDA graph.
        std::string cvec_err;
        if (!poly_load_control_vectors(o, cvec_err)) {
            std::fprintf(stderr, "strata-poly: control vector: %s\n", cvec_err.c_str());
            return 2;
        }

        o.host_min_free_bytes =
            strata::core::HostRamPressurePolicy(Session::min_free_mib_to_bytes(cache.min_free_mib)).soft_floor_bytes();
        const Clock::time_point t0 = Clock::now();
        loaded = Engine::open(o);
        Engine& engine = *loaded;
        std::fprintf(stderr, "strata-poly: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads\n",
                     ms_since(t0) / 1000.0, engine.cached_experts(), engine.total_experts(), engine.cached_gib(),
                     engine.threads());
        if (engine.ram_experts_mib() >= 0) {
            if (engine.pool_uncached()) {
                std::fprintf(stderr,
                             "strata-poly: %lld MiB of RAM for the %.1f GiB of experts outside VRAM "
                             "(uncached pool=%zu MiB, kept=0 MiB; GGUF pool reads use %s when available)\n",
                             (long long) engine.ram_experts_mib(), engine.outside_gib(), engine.pool_mib(),
#if defined(__APPLE__)
                             "F_NOCACHE"
#else
                             "O_DIRECT"
#endif
                );
            } else {
                std::fprintf(stderr, "strata-poly: %lld MiB of RAM for the %.1f GiB of experts outside VRAM; the others "
                                     "come from the file cache when a token needs them (--ram-experts-mib, -1 for all)\n",
                             (long long) engine.ram_experts_mib(), engine.outside_gib());
            }
        }
        if (o.cache_bias > 0) {
            if (o.cache_bias_from_rank > 0)
                std::fprintf(stderr, "strata-poly: cache bias %.2f from rank %d: Top-%d experts stay unbiased; "
                                     "tail slots k >= %d add %.2f for VRAM experts; weights stay unbiased softmax\n",
                             o.cache_bias, o.cache_bias_from_rank, o.cache_bias_from_rank, o.cache_bias_from_rank,
                             o.cache_bias);
            else
                std::fprintf(stderr, "strata-poly: cache bias %.2f: a token that comes a few at a time routes with %.2f "
                                     "added to the score of each expert in VRAM; the weights stay the router's own\n",
                             o.cache_bias, o.cache_bias);
        }
        if (o.consensus_bias > 0) {
            std::fprintf(stderr, "strata-poly: batch-consensus routing %.2f (from rank %d): in multi-row step() "
                                 "(R >= 2, non-speculative), tail slots k >= %d bias C_forced cold experts by %.2f\n",
                         o.consensus_bias, o.cache_bias_from_rank, o.cache_bias_from_rank, o.consensus_bias);
        }
        if (o.skip_weight > 0)
            std::fprintf(stderr, "strata-poly: skip weight %.3f: an expert outside VRAM that every token of a window "
                                 "weighs under %.1f%% of its experts' weight is left out (in place of --tail-skip)%s\n",
                         o.skip_weight, 100.0 * o.skip_weight, engine.tail_renorm() ? "; tail-renorm on" : "");
        if (o.prefill_skip_weight >= 0.f) {
            if (o.prefill_skip_weight > 0.f)
                std::fprintf(stderr,
                             "strata-poly: prefill skip weight %.3f: cold experts at rank >= 2 under %.1f%% weight "
                             "pruned on all batched prefills%s\n",
                             o.prefill_skip_weight, 100.0 * o.prefill_skip_weight,
                             o.tail_renorm ? "; tail-renorm on" : "");
            else
                std::fprintf(stderr, "strata-poly: prefill skip weight 0: prefill tail cold pruning disabled\n");
        }
        if (o.tail_skip > 0)
            std::fprintf(stderr, "strata-poly: tail skip %d: an expert outside VRAM that every token of a window ranks "
                                 "at place %d or later among its experts is left out; STRATA_ROUTE_TAIL_SKIP=0 turns "
                                 "it off%s\n",
                         o.tail_skip, o.tail_skip + 1, engine.tail_renorm() ? "; tail-renorm on" : "");
        else if (engine.tail_renorm() && o.route_top > 0)
            std::fprintf(stderr, "strata-poly: route top %d with tail-renorm on\n", o.route_top);
        if (o.defer_rank >= 0) {
            std::fprintf(stderr, "strata-poly: expert deferral rank %d: CPU-missed experts ranked >= %d in decode/"
                                 "verify overlap asynchronously with the next layer (STRATA_DEFER_RANK=-1 turns it off)\n",
                         o.defer_rank, o.defer_rank);
            if (o.defer_rank == 0 && engine.cached_experts() < engine.total_experts())
                std::fprintf(stderr, "strata-poly: note: --defer-rank 0 omits rank-0 CPU expert output until the "
                                     "next layer; at low VRAM coverage this can alter strict tool/JSON formatting "
                                     "(prefer --defer-rank 1 for exact rank-0 routing)\n");
        }
        // Pages on another node than the threads are read at about two thirds of the speed.  The file cache puts a
        // page on the node of whatever read it first, so a file read back by something else lands on any.
        const bool far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
        if (engine.numa_node() >= 0 && engine.numa_reason() == strata::poly::LinuxNumaReason::kGpuNode) {
            if (far)
                std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d (the GPU's node; the experts' "
                                     "pages are spread across nodes, %.0f%% on the fullest)\n",
                             engine.numa_node(), 100.0 * engine.numa_share());
            else
                std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d (the GPU's node)\n",
                             engine.numa_node());
        } else if (engine.numa_node() >= 0 && engine.numa_reason() == strata::poly::LinuxNumaReason::kPageCache) {
            std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d, which has %.0f%% of the experts' "
                                 "pages%s\n", engine.numa_node(), 100.0 * engine.numa_share(),
                         far ? "; the rest is read from another node, more slowly" : "");
        } else if (far) {
            std::fprintf(stderr, "strata-poly: the experts' pages are on several NUMA nodes, %.0f%% on the fullest; "
                                 "the CPU reads the ones far from it more slowly\n", 100.0 * engine.numa_share());
        }
        if (eos.empty())
            for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"}) {
                const int64_t id = engine.meta_u(key, -1);
                if (id >= 0 && std::find(eos.begin(), eos.end(), (int32_t) id) == eos.end()) eos.push_back((int32_t) id);
            }
        // A fixed 8 GiB on a PC whose RAM the model's file already fills pushed that file out of the file cache.
        // Sized as Strata's engine sizes it (#3493); admit() still keeps min_free_mib free at every park.
        if (cache.park_auto && want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0) {
            std::optional<uint64_t> free_b = strata::core::available_host_bytes();
#ifdef _WIN32
            // the card's experts' pages, let go to the standby list, as the RAM budget counts them (Engine::load())
            if (free_b) free_b = *free_b - std::min<uint64_t>(*free_b, engine.cached_file_bytes());
#endif
            cache.o.park_mib = strata::core::auto_conversation_cache_mib(free_b, cache.min_free_mib);
            if (cache.o.park_mib > 0)
                std::fprintf(stderr, "strata-poly: conversation cache sized from the free RAM: %lld MiB for up to %d "
                                     "parked conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                             (long long) cache.o.park_mib, cache.o.park_slots);
            else
                std::fprintf(stderr, "strata-poly: conversation cache off: not enough free RAM to park conversations "
                                     "(--conversation-cache-mib N asks for one anyway)\n");
        }
        Session ss(engine, eos, cache, lookup);
        ss.configure_spec(req_mtp_window, want_leviathan, want_stochastic_mtp, draw_temp_scale, mtp_draw_temp_scale,
                          want_lookup_aimd, batch_mtp_cap);
        ss.init_grammar(o.model, want_grammar);
        engine.set_host_min_free_bytes(ss.ram_policy ? ss.ram_policy->soft_floor_bytes() : 0);
        engine.warn_host_ram_config();
        ss.pinned = pinned;
        ss.pin_dir = pin_dir;
        ss.trace_events = want_trace_events;
        if (engine.drafts() && !engine.guesses_at_once() && ss.mtp_window != kBlockWindow)
            std::fprintf(stderr, "strata-poly: MTP window %d (cumulative confidence threshold %.2f)\n",
                         ss.mtp_window, ss.guesses.mtp_threshold());
        if (want_leviathan)
            std::fprintf(stderr,
                         "strata-poly: Leviathan exact rejection sampling enabled (draw_temp_scale=%.2f, "
                         "stochastic_mtp=%s, mtp_draw_temp_scale=%.2f)\n",
                         ss.draw_temp_scale, ss.stochastic_mtp ? "on" : "off", ss.mtp_draw_temp_scale);
        if (want_lookup_aimd && ss.look && engine.can_burst_window() && engine.max_burst_window() > engine.max_window())
            std::fprintf(stderr, "strata-poly: AIMD burst lookup window enabled (max_burst=%d)\n",
                         std::min(64, engine.max_burst_window()));
        int rc = 0;
        if (want_serve) {
            rc = serve(ss);
        } else if ((long long) ids.size() + max_new > engine.max_context()) {
            throw std::runtime_error("the prompt and --max-new together exceed --max-context");
        } else if (check > 0 && check >= engine.sequences()) {
            // the engine dropped --batch (a model that runs one sequence with these options says why)
            std::fprintf(stderr, "strata-poly: --check-batch %d: the engine runs %d sequences beside the first\n", check,
                         engine.sequences() - 1);
            rc = 2;
        } else if (check > 0) {
            rc = check_batch(engine, ids, check, max_new, stagger, batch_mtp_cap);
        } else {
            Pictures pictures;
            if (!images.empty()) {
                if (!engine.sees()) throw std::runtime_error("this model does not read pictures");
                if (image_pad < 0) throw std::runtime_error("--images needs --image-pad");
                const std::string wrong = take_pictures(images, image_pad, engine.n_embd(), ids, pictures);
                if (!wrong.empty()) throw std::runtime_error(wrong);
            }
            if (!follow.empty()) ss.follow = &follow;
            std::unique_ptr<PolyGrammarState> cli_grammar;
            if (cli_json_object || !cli_json_schema.empty()) {
                if (!ss.grammar_engine) {
                    std::fprintf(stderr, "strata-poly: --json-schema/--json-object requires tokenizer vocabulary in the GGUF (and grammar enabled)\n");
                    return 2;
                }
                std::string schema_str = cli_json_schema;
                if (!cli_json_object && schema_str.size() > 1 && schema_str[0] == '@') {
                    std::ifstream sf(schema_str.substr(1), std::ios::binary);
                    if (!sf.is_open()) {
                        std::fprintf(stderr, "strata-poly: cannot open schema file %s\n", schema_str.c_str() + 1);
                        return 2;
                    }
                    schema_str.assign(std::istreambuf_iterator<char>(sf), std::istreambuf_iterator<char>());
                }
                GrammarTrigger cli_trig;
                if (!cli_grammar_trigger.empty()) {
                    if (!parse_gtrig(cli_grammar_trigger.c_str(), cli_trig.open_id, cli_trig.end_id) ||
                        cli_trig.open_id >= engine.n_vocab() || cli_trig.end_id >= engine.n_vocab()) {
                        std::fprintf(stderr, "strata-poly: --grammar-trigger expects <end_id> or <open_id>:<end_id> within vocab [0, %d)\n",
                                     engine.n_vocab());
                        return 2;
                    }
                }
                double compile_ms = 0.0;
                std::string gerr;
                const std::string kind = cli_json_object ? "json_object" : "json_schema";
                if (!ss.grammar_engine->compile("__cli__", kind, /*strict=*/true, schema_str, compile_ms, gerr)) {
                    std::fprintf(stderr, "strata-poly: grammar compile failed: %s\n", gerr.c_str());
                    return 2;
                }
                std::fprintf(stderr, "strata-poly: compiled %s grammar in %.2f ms\n", kind.c_str(), compile_ms);
                cli_grammar = ss.grammar_engine->create_state("__cli__", cli_trig);
            }
            rc = once(ss, ids, pictures, image_pad, max_new, s, top_probs, cli_grammar.get());
        }
        engine.save_profile();
        // with the catch below and on_terminate(), every way out the engine takes itself leaves a last line: a log
        // that stops without one is of a process that crashed or that something else ended (#195)
        if (want_serve) std::fprintf(stderr, "strata-poly: the engine ends (exit code %d)\n", rc);
        return rc;
    } catch (const std::exception& e) {
        if (want_serve && is_fatal_gpu_exception(e)) exit_poly_fatal_gpu(e.what());
        std::fprintf(stderr, "strata-poly: %s\n", e.what());
        if (want_serve) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
        }
        return 1;
    }
}
