#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// where the weights of an expert are
enum llama_moe_cache_tier {
    LLAMA_MOE_CACHE_TIER_VRAM = 0, // in the memory of a device
    LLAMA_MOE_CACHE_TIER_PEER = 1, // in the memory of another device, over RPC
    LLAMA_MOE_CACHE_TIER_RAM  = 2, // in the host memory
    LLAMA_MOE_CACHE_TIER_FILE = 3, // only in the model file
};

// the fraction of the pages of an expert that must be resident for it to count as in RAM
// an expert that is only partly cached still reads at the device speed, so it counts as in RAM
// only when every one of its pages is resident
static constexpr float llama_moe_cache_resident_frac = 1.0f;

// fills res[off, off+len/page) with 1 for the pages of [begin, begin+len) that are resident in the page cache
// the range may not be mapped as a whole: the pages that are not mapped count as not resident
static inline void llama_moe_cache_resident_pages(
        const uint8_t * begin, size_t len, size_t page, std::vector<uint8_t> & res, size_t off) {
    const size_t n = len/page;
#if defined(__linux__)
    if (mincore(const_cast<uint8_t *>(begin), len, res.data() + off) == 0) {
        for (size_t i = 0; i < n; ++i) {
            res[off + i] = (res[off + i] & 1) != 0;
        }
        return;
    }
    if (len <= page) {
        std::fill(res.begin() + off, res.begin() + off + n, (uint8_t) 0);
        return;
    }
    // the range is not mapped as a whole: query its halves
    const size_t half = (n/2)*page;
    llama_moe_cache_resident_pages(begin,         half,     page, res, off);
    llama_moe_cache_resident_pages(begin + half, len - half, page, res, off + half/page);
#else
    GGML_UNUSED(begin);
    GGML_UNUSED(len);
    GGML_UNUSED(off);
    std::fill(res.begin(), res.end(), (uint8_t) 0);
#endif
}

// the counters of a layer of the cache
struct llama_moe_cache_layer_stats {
    int32_t  layer  = 0; // the index of the layer in the model
    uint64_t hits   = 0;
    uint64_t misses = 0;
    uint64_t cpu    = 0; // the misses computed on the CPU
    uint64_t bytes  = 0; // the bytes uploaded to the device
};

// the counters of the cache
struct llama_moe_cache_counters {
    std::vector<llama_moe_cache_layer_stats> layers; // the layers with experts, in model order
    uint64_t hits   = 0;
    uint64_t misses = 0;
    uint64_t cpu    = 0;
    uint64_t bytes  = 0;
};

// a group of layers that share the slots of a device
struct llama_moe_cache_group {
    int32_t id = 0; // the device of the group
    int32_t n_slots = 0;
    std::vector<int32_t> layers;
};

// the state of an expert of the model
struct llama_moe_cache_expert {
    uint8_t  tier           = 0; // where its weights are
    uint8_t  resident       = 0; // its host pages are in the page cache
    uint64_t lookups        = 0; // the number of lookups
    uint64_t lookups_cached = 0; // the number of lookups the device cache served
};

// the state of the cache and of the experts of the model
struct llama_moe_cache_snapshot {
    int32_t n_layer        = 0; // the number of layers with experts
    int32_t n_expert       = 0; // the experts per layer
    int32_t n_layer_cached = 0; // the layers the device cache holds
    int32_t n_slots        = 0; // the slots of the device cache
    size_t   cache_size    = 0; // the bytes of the device cache
    size_t   expert_bytes  = 0; // the bytes of one expert
    llama_moe_cache_counters counters;
    std::vector<llama_moe_cache_group> groups;
    std::vector<llama_moe_cache_expert> experts; // [n_layer*n_expert], in model order
};

// the cells of the expert map
struct llama_moe_cache_cells {
    int32_t n_cells = 0;
    std::vector<uint8_t>  tier;
    std::vector<uint64_t> lookups;
};

// the number of cells of the expert map
constexpr int32_t LLAMA_MOE_CACHE_CELLS = 576;

// aggregate the (layer,expert) pairs of a snapshot into cells
llama_moe_cache_cells llama_moe_cache_aggregate_cells(const llama_moe_cache_snapshot & snapshot);

// the number of lookups served by each tier, in the order of llama_moe_cache_tier
std::array<uint64_t, 4> llama_moe_cache_lookups_by_tier(const llama_moe_cache_snapshot & snapshot);

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not enabled
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // the counters of the cache, cheap enough to read while the model runs
    llama_moe_cache_counters counters() const;

    // the state of the cache and of the experts: the tier of the host experts needs the page cache
    llama_moe_cache_snapshot snapshot() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
