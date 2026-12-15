// ember — Tier-G weight loading from the GGUF mmap (P1a, item 4; DESIGN §4.1).
//
// Loads every non-expert tensor (catalog classes DenseGpu, Control,
// NormSmall, Head) from the GGUF mmap into tracked DEVICE buffers, and the
// token embedding into PINNED HOST memory (one row is gathered per token;
// DESIGN: "R — pinned host RAM: the token embedding table").
//
// A per-quant-type repack hook runs before the upload; the default is
// identity (raw packed ggml bytes land on the device, and the Phase-1b
// GEMVs consume them in place). Routed experts / the n-gram table are NOT
// loaded here (Phase 4 tiering).
//
// Numerics note (DESIGN §2.1): GGUF norm weights already include the +1
// that HF's `(1 + weight)` adds, so they are multiplied AS STORED — no +1
// anywhere in Ember. This loader does not touch norm values.
#pragma once

#include "ember/gguf.h"
#include "ember/model_spec.h"
#include "ember/runtime.h"
#include "ember/tensor_catalog.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ember {

// Repack hook: receives the tensor's raw packed bytes (from the mmap) and
// returns the bytes to upload. The default (empty function) is identity.
using RepackFn = std::function<std::vector<uint8_t>(const uint8_t* data, uint64_t nbytes)>;

struct RepackHooks {
    // keyed by quant type; an absent entry means identity
    std::map<GgmlType, RepackFn> by_type;
    // catches everything when set (evaluated before by_type)
    RepackFn all_types;
};

struct LoadedTensor {
    std::string      name;
    GgmlType         type = GgmlType::F32;
    TensorClass      cls = TensorClass::DenseGpu;
    uint64_t         ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    uint32_t         n_dims = 0;
    uint64_t         src_bytes = 0;  // packed bytes in the file
    uint64_t         dev_bytes = 0;  // bytes on the device (repacked)
    rt::DeviceBuffer     buf;            // live when device-resident
    rt::HostBuffer       host_buf;       // live when host_pinned
    bool                 host_pinned = false;
    const uint8_t*       mmap_ptr = nullptr; // zero-copy GGUF mmap (or host_plain.data())
    std::vector<uint8_t> host_plain;         // plain host backing if TokenEmbd was repacked

    const void* data() const {
        if (mmap_ptr != nullptr) return mmap_ptr;
        return host_pinned ? host_buf.host : buf.dev;
    }
    uint64_t bytes() const { return dev_bytes; }
};

struct LoadedModel {
    // Tier-G tensors, in file order
    std::vector<LoadedTensor> tensors;
    // name -> index into tensors
    std::map<std::string, size_t> index;
    const LoadedTensor* find(const std::string& name) const {
        const auto it = index.find(name);
        return it == index.end() ? nullptr : &tensors[it->second];
    }
    // per-class totals (device bytes)
    std::map<TensorClass, uint64_t> bytes_by_class;
    uint64_t total_bytes() const {
        uint64_t b = 0;
        for (const auto& t : tensors) b += t.dev_bytes;
        return b;
    }
};

struct LoadReport {
    uint32_t loaded = 0;
    uint32_t skipped_expert = 0;
    uint32_t skipped_ngram = 0;
    uint32_t repacked = 0;
    double   seconds = 0;
};

// Throws std::runtime_error (naming the tensor) on missing required Tier-G
// tensors, shape mismatch against the catalog expectation, or an upload
// failure. Optional tensors (untied lm_head absent on tied models) are
// skipped.
LoadReport load_tier_g(rt::Device& device, const GgufFile& file, const ModelSpec& spec,
                       const Catalog& cat, LoadedModel& out,
                       const RepackHooks& hooks = RepackHooks());

} // namespace ember
