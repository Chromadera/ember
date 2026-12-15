// ember — Tier-G loader implementation (P1a, item 4).
#include "ember/loader.h"

#include <chrono>
#include <sstream>
#include <stdexcept>

namespace ember {

namespace {

rt::MemClass class_to_mem(TensorClass c) {
    switch (c) {
    case TensorClass::DenseGpu:
    case TensorClass::Head:
    case TensorClass::Control:
    case TensorClass::NormSmall:
        return rt::MemClass::Weights;
    case TensorClass::TokenEmbd:
        return rt::MemClass::PinnedHost;
    default:
        return rt::MemClass::Other;
    }
}

} // namespace

LoadReport load_tier_g(rt::Device& device, const GgufFile& file, const ModelSpec& spec,
                       const Catalog& cat, LoadedModel& out, const RepackHooks& hooks) {
    (void)cat;
    LoadReport rep;
    const auto t0 = std::chrono::steady_clock::now();

    // Plan first (the tracker's plan rows), then allocate: the report shows
    // planned vs actual per row, which is the placement guardrail.
    struct Item {
        const GgufTensorInfo* info;
        GgmlType type;
        TensorClass cls;
        uint64_t ne[GGML_MAX_DIMS];
        uint32_t n_dims;
    };
    std::vector<Item> items;
    {
        const std::vector<ExpectedTensor> want = expected_tensors(spec);
        for (const auto& e : want) {
            if (e.cls == TensorClass::Expert) {
                ++rep.skipped_expert;
                continue; // Phase 4 tiering
            }
            if (e.cls == TensorClass::NgramTable) {
                ++rep.skipped_ngram;
                continue; // stays on NVMe / the page cache
            }
            if (e.cls == TensorClass::Unknown) continue;
            const GgufTensorInfo* info = file.find_tensor(e.name);
            if (!info) {
                if (!e.required) continue; // untied lm_head on tied models
                throw std::runtime_error("Tier-G tensor missing from the GGUF: " + e.name);
            }
            // shape check against the expectation (flat norm forms allowed)
            {
                uint64_t want_elems = 1;
                for (uint32_t d = 0; d < e.n_dims; ++d) want_elems *= e.ne[d];
                bool ok = info->n_dims == e.n_dims;
                if (ok) {
                    for (uint32_t d = 0; d < e.n_dims; ++d) {
                        if (info->ne[d] != e.ne[d]) { ok = false; break; }
                    }
                }
                if (!ok && e.allow_flat && info->n_dims >= 1 && info->ne[0] == want_elems &&
                    (info->n_dims == 1 || (info->n_dims == 2 && info->ne[1] == 1))) {
                    ok = true; // stored flat [hc*H]
                }
                if (!ok) {
                    std::ostringstream o;
                    o << "Tier-G tensor shape mismatch: " << e.name << " expected [";
                    for (uint32_t d = 0; d < e.n_dims; ++d) o << (d ? "," : "") << e.ne[d];
                    o << "] found [";
                    for (uint32_t d = 0; d < info->n_dims; ++d) o << (d ? "," : "") << info->ne[d];
                    o << "]";
                    throw std::runtime_error(o.str());
                }
            }
            Item it;
            it.info = info;
            it.type = ggml_type_from_id(info->ggml_type_id);
            it.cls = e.cls;
            for (uint32_t d = 0; d < 4; ++d) it.ne[d] = info->ne[d];
            it.n_dims = info->n_dims;
            items.push_back(it);
        }
    }
    for (const auto& it : items) {
        if (it.cls == TensorClass::TokenEmbd) continue; // zero-copy mmap / plain host RAM
        device.tracker().plan("tier_g." + it.info->name, it.info->nbytes,
                             class_to_mem(it.cls));
    }

    for (const auto& it : items) {
        const TensorView view = file.tensor_view(*it.info);
        LoadedTensor lt;
        lt.name = it.info->name;
        lt.type = it.type;
        lt.cls = it.cls;
        lt.n_dims = it.n_dims;
        for (uint32_t d = 0; d < 4; ++d) lt.ne[d] = it.ne[d];
        lt.src_bytes = it.info->nbytes;

        // repack hook (identity by default)
        const RepackFn* fn = nullptr;
        if (hooks.all_types) fn = &hooks.all_types;
        else {
            const auto hit = hooks.by_type.find(it.type);
            if (hit != hooks.by_type.end()) fn = &hit->second;
        }
        std::vector<uint8_t> repacked;
        const uint8_t* src = view.data;
        uint64_t nbytes = view.nbytes;
        if (fn) {
            repacked = (*fn)(view.data, view.nbytes);
            src = repacked.data();
            nbytes = repacked.size();
            ++rep.repacked;
        }
        lt.dev_bytes = nbytes;

        if (it.cls == TensorClass::TokenEmbd) {
            // CPU-only token embedding lookup: read directly from the GGUF mmap
            // (zero copy, zero pinned GTT RAM, zero duplication) unless a repack
            // hook transformed the bytes, in which case keep them in plain RAM.
            if (fn) {
                lt.host_plain = std::move(repacked);
                lt.mmap_ptr = lt.host_plain.data();
            } else {
                lt.mmap_ptr = view.data;
            }
            lt.host_pinned = false;
        } else {
            lt.buf = device.alloc(nbytes, "tier_g." + it.info->name, class_to_mem(it.cls));
            device.memcpy_h2d(lt.buf.dev, src, nbytes);
        }
        out.index[lt.name] = out.tensors.size();
        out.tensors.push_back(std::move(lt));
    }

    for (const auto& t : out.tensors) {
        out.bytes_by_class[t.cls] += t.dev_bytes;
    }
    rep.loaded = uint32_t(out.tensors.size());
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

} // namespace ember
