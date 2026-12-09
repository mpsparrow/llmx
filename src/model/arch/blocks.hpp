#pragma once
#include "inference/draft_couple.hpp"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "quant/types.hpp"
#include "backends/backend.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"

// The graph pieces more than one architecture runs, as backend ops over the weights and arena slots each is handed; none names a tensor or a metadata key (docs/ADDING-AN-ARCHITECTURE.md, One owner).

namespace infer::blocks {

// An image row's (start, row, column) interleaved over `half` rotated pairs as HF's Qwen 3.5 interleaves its MRoPE sections (ModelPlan::image_streams).
// Pair j takes the row where j mod 3 is 1 inside three times the second section, the column where it is 2 inside three times the third, and the start elsewhere.
inline std::vector<uint8_t> interleaved_streams(const std::vector<int>& sections, size_t half) {
    std::vector<uint8_t> of(half, 0);
    for (size_t j = 0; j < half; ++j) {
        if (j % 3 == 1 && j < 3 * (size_t)sections[1]) of[j] = 1;
        if (j % 3 == 2 && j < 3 * (size_t)sections[2]) of[j] = 2;
    }
    return of;
}

// A routed layer's part issues the routed products, and a grouped expert call needs mixed-type support too when both declared projections exist and their storage tags differ; both are the part's the gate role runs in.
inline void routed_ops(LayerPlan& layer, const TensorIndex& tensors, uint16_t gate, uint16_t up) {
    const TensorView *g = nullptr, *u = nullptr;
    Part part = Part::ffn;
    for (const Role& role : layer.roles) {
        if (role.id != gate && role.id != up) continue;
        if (role.id == gate) part = role.part;
        const auto tensor = tensors.find(role.name);
        if (tensor) (role.id == gate ? g : u) = &tensors.view(*tensor);
    }
    layer.ops.push_back({part, backend::Op::routed_experts});
    if (g && u && g->type != u->type) layer.ops.push_back({part, backend::Op::mixed_experts});
}

// A drafter's head, `output` over the `nin`-wide rows `x`: one device's logits and their argmax as the next ids, or on a tensor group the member's vocabulary rows and their candidate, which Model::draft_record sums and picks.
// mi50-qwen4: on one device a draft reads only the head's first LLMX_DRAFT_VOCAB rows (unset or 0: all of them). A draft is an
// argmax that verify then checks, and BPE ids run roughly by frequency, so the low ids hold most drafts while the bytes read fall
// in proportion (the head is 417 MB at Q6_K on Qwen4-35B-A3B, read once a draft step); an id past them is never drafted.
inline size_t draft_vocab(size_t n) {
    static const size_t v = [] {
        const char* e = std::getenv("LLMX_DRAFT_VOCAB");
        return e ? size_t(std::strtoull(e, nullptr, 10)) : size_t(0);
    }();
    return v && v < n ? v : n;
}
// mi50-qwen4: LLMX_DRAFT_RANK names a file of 32-bit token ids, most frequent first (tools/mi50/draft_rank.py): a draft then reads
// the head rows of its first LLMX_DRAFT_VOCAB ids, copied once into a buffer of their own, and maps its argmax back to the id.
// Ids in BPE order hold fewer of the drafts a frequency order does (code: 76 / 62 / 47% kept at 65536 against 89 / 74 / 58% for
// the whole vocabulary). Null where unset, unreadable, or the backend cannot map ids.
struct DraftRanked {
    backend::BufferPtr rows, map;
    size_t n = 0;
};
inline const std::vector<uint32_t>& draft_rank_ids() {
    static const std::vector<uint32_t> ids = [] {
        std::vector<uint32_t> v;
        const char* e = std::getenv("LLMX_DRAFT_RANK");
        if (!e || !*e) return v;
        if (FILE* f = std::fopen(e, "rb")) {
            uint32_t buf[4096];
            size_t got;
            while ((got = std::fread(buf, sizeof(uint32_t), 4096, f)) > 0) v.insert(v.end(), buf, buf + got);
            std::fclose(f);
        }
        return v;
    }();
    return ids;
}
inline const DraftRanked* draft_ranked(backend::Backend& b, const Weight& output) {
    const std::vector<uint32_t>& ids = draft_rank_ids();
    const size_t n = draft_vocab(output.nout);
    if (ids.empty() || n >= output.nout || n > ids.size()) return nullptr;
    const backend::WeightView w = output.operand();
    const quant::StorageType* type = quant::storage_type(w.type);
    if (!type || !type->block_size || w.scale_count || output.nin % type->block_size) return nullptr;
    const size_t row_bytes = output.nin / type->block_size * type->type_size;
    if (row_bytes % sizeof(float)) return nullptr;
    for (size_t i = 0; i < n; ++i)
        if (ids[i] >= output.nout) return nullptr;
    // Kept for the process's life: one entry a (backend, head), never freed, so no buffer outlives its backend's teardown order.
    static std::vector<std::pair<std::pair<const void*, const void*>, DraftRanked*>> cache;
    const std::pair<const void*, const void*> key{&b, w.data.buffer};
    for (auto& [k, v] : cache)
        if (k == key) return v->n ? v : nullptr;
    auto* r = new DraftRanked;
    cache.push_back({key, r});
    r->rows = b.alloc_weight(n * row_bytes);
    r->map = b.alloc(n * sizeof(uint32_t));
    const size_t width = row_bytes / sizeof(float);
    for (size_t at = 0; at < n; at += 2048) {
        const size_t c = std::min<size_t>(2048, n - at);
        b.gather_rows({r->rows.get(), at * width}, w.data, width, ids.data() + at, c);
    }
    b.write(*r->map, 0, ids.data(), n * sizeof(uint32_t));
    r->n = n;
    return r;
}
inline void draft_head(const DraftStep& s, const Weight& output, backend::CSlice x, size_t nin) {
    if (s.width == 1)
        if (const DraftRanked* r = draft_ranked(s.b, output)) {
            backend::WeightView w = output.operand();
            w.data = {r->rows.get(), 0};
            s.b.matmul_logits(w, x, s.logits, nin, r->n, s.rows, s.runs, s.dtype);
            s.b.argmax_rows(s.next, s.logits, s.rows, r->n);
            // The draft is the last row's (a chain's first step reads every row the verify kept): coupled, it is drawn over the argmax.
            if (draft_couple_wanted() && s.rows >= 1) {
                DraftCouple& c = draft_couple();
                std::lock_guard<std::mutex> lock(c.m);
                if (c.on && c.next < c.u.size())
                    s.b.draft_sample({s.next.buffer, s.next.offset + (s.rows - 1)}, {s.logits.buffer, s.logits.offset + (s.rows - 1) * r->n}, r->n, c.temp, c.top_k, c.top_p,
                                     c.u[c.next++], {r->map.get(), 0});
            }
            if (s.b.map_ids(s.next, {r->map.get(), 0}, s.rows, r->n, output.nout, s.id)) return;
            throw std::runtime_error("inference: LLMX_DRAFT_RANK on a backend that cannot map draft ids");
        }
    const size_t n = s.width > 1 ? output.nout : draft_vocab(output.nout);
    s.b.matmul_logits(output.operand(), x, s.logits, nin, n, s.rows, s.runs, s.dtype);
    if (s.width > 1) s.b.argmax_part(s.partial, s.logits, s.rows, n, s.first, s.member, s.width);
    else s.b.argmax_rows(s.next, s.logits, s.rows, n, s.id);
}

// Declare how role `id` of `roles` splits over a tensor group (Role::shard); a role the list lacks is the plan's error.
inline void shard(std::vector<Role>& roles, uint16_t id, Axis axis, std::vector<ShardSection> sections) {
    for (Role& role : roles)
        if (role.id == id) {
            role.shard = {axis, std::move(sections)};
            return;
        }
    throw std::logic_error("inference: no role to split with id " + std::to_string(id));
}

// Role `id` split by its `vocab` vocabulary rows, unevenly where a width does not divide them, as a head or a split embedding is.
inline void shard_vocab(std::vector<Role>& roles, uint16_t id, uint64_t vocab) {
    ShardSection rows{vocab, 1, 1, "vocabulary rows"};
    rows.uneven = true;
    shard(roles, id, Axis::rows, {rows});
}

// A routed layer's split: each expert's hidden rows, the gate and up stacks by the `ff` rows of each of their `experts` matrices and the down stack by as many columns, the shared expert likewise as one expert; the router stays whole.
// The down stack splits on whole blocks of its type, so a member holds the blocks covering its share and its gate and up stacks a row for each covered column, zero where another member owns it (ShardSection::align).
inline void shard_experts(std::vector<Role>& roles, const TensorIndex& tensors, uint16_t gate, uint16_t up, uint16_t down, uint64_t ff, uint64_t experts) {
    uint64_t block = 1;
    for (const Role& role : roles)
        if (role.id == down)
            if (const auto tensor = tensors.find(role.name))
                if (const quant::StorageType* type = quant::storage_type(tensors.view(*tensor).type)) block = type->block_size;
    shard(roles, gate, Axis::rows, {{ff, 1, experts, "rows of each expert", false, block}});
    shard(roles, up, Axis::rows, {{ff, 1, experts, "rows of each expert", false, block}});
    shard(roles, down, Axis::columns, {{ff, 1, 1, "expert columns", false, block}});
}

// The SwiGLU block's split: the gate and up projections by their `ff` rows, the down projection by as many columns.
inline void shard_swiglu(std::vector<Role>& roles, uint16_t gate, uint16_t up, uint16_t down, uint64_t ff) {
    shard(roles, gate, Axis::rows, {{ff, 1, 1, "feed-forward rows"}});
    shard(roles, up, Axis::rows, {{ff, 1, 1, "feed-forward rows"}});
    shard(roles, down, Axis::columns, {{ff, 1, 1, "feed-forward columns"}});
}

// A weight's product into `out`, the buffer passed by raw pointer, not by handle, so building one copies no shared pointer on the per-token path.
inline backend::Projection projection(const Weight& w, backend::Slice out) {
    backend::Projection p{w.operand(), out, w.nout};
    p.first = w.first, p.pitch = w.pitch;
    return p;
}

// A part's last projection, whose output joins the residual: added to it on one device, and on a tensor group written as the member's partial rows, which the runtime sums into every member's residual (Step::partial).
inline void join(const Step& s, const Weight& w, backend::CSlice in) {
    if (s.width > 1) s.b.matmul(w.operand(), in, s.partial, w.nin, w.nout, s.rows, s.runs, s.dtype);
    else s.b.matmul_add(w.operand(), in, s.x, w.nin, w.nout, s.rows, s.runs, s.dtype);
}

// A part's entry norm of the residual into `h`, unless the group's sum before the part wrote it (Step::normed, LayerPlan::Entry).
inline void enter(const Step& s, const Weight& norm, backend::Slice h, size_t width, float eps) {
    if (!s.normed) s.b.rms_norm_rows(h, s.x, norm.slice(), s.rows, width, width, eps, s.runs);
}

// The rows of `table` the ids name, into `x`, those of the step's fed runs from their ids on the device.
inline void embed(const Step& s, const Weight& table, const uint32_t* ids, backend::Slice x) {
    // Fed runs never overlap, so rows they cover in full leave no host id to embed.
    size_t fed = 0;
    for (size_t i = 0; i < s.n_fed; ++i) fed += s.fed[i].count;
    if (fed < s.rows) s.b.embed(x, table.operand(), table.nin, table.nout, ids, s.rows);
    for (size_t i = 0; i < s.n_fed; ++i)
        s.b.embed_ids({x.buffer, x.offset + s.fed[i].row * table.nin}, table.operand(), table.nin, table.nout, s.fed[i].ids, s.fed[i].count);
}
inline void embed(const Step& s, const Weight& table, const uint32_t* ids) { embed(s, table, ids, s.x); }

// The SwiGLU feed-forward block over the normed rows `h`: the residual gains down(silu(gate h) * up h), through the slots `g`, `u` and `act`, each as wide as the block.
// `glu` is silu_mul's GLU, SiLU or quick_gelu with its clamp.
inline void swiglu(const Step& s, const Weight& gate, const Weight& up, const Weight& down, backend::Slice h, backend::Slice g, backend::Slice u, backend::Slice act,
                   backend::Glu glu = {}) {
    s.b.glu_products(projection(gate, g), projection(up, u), act, glu, h, gate.nin, s.rows, s.runs, s.dtype);
    join(s, down, act);
}

// A layer's shared expert: its SwiGLU weights and the vector gating its row, null where it has none.
struct SharedExpert {
    const Weight &gate, &up, &down;
    const Weight* row_gate;
    backend::Glu glu = {};
};

// A routed step's picks and router scores handed to the route hook (ModelOptions::routes), read back after the step; only a probe sets the hook, so the read's wait is never on a served pass.
inline void report_routes(const Step& s, size_t k, backend::Slice ids, backend::Slice scores, size_t n_expert) {
    if (!s.routes) return;
    std::vector<uint32_t> picked(s.rows * k);
    std::vector<float> logits(s.rows * n_expert);
    s.b.read(*ids.buffer, ids.offset * sizeof(float), picked.data(), picked.size() * sizeof(uint32_t));
    s.b.read(*scores.buffer, scores.offset * sizeof(float), logits.data(), logits.size() * sizeof(float));
    (*s.routes)(s.layer, s.rows, k, picked.data(), n_expert, logits.data());
}

// Routed experts over the normed rows `h` as one backend op (Backend::moe_step), picked by `rule`, through the GLU `glu`, then `shared` gated into `row_gate`, joining the residual or a member's partial rows.
// `g`, `u` and `act` hold k routed rows a token and the shared expert's after rows * k of them; `zero`, a row of zeros, clears the residual first, and a member's partial rows are cleared from the step's own.
inline void moe_step(const Step& s, const Weight& router, const Weight& gate, const Weight& up, const Weight& down, size_t k, const backend::RouteRule& rule,
                     backend::Slice h, backend::Slice g, backend::Slice u, backend::Slice act, backend::Slice scores, backend::Slice ids, backend::Slice weights,
                     const SharedExpert* shared = nullptr, backend::Slice row_gate = {}, const backend::Buffer* zero = nullptr, backend::Glu glu = {}) {
    const size_t routed = s.rows * k * gate.nout;
    const auto past = [&](backend::Slice slot) { return backend::Slice{slot.buffer, slot.offset + routed}; };
    backend::MoeShared sh{};
    if (shared)
        sh = {projection(shared->gate, past(g)), projection(shared->up, past(u)), shared->down.operand(), past(act),
              shared->row_gate ? projection(*shared->row_gate, row_gate) : backend::Projection{}, shared->glu};
    const backend::MoeStep m{projection(router, scores), k, rule, ids, weights, projection(gate, g), projection(up, u), down.operand(), act,
                             shared ? &sh : nullptr, zero ? zero : s.width > 1 ? s.zero : nullptr, s.scratch, glu, nullptr, s.experts};
    s.b.moe_step(m, h, s.width > 1 ? s.partial : s.x, router.nin, s.rows, s.runs, s.dtype);
    report_routes(s, k, ids, scores, router.nout);
}

// An MTP block's input (docs/SPECULATIVE.md, section 7): `pair` holds 2 * rows rows of E, the tokens' rows then the target's before them, normed in place by `enorm` and `hnorm`, joined token first through `side` and projected by `eh_proj`.
inline void nextn_input(const Step& s, const Weight& enorm, const Weight& hnorm, const Weight& eh_proj, backend::Slice pair, backend::Slice side,
                        backend::Slice out, float eps) {
    const size_t E = enorm.nin, n = s.rows;
    const backend::Slice prev{pair.buffer, pair.offset + n * E};
    s.b.rms_norm_rows(pair, pair, enorm.slice(), n, E, E, eps);
    s.b.rms_norm_rows(prev, prev, hnorm.slice(), n, E, E, eps);
    backend::Slice in = pair;
    if (n > 1) {
        std::vector<uint32_t> order(2 * n);
        for (size_t r = 0; r < n; ++r) {
            order[2 * r] = (uint32_t)r;
            order[2 * r + 1] = (uint32_t)(n + r);
        }
        s.b.gather_rows(side, pair, E, order.data(), 2 * n);
        in = side;
    }
    s.b.matmul(eh_proj.operand(), in, out, eh_proj.nin, eh_proj.nout, n, s.runs, s.dtype);
}

// An n-gram hash's fields, read by ngram_rows; `fill_id` stands in before the start and, when `fill_cuts`, for every older token once it appears in text.
// A nonempty `token_map` maps every id, the fill's included, into [0, mapped_vocab) before the fold.
struct NgramHash {
    int ngram_size = 0, heads_per_ngram = 0, fill_id = 0;
    std::vector<uint64_t> multipliers, head_offsets, head_vocab_sizes;
    std::vector<uint32_t> token_map;
    uint32_t mapped_vocab = 0;
    bool fill_cuts = true;
    std::optional<uint32_t> dead_id;
};

// The table rows of a token chunk by the n-gram hash: previous is the oldest-first tail immediately before current, and output is token-major, `heads_per_ngram` rows for each order past the first.
inline size_t ngram_rows(const NgramHash& h, uint32_t vocab_size,
                         const uint32_t* previous, size_t previous_count,
                         const uint32_t* current, size_t current_count,
                         int32_t* output, size_t output_capacity) {
    if (!vocab_size || h.fill_id < 0 || uint32_t(h.fill_id) >= vocab_size)
        throw std::runtime_error("inference: n-gram token id is outside the vocabulary");
    // Multipliers and head sizes are the references' int64 values.
    const auto beyond_int64 = [](uint64_t v) { return v > uint64_t(std::numeric_limits<int64_t>::max()); };
    if (h.ngram_size < 2 || h.heads_per_ngram <= 0 ||
        size_t(h.ngram_size) != h.multipliers.size() || std::any_of(h.multipliers.begin(), h.multipliers.end(), beyond_int64))
        throw std::runtime_error("inference: invalid n-gram metadata");
    const bool mapped = !h.token_map.empty();
    if (mapped != (h.mapped_vocab != 0))
        throw std::runtime_error("inference: an n-gram token map and its range come together");
    if (mapped && h.token_map.size() != vocab_size)
        throw std::runtime_error("inference: the n-gram token map does not cover the vocabulary");
    const size_t max_previous = size_t(h.ngram_size - 1);
    if (previous_count > max_previous || (previous_count && !previous) || (current_count && !current))
        throw std::runtime_error("inference: invalid n-gram token history");
    const size_t heads = size_t(h.ngram_size - 1) * size_t(h.heads_per_ngram);
    if (h.head_offsets.size() != heads || h.head_vocab_sizes.size() != heads ||
        std::any_of(h.head_vocab_sizes.begin(), h.head_vocab_sizes.end(), [&](uint64_t size) { return !size || beyond_int64(size); }))
        throw std::runtime_error("inference: invalid n-gram head metadata");
    if (current_count && heads > std::numeric_limits<size_t>::max() / current_count)
        throw std::runtime_error("inference: n-gram output size overflow");
    const size_t required = current_count * heads;
    if (required > output_capacity || (required && !output))
        throw std::runtime_error("inference: n-gram output buffer is too small");

    const auto valid = [&](uint32_t id) { return id < vocab_size && (!mapped || h.token_map[id] < h.mapped_vocab); };
    if (!valid(uint32_t(h.fill_id)))
        throw std::runtime_error("inference: n-gram token id is outside the vocabulary");
    for (size_t i = 0; i < previous_count; ++i)
        if (!valid(previous[i]))
            throw std::runtime_error("inference: n-gram token id is outside the vocabulary");
    for (size_t i = 0; i < current_count; ++i)
        if (!valid(current[i]))
            throw std::runtime_error("inference: n-gram token id is outside the vocabulary");

    const auto map = [&](uint32_t id) -> uint64_t { return mapped ? h.token_map[id] : id; };
    const size_t ngram = size_t(h.ngram_size);
    const size_t per_ngram = size_t(h.heads_per_ngram);
    const size_t history_count = previous_count;
    for (size_t i = 0; i < current_count; ++i) {
        auto token_before = [&](size_t distance) -> uint32_t {
            const size_t prefix_count = history_count + i;
            if (distance > prefix_count) return uint32_t(h.fill_id);
            const size_t index = prefix_count - distance;
            return index < history_count ? previous[index] : current[index - history_count];
        };
        bool cut = h.dead_id && current[i] == *h.dead_id;
        uint64_t mixed = map(cut ? uint32_t(h.fill_id) : current[i]) * h.multipliers[0];
        for (size_t s = 1; s < ngram; ++s) {
            uint32_t token = cut ? uint32_t(h.fill_id) : token_before(s);
            if (h.dead_id && token == *h.dead_id) {
                token = uint32_t(h.fill_id);
                cut = true;
            }
            cut = cut || (h.fill_cuts && token == uint32_t(h.fill_id));
            mixed ^= map(token) * h.multipliers[s];
            // The fold is the references' int64: the products wrap, and a negative fold takes the floor modulo (docs/QWEN38-FLASH.md, the n-gram hash).
            const int64_t folded = int64_t(mixed);
            const size_t first_head = (s - 1) * per_ngram;
            for (size_t g = 0; g < per_ngram; ++g) {
                const size_t head = first_head + g;
                const int64_t size = int64_t(h.head_vocab_sizes[head]);
                int64_t row = folded % size;
                if (row < 0) row += size;
                output[i * heads + head] = int32_t(uint64_t(row) + h.head_offsets[head]);
            }
        }
    }
    return required;
}


struct NgramGateWeights {
    const Weight &key, &value, &norm_key, &norm_query;
};

struct NgramGateScratch {
    backend::Slice key, value, query;
};

// The n-gram gate over the gathered rows `embeddings`, `embedding_dim` wide: the H streams' keys and the value projected, the keys and stream rows normed, the value gated into `gated`.
// Each stream gates by its dot's signed square root, a zero dot's sign as `zero` gives it.
inline void ngram_gate(const Step& s, const NgramGateWeights& w, backend::CSlice embeddings, size_t embedding_dim, size_t E, size_t H, float eps,
                       backend::Slice gated, const NgramGateScratch& tmp, backend::ZeroSign zero = backend::ZeroSign::none) {
    s.b.matmul_group({projection(w.key, tmp.key), projection(w.value, tmp.value)},
                     embeddings, embedding_dim, s.rows, s.runs, s.dtype);
    s.b.group_rms_norm(tmp.key, tmp.key, w.norm_key.slice(), s.rows, H, E, eps, s.runs);
    s.b.group_rms_norm(tmp.query, s.x, w.norm_query.slice(), s.rows, H, E, eps, s.runs);
    s.b.signed_sqrt_gate(gated, tmp.key, tmp.query, tmp.value, s.rows, H, E, s.runs, zero);
}

// The head: the rows that want logits are not contiguous once entries mix, so they are compacted into `rows` first, then normed and projected once over exactly those rows.
inline void head(const HeadStep& s, const Weight& norm, const Weight& out, float eps, backend::Slice rows) {
    const size_t E = out.nin;
    s.b.gather_rows(rows, s.x, E, s.pick, s.want);
    s.b.rms_norm_rows(rows, rows, norm.slice(), s.want, E, E, eps);
    s.b.matmul_logits(out.operand(), rows, s.logits, out.nin, out.nout, s.want, s.head_runs, s.dtype);
}

} // namespace infer::blocks
