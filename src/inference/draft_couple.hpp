#pragma once
#include <cstdlib>
#include <mutex>
#include <vector>

#include "inference/sampler.hpp"

namespace infer {

// mi50-qwen4: coupled drafts (LLMX_DRAFT_COUPLE; DICE, arXiv 2611.27891): the drafting caller gives a lone request's sampling
// settings and the next uniforms its generator will give the verify's rows (a copy of it, so the request's draws are untouched);
// the ranked head then draws its draft i with uniform i as the sampler draws (Backend::draft_sample) where it took the argmax.
// The verify decides every token as before, so the output is the run's without drafts; only which tokens are drafted changes.
struct DraftCouple {
    std::mutex m;
    bool on = false;
    float temp = 0.0f, top_p = 1.0f;
    int top_k = 0;
    std::vector<float> u;
    size_t next = 0;
};
inline DraftCouple& draft_couple() {
    static DraftCouple c;
    return c;
}
inline bool draft_couple_wanted() {
    static const bool on = std::getenv("LLMX_DRAFT_COUPLE") != nullptr;
    return on;
}
inline void set_draft_couple(bool on, float temp, int top_k, float top_p, std::vector<float> u) {
    if (!draft_couple_wanted()) return;
    DraftCouple& c = draft_couple();
    std::lock_guard<std::mutex> lock(c.m);
    c.on = on && temp > 0.0f && !u.empty();
    c.temp = temp, c.top_k = top_k, c.top_p = top_p, c.u = std::move(u), c.next = 0;
}
// The next `k` uniforms `rng` gives, from a copy, for a lone request's coupled drafts under `s` (plain draws only: no penalty, no min_p).
inline void couple_drafts(const Sampling& s, const RNG& rng, size_t k) {
    if (!draft_couple_wanted()) return;
    const bool plain = s.temp > 0.0f && !(s.penalty > 0.0f && s.penalty != 1.0f) && s.presence_penalty == 0.0f && s.frequency_penalty == 0.0f && s.min_p == 0.0f;
    std::vector<float> u;
    if (plain) {
        RNG c = rng;
        for (size_t i = 0; i < k; ++i) u.push_back(c.unit());
    }
    set_draft_couple(plain, s.temp, s.top_k, s.top_p, std::move(u));
}
inline void uncouple_drafts() {
    if (draft_couple_wanted()) set_draft_couple(false, 0.0f, 0, 1.0f, {});
}

} // namespace infer
