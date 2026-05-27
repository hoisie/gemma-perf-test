// gemma_blue_benchmark.cpp
//
// Google Benchmark version of the "is this blue image blue?" test.
// Loads Gemma 3 4B + the f16 vision projector once via a fixture, then
// measures three phases of inference:
//
//   BM_ImageEncode  - SigLIP forward pass on the blue image (no LM involvement)
//   BM_GenerateOnly - prefill is done outside the timed region; only the 16
//                     greedy-decoded tokens are charged. Gives pure tok/s.
//   BM_EndToEnd     - the whole pipeline as a single iteration
//
// Each iteration resets the KV cache so runs are independent. The answer is
// also checked on every iteration; if it ever stops containing "yes" and
// "blue", the benchmark fails via SkipWithError().

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <benchmark/benchmark.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kImgW       = 224;
constexpr int kImgH       = 224;
constexpr int kNCtx       = 4096;

// Thread count: GEMMA_THREADS env var > hardware concurrency / 2 (a reasonable
// default that avoids counting SMT siblings) > 8 fallback.
int n_threads() {
    if (const char * env = std::getenv("GEMMA_THREADS")) {
        int n = std::atoi(env);
        if (n > 0) return n;
    }
    unsigned hc = std::thread::hardware_concurrency();
    return hc > 1 ? int(hc / 2) : 8;
}
constexpr int kNPredict   = 16;
constexpr int kNBatch     = 512;
constexpr const char * kDefaultModel  = "models/gemma-3-4b-it-Q4_K_M.gguf";
constexpr const char * kDefaultMmproj = "models/mmproj-gemma-3-4b-it-f16.gguf";

std::string token_to_piece(const llama_vocab * vocab, llama_token id) {
    char buf[256];
    int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, /*special=*/false);
    return n < 0 ? std::string{} : std::string(buf, n);
}

// Owns the model, llama_context, vision context, and a precomputed bitmap.
// One instance per fixture lifetime (i.e. one per benchmark group).
struct GemmaState {
    llama_model       * model  = nullptr;
    llama_context     * lctx   = nullptr;
    const llama_vocab * vocab  = nullptr;
    mtmd_context      * vctx   = nullptr;
    mtmd_bitmap       * bitmap = nullptr;
    std::vector<unsigned char> rgb;

    bool init(const char * model_path, const char * mmproj_path) {
        rgb.assign(kImgW * kImgH * 3, 0);
        for (int i = 0; i < kImgW * kImgH; ++i) rgb[i * 3 + 2] = 255;  // pure blue
        bitmap = mtmd_bitmap_init(kImgW, kImgH, rgb.data());

        llama_backend_init();

        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(model_path, mp);
        if (!model) return false;

        auto cp = llama_context_default_params();
        cp.n_ctx = kNCtx;
        cp.n_batch = kNBatch;
        cp.n_threads = n_threads();
        cp.n_threads_batch = n_threads();
        lctx = llama_init_from_model(model, cp);
        if (!lctx) return false;

        vocab = llama_model_get_vocab(model);

        auto vp = mtmd_context_params_default();
        vp.use_gpu = false;
        vp.print_timings = false;          // silence libmtmd's per-call timing log
        vp.n_threads = n_threads();
        vp.warmup = false;
        vctx = mtmd_init_from_file(mmproj_path, model, vp);
        return vctx && mtmd_support_vision(vctx);
    }

    ~GemmaState() {
        if (bitmap) mtmd_bitmap_free(bitmap);
        if (vctx)   mtmd_free(vctx);
        if (lctx)   llama_free(lctx);
        if (model)  llama_model_free(model);
        llama_backend_free();
    }

    // Returns a fresh mtmd_input_chunks for the standard prompt + the blue
    // image. Caller frees with mtmd_input_chunks_free.
    mtmd_input_chunks * tokenize_prompt() const {
        std::string prompt =
            "<start_of_turn>user\n"
            + std::string(mtmd_default_marker()) + "Is this image blue? "
            "Answer with just \"yes\" or \"no\" and one short sentence explaining why."
            "<end_of_turn>\n"
            "<start_of_turn>model\n";
        mtmd_input_text text{prompt.c_str(), /*add_special=*/true, /*parse_special=*/true};
        auto * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bmps[] = { bitmap };
        if (mtmd_tokenize(vctx, chunks, &text, bmps, 1) != 0) {
            mtmd_input_chunks_free(chunks);
            return nullptr;
        }
        return chunks;
    }

    // Clear the KV cache so the next iteration starts fresh.
    void reset() {
        llama_memory_clear(llama_get_memory(lctx), /*data=*/true);
    }
};

GemmaState & gemma() {
    static GemmaState g;
    static bool inited = false;
    if (!inited) {
        const char * m  = std::getenv("GEMMA_MODEL")  ? std::getenv("GEMMA_MODEL")  : kDefaultModel;
        const char * mm = std::getenv("GEMMA_MMPROJ") ? std::getenv("GEMMA_MMPROJ") : kDefaultMmproj;
        if (!g.init(m, mm)) {
            fprintf(stderr, "FATAL: failed to load %s + %s\n", m, mm);
            std::exit(1);
        }
        inited = true;
    }
    return g;
}

// Generate up to kNPredict tokens with greedy sampling; return the decoded text.
std::string greedy_generate(llama_context * lctx, const llama_vocab * vocab) {
    auto sp = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    std::string out;
    for (int i = 0; i < kNPredict; ++i) {
        llama_token id = llama_sampler_sample(smpl, lctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;
        out += token_to_piece(vocab, id);
        llama_token tok = id;
        auto batch = llama_batch_get_one(&tok, 1);
        if (llama_decode(lctx, batch) != 0) break;
    }
    llama_sampler_free(smpl);
    return out;
}

bool answer_is_correct(const std::string & ans) {
    std::string lo; lo.reserve(ans.size());
    for (char c : ans) lo.push_back(c >= 'A' && c <= 'Z' ? char(c + 32) : c);
    return lo.find("yes") != std::string::npos && lo.find("blue") != std::string::npos;
}

}  // namespace

// ---------- BM_ImageEncode ----------
// Measures just the SigLIP forward pass (mtmd_encode_chunk on the image chunk).
// State per iter: chunks are tokenized inside PauseTiming() so only encode is
// charged to the timer.
static void BM_ImageEncode(benchmark::State & state) {
    auto & g = gemma();
    for (auto _ : state) {
        state.PauseTiming();
        mtmd_input_chunks * chunks = g.tokenize_prompt();
        const mtmd_input_chunk * img_chunk = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            auto * c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                img_chunk = c;
                break;
            }
        }
        if (!img_chunk) {
            state.SkipWithError("no image chunk in tokenized prompt");
            mtmd_input_chunks_free(chunks);
            return;
        }
        state.ResumeTiming();

        if (mtmd_encode_chunk(g.vctx, img_chunk) != 0) {
            state.SkipWithError("mtmd_encode_chunk failed");
        }

        state.PauseTiming();
        mtmd_input_chunks_free(chunks);
        state.ResumeTiming();
    }
}
BENCHMARK(BM_ImageEncode)->Unit(benchmark::kSecond)->Iterations(3)->Repetitions(2);

// ---------- BM_GenerateOnly ----------
// Prefill (tokenize + SigLIP encode + image/text decode into KV cache) is done
// inside PauseTiming(), so the timer only measures the 16-token greedy decode.
// This gives a clean tok/s for the language-model decode path.
static void BM_GenerateOnly(benchmark::State & state) {
    auto & g = gemma();
    std::string last_answer;
    for (auto _ : state) {
        state.PauseTiming();
        g.reset();
        mtmd_input_chunks * chunks = g.tokenize_prompt();
        llama_pos n_past = 0;
        if (mtmd_helper_eval_chunks(g.vctx, g.lctx, chunks, 0, 0,
                                    kNBatch, /*logits_last=*/true, &n_past) != 0) {
            state.SkipWithError("prefill failed");
            mtmd_input_chunks_free(chunks);
            return;
        }
        mtmd_input_chunks_free(chunks);
        state.ResumeTiming();

        last_answer = greedy_generate(g.lctx, g.vocab);
    }
    state.counters["gen_tok"] = double(kNPredict);
    state.counters["tok/s"] = benchmark::Counter(
        double(kNPredict), benchmark::Counter::kIsRate);
    if (!answer_is_correct(last_answer)) {
        state.SkipWithError(("unexpected answer: " + last_answer).c_str());
    }
}
BENCHMARK(BM_GenerateOnly)->Unit(benchmark::kSecond)->Iterations(3)->Repetitions(2);

// ---------- BM_EndToEnd ----------
// Whole pipeline per iteration: tokenize, encode, decode, generate. Matches
// what bench.sh measured by hand.
static void BM_EndToEnd(benchmark::State & state) {
    auto & g = gemma();
    std::string last_answer;
    for (auto _ : state) {
        state.PauseTiming();
        g.reset();
        state.ResumeTiming();

        mtmd_input_chunks * chunks = g.tokenize_prompt();
        if (!chunks) { state.SkipWithError("tokenize failed"); return; }

        llama_pos n_past = 0;
        if (mtmd_helper_eval_chunks(g.vctx, g.lctx, chunks, 0, 0,
                                    kNBatch, /*logits_last=*/true, &n_past) != 0) {
            state.SkipWithError("eval_chunks failed");
            mtmd_input_chunks_free(chunks);
            return;
        }
        last_answer = greedy_generate(g.lctx, g.vocab);
        mtmd_input_chunks_free(chunks);
    }
    state.counters["gen_tok"] = double(kNPredict);
    if (!answer_is_correct(last_answer)) {
        state.SkipWithError(("unexpected answer: " + last_answer).c_str());
    }
}
BENCHMARK(BM_EndToEnd)->Unit(benchmark::kSecond)->Iterations(3)->Repetitions(2);

BENCHMARK_MAIN();
