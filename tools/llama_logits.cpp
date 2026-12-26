// Print llama.cpp's logits for a list of token ids, as raw float32 (one row per
// requested position), so Tubali's output can be compared against it.
//
//   llama_logits <model.gguf> <out.bin> <threads> <comma-separated token ids> [all]
//
// Without "all" only the last position's logits are written. NO_REPACK=1 turns off
// llama.cpp's repacked weight layouts; NO_FA=1 turns off flash attention (which rounds
// queries and attention weights to f16 on the CPU). Build it against a llama.cpp checkout:
//
//   g++ -O2 -std=c++17 tools/llama_logits.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin \
//       -Wno-deprecated-declarations -o llama_logits
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.gguf out.bin threads ids [all]\n", argv[0]);
        return 1;
    }
    const bool all = argc > 5 && strcmp(argv[5], "all") == 0;
    std::vector<llama_token> toks;
    for (char * p = strtok(argv[4], ","); p; p = strtok(nullptr, ",")) {
        toks.push_back(atoi(p));
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (getenv("NO_REPACK")) { mp.use_extra_bufts = false; }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + 16;
    cp.n_batch = toks.size();
    cp.n_ubatch = toks.size();
    cp.n_threads = atoi(argv[3]);
    cp.n_threads_batch = cp.n_threads;
    if (getenv("NO_FA")) { cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; }
    llama_context * ctx = llama_init_from_model(model, cp);
    llama_batch b = llama_batch_init(toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); i++) {
        b.token[i] = toks[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = all || i + 1 == toks.size();
    }
    b.n_tokens = toks.size();
    if (llama_decode(ctx, b) != 0) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * f = fopen(argv[2], "wb");
    for (size_t i = 0; i < toks.size(); i++) {
        if (!b.logits[i]) continue;
        const float * l = llama_get_logits_ith(ctx, i);
        fwrite(l, sizeof(float), n_vocab, f);
    }
    fclose(f);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
