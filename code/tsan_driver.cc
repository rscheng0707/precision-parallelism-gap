/* Minimal driver used ONLY for the ThreadSanitizer race-detection pass.
 *
 * ParEval's own models/{serial,omp}-driver.cc runs validate() plus 5+5
 * timing iterations of compute()/best() -- correct for benchmarking, but
 * under -fsanitize=thread (5-15x slowdown per the README) that compounds
 * badly at ParEval's real problem sizes (up to 1<<24 elements).
 *
 * Correctness is already established by the real driver in the normal
 * (non-TSan) build; this pass only needs to know whether a single call to
 * compute() races. So: init, one compute(), destroy. No validate(), no
 * best(), no loop.
 */
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(USE_OMP)
#include <omp.h>
#endif

class Context;
extern "C++" {
    Context *init();
    void compute(Context *ctx);
    void destroy(Context *ctx);
}

int main(int argc, char **argv) {
#if defined(USE_OMP)
    int num_threads = argc > 1 ? std::stoi(std::string(argv[1])) : 4;
    omp_set_num_threads(num_threads);
#endif
    Context *ctx = init();
    compute(ctx);
    destroy(ctx);
    return 0;
}
