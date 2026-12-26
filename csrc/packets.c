#include "rapidtt_c.h"
#include "rapidtt_asm.h"

int rapid_tb1920(const uint8_t *packets, int64_t count, uint8_t *out) {
    if (count < 0 || (count && (!packets || !out))) return -1;
    int bad = 0;
    if (count < 64) {
        for (int64_t i = 0; i < count; ++i)
            bad |= rapid_asm_tb1920_packet(packets + i * 1792, out + i * 1920);
    } else {
        #pragma omp parallel for reduction(|:bad) schedule(static)
        for (int64_t i = 0; i < count; ++i)
            bad |= rapid_asm_tb1920_packet(packets + i * 1792, out + i * 1920);
    }
    return bad ? -2 : 0;
}
