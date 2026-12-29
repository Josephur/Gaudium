/* Tiny C host for the isolated mixed-host linkage smoke test.
 * Calls the OpenRattle `extern "C"` export joined via `tools/rattle/join-cc`
 * (`rattle link --unproved --image`) on the exact same inputs as `src/main.rt`.
 */
#include <stdint.h>
#include <stdio.h>

extern uint32_t gaudium_asm_probe_sum_bias(uint32_t lhs, uint32_t rhs);

int main(int argc, char **argv) {
    (void)argv;
    uint32_t z = (uint32_t)(argc - 1);
    printf("zero: %u\n", gaudium_asm_probe_sum_bias(z, z));
    printf("small: %u\n", gaudium_asm_probe_sum_bias(z + 1u, z + 2u));
    printf("wrap1: %u\n", gaudium_asm_probe_sum_bias(z + 0xfffffff0u, z + 0x25u));
    printf("wrap2: %u\n", gaudium_asm_probe_sum_bias(z + 0xffffffffu, z + 0xffffffffu));
    return 0;
}
