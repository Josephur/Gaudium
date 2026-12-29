/* Tiny C host for the isolated mixed-host linkage smoke test.
 * Calls the OpenRattle `extern "C"` export joined via `tools/rattle/join-cc`
 * (`rattle link --unproved --image`) on the exact same vectors as `src/main.rt`.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

extern void gaudium_asm_probe_add_delta(uint32_t *ptr, size_t len, uint32_t delta);

static void print_case(const char *label, const uint32_t *data, size_t len) {
    printf("%s:", label);
    for (size_t i = 0; i < len; ++i) {
        printf(" %u", data[i]);
    }
    printf("\n");
}

int main(void) {
    uint32_t empty_sentinel = 0;
    gaudium_asm_probe_add_delta(&empty_sentinel, 0, 99u);
    print_case("empty", &empty_sentinel, 0);

    uint32_t tail[3] = {10u, 20u, 4294967290u};
    gaudium_asm_probe_add_delta(tail, 3, 15u);
    print_case("tail3", tail, 3);

    uint32_t exact[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    gaudium_asm_probe_add_delta(exact, 8, 100u);
    print_case("exact8", exact, 8);

    uint32_t mixed[19] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
        8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u,
        4294967295u, 4294967280u, 42u,
    };
    gaudium_asm_probe_add_delta(mixed, 19, 17u);
    print_case("mixed19", mixed, 19);
    return 0;
}
