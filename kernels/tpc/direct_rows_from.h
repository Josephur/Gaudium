// The routes of a row for the programs that group the rows of a step by expert.
// -DDIRECT_ROWS_FROM: row t takes those of row from[1, t] - 1, so that a row whose result nobody
// reads follows one that is read, and opens no expert of its own. Zero, or any value past the
// step, is t itself.
#if defined(DIRECT_ROWS_FROM)
// TODO(rusty-bends-overhaul): every row takes the routes of one row of the step.
__local__ int FROM[64];
#define READ_FROM(T)                                                              \
    for (int t = 0; t < (T); ++t) {                                               \
        const int f = s_i32_ld_g(gen_addr(((int5){1, t, 0, 0, 0}), from)) - 1;    \
        FROM[t] = (f >= 0 && f < (T)) ? f : t;                                    \
    }
#define ROUTE(k, t) s_i32_ld_g(gen_addr(((int5){k, FROM[t], 0, 0, 0}), rid))
#else
#define READ_FROM(T)
#define ROUTE(k, t) s_i32_ld_g(gen_addr(((int5){k, t, 0, 0, 0}), rid))
#endif
