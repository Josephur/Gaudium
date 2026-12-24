// Eight tokens, each the first word of its own tensor, in one row (Direct engines): the anchor and the
// drafts of a block of eight as the ids of the pass that checks them.   index space {1}.
#define PUT(i_, t_) { c[0] = 0; const int _v = s_i32_ld_g(gen_addr(c, t_)); c[0] = (i_); s_i32_st_g(gen_addr(c, out), _v); }
void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6, tensor t7, tensor out)
{
    int5 c = {0, 0, 0, 0, 0};
    PUT(0, t0) PUT(1, t1) PUT(2, t2) PUT(3, t3) PUT(4, t4) PUT(5, t5) PUT(6, t6) PUT(7, t7)
}
