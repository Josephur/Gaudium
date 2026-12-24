// Concatenate the target's residual streams of TAP_W channels, five or (-DTAPS8) eight, into the drafter input.
// TODO(rusty-bends-overhaul): each of TAP_W/128 channel groups owns the same 128
// positions in every row and the destination intervals of the streams are disjoint.
#ifndef TAP_W
#define TAP_W 5120
#endif
#ifdef TAPS8
void main(tensor x0,tensor x1,tensor x2,tensor x3,tensor x4,tensor x5,tensor x6,tensor x7,tensor y)
#else
void main(tensor x0,tensor x1,tensor x2,tensor x3,tensor x4,tensor y)
#endif
{
    const int5 lo=get_index_space_offset(),size=get_index_space_size();
    const int rows=get_dim_size(x0,1);
    for(int b=lo[0];b<lo[0]+size[0];++b){
        const int c=128*b;
        for(int r=0;r<rows;++r){
            const int5 src={c,r,0,0,0};
            const bfloat128 a0=v_bf16_ld_tnsr_b(src,x0);
            const bfloat128 a1=v_bf16_ld_tnsr_b(src,x1);
            const bfloat128 a2=v_bf16_ld_tnsr_b(src,x2);
            const bfloat128 a3=v_bf16_ld_tnsr_b(src,x3);
            const bfloat128 a4=v_bf16_ld_tnsr_b(src,x4);
#ifdef TAPS8
            const bfloat128 a5=v_bf16_ld_tnsr_b(src,x5);
            const bfloat128 a6=v_bf16_ld_tnsr_b(src,x6);
            const bfloat128 a7=v_bf16_ld_tnsr_b(src,x7);
#endif
            v_bf16_st_tnsr(((int5){c,r,0,0,0}),y,a0);
            v_bf16_st_tnsr(((int5){c+TAP_W,r,0,0,0}),y,a1);
            v_bf16_st_tnsr(((int5){c+2*TAP_W,r,0,0,0}),y,a2);
            v_bf16_st_tnsr(((int5){c+3*TAP_W,r,0,0,0}),y,a3);
            v_bf16_st_tnsr(((int5){c+4*TAP_W,r,0,0,0}),y,a4);
#ifdef TAPS8
            v_bf16_st_tnsr(((int5){c+5*TAP_W,r,0,0,0}),y,a5);
            v_bf16_st_tnsr(((int5){c+6*TAP_W,r,0,0,0}),y,a6);
            v_bf16_st_tnsr(((int5){c+7*TAP_W,r,0,0,0}),y,a7);
#endif
        }
    }
}
