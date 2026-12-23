// Concatenate five target residual streams of TAP_W channels into the drafter input.
// TODO(rusty-bends-overhaul): each of TAP_W/128 channel groups owns the same 128
// positions in every row and the five destination intervals are disjoint.
#ifndef TAP_W
#define TAP_W 5120
#endif
void main(tensor x0,tensor x1,tensor x2,tensor x3,tensor x4,tensor y)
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
            v_bf16_st_tnsr(((int5){c,r,0,0,0}),y,a0);
            v_bf16_st_tnsr(((int5){c+TAP_W,r,0,0,0}),y,a1);
            v_bf16_st_tnsr(((int5){c+2*TAP_W,r,0,0,0}),y,a2);
            v_bf16_st_tnsr(((int5){c+3*TAP_W,r,0,0,0}),y,a3);
            v_bf16_st_tnsr(((int5){c+4*TAP_W,r,0,0,0}),y,a4);
        }
    }
}
