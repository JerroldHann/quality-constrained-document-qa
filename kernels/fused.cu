// BF16 K/V [1,8,t,128]. One warp gathers, stages and measures a row.
extern "C" __global__ void stage_measure(const u16* k,const u16* v,u64* raw,
 int* sizes,int* formats,int count,int kh,int kt,int vh,int vt) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=16*count)return;
    int lane=threadIdx.x%32, token=row/16, h=row%8, kv=(row%16)/8;
    int dst=(token/16)*ROWS+(kv*16+token%16)*8+h;
    const u16* input=kv?v+h*vh+token*vt:k+h*kh+token*kt;
    u64 x=reinterpret_cast<const u64*>(input)[lane];
    raw[dst*32+lane]=x;
    int lo=255,hi=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        int e=(x>>(16*i+7))&255;
        lo=min(lo,e); hi=max(hi,e);
    }
    for(int d=16;d;d/=2){
        lo=min(lo,__shfl_xor_sync(0xffffffff,lo,d));
        hi=max(hi,__shfl_xor_sync(0xffffffff,hi,d));
    }
    if(lane==0){
        int span=hi-lo;
        int bits=span<=3?2:span<=7?3:span<=15?4:8;
        sizes[dst]=128+16*bits;
        formats[dst]=(bits<<8)|lo;
    }
}
// Exactly one CTA, inclusive page lengths and one cumulative cursor per layer.
extern "C" __global__ void page_cursor(const int* sizes,int* ends,int n,int* off) {
    __shared__ int totals[8];
    int i=threadIdx.x,w=i/32,lane=i%32,carry=0;
    for(int base=0;base<n;base+=256){
        int j=base+i;
        int s=j<n?sizes[j]:0;
        for(int d=1;d<32;d*=2){
            int a=__shfl_up_sync(0xffffffff,s,d);
            if(lane>=d)s+=a;
        }
        if(lane==31)totals[w]=s;
        __syncthreads();
        int prefix=0;
        #pragma unroll
        for(int k=0;k<8;k++){
            int t=totals[k];
            if(k<w)s+=t;
            prefix+=t;
        }
        if(j<n)ends[j]=carry+s;
        carry+=prefix;
        __syncthreads();
    }
    if(!i)off[1]=off[0]+carry;
}
extern "C" __global__ void guarded_pack(const u16* r,const int* e,const int* f,
 const int* p,u8* b,u64* pt,u64* dt,int n,int cap,int* errors,const int* cursor){
    int off=cursor[0];
    if(off<0||off>cap||p[n-1]>cap-off){
        if(!blockIdx.x && !threadIdx.x)atomicAdd(errors+1,1);
        return;
    }
    pack_linear<true>(r,e,f,p,b+off,pt,dt,1,n,cap-off,errors);
}
