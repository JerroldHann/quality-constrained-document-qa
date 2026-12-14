// Same BF16 row format and consumer as the sealed reference experiment.
constexpr int ROWS = 256;
constexpr int PAGE_BYTES = ROWS * 256;
constexpr int DESCRIPTORS = ROWS * sizeof(u64);

extern "C" __global__ void stage_kv(const u16* k, const u16* v, u64* raw,
     int count, int source, int destination, int kh, int kt, int vh, int vt) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (row >= 16*count) return;
    int lane = threadIdx.x%32, token = row/16, head = row%8, kv = (row%16)/8;
    int t = destination+token;
    int target = (t/16)*ROWS+(kv*16+t%16)*8+head;
    const u16* input = kv ? v+head*vh+(source+token)*vt : k+head*kh+(source+token)*kt;
    raw[target*32+lane] = reinterpret_cast<const u64*>(input)[lane];
}

extern "C" __global__ void bind_raw(const u8* raw, u64* payload, u64* descriptor, int count, int stride) {
    int page = blockIdx.x*blockDim.x+threadIdx.x;
    if (page >= count) return;
    payload[page*stride] = reinterpret_cast<u64>(raw+page*PAGE_BYTES);
    descriptor[page*stride] = 0;
}

extern "C" __global__ void measure_linear(const u16* raw, int* sizes, int* formats, int pages) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (row >= pages*ROWS) return;
    int lane = threadIdx.x%32;
    auto* input = raw+row*128+lane*4;
    u64 words = *reinterpret_cast<const u64*>(input);
    int low = 255, high = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e = (words >> (16*i+7)) & 255;
        low = min(low,e); high = max(high,e);
    }
    for (int s = 16; s > 0; s /= 2) {
        low = min(low,__shfl_xor_sync(0xffffffff,low,s));
        high = max(high,__shfl_xor_sync(0xffffffff,high,s));
    }
    if (lane == 0) {
        int span = high-low;
        int bits = span<=3 ? 2 : span<=7 ? 3 : span<=15 ? 4 : 8;
        sizes[row] = 128+16*bits;
        formats[row] = (bits<<8)|low;
    }
}

extern "C" __global__ void plan_linear(const int* sizes, int* ends, int* page_sizes) {
    __shared__ int totals[8];
    int local = threadIdx.x, lane = local%32, warp = local/32;
    int row = blockIdx.x*ROWS+local, sum = sizes[row];
    for (int d = 1; d < 32; d *= 2) {
        int x = __shfl_up_sync(0xffffffff,sum,d);
        if (lane >= d) sum += x;
    }
    if (lane == 31) totals[warp] = sum;
    __syncthreads();
    for (int w = 0; w < warp; ++w) sum += totals[w];
    ends[row] = sum;
    if (local == ROWS-1) page_sizes[blockIdx.x] = min(PAGE_BYTES,sum+DESCRIPTORS);
}

template<bool Audit>
__device__ void pack_linear(const u16* raw, const int* ends, const int* formats, const int* page_ends,
     u8* output, u64* payload_table, u64* descriptor_table, int table_stride, int pages, int capacity,
     int* errors) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (row >= pages*ROWS) return;
    int page = row/ROWS, local = row%ROWS, lane = threadIdx.x%32;
    int start = page ? page_ends[page-1] : 0, end = page_ends[page];
    bool raw_page = end-start == PAGE_BYTES;
    int offset = raw_page ? local*256 : (local ? ends[row-1] : 0);
    int fmt = raw_page ? (8<<8) : formats[row], bits = fmt>>8, low = fmt&255;
    int header = raw_page ? 0 : DESCRIPTORS;
    int size = 128+16*bits;
    if (start < 0 || end > capacity || offset < 0 || header+offset+size > end-start) asm("trap;");
    auto* base = output+start;
    auto* target = base+header+offset;
    u64 desc = static_cast<unsigned int>(offset)|(static_cast<u64>(fmt)<<32);
    const auto* input = raw+row*128;
    if (!raw_page && lane == 0) reinterpret_cast<u64*>(base)[local] = desc;
    if (bits == 8) {
        reinterpret_cast<u64*>(target)[lane] = reinterpret_cast<const u64*>(input)[lane];
    } else {
        unsigned int sf = 0, codes = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int value = input[lane*4+i];
            sf |= ((value&127)|((value>>8)&128))<<(8*i);
            codes |= (((value>>7)&255)-low)<<(bits*i);
        }
        reinterpret_cast<unsigned int*>(target)[lane] = sf;
        if (bits == 2) target[128+lane] = codes;
        if (bits == 4) reinterpret_cast<u16*>(target+128)[lane] = codes;
        if (bits == 3) {
            int first = (lane*32/12)%32, shift = lane*32%12;
            u64 a = __shfl_sync(0xffffffff,codes,first);
            u64 b = __shfl_sync(0xffffffff,codes,(first+1)%32);
            u64 c = __shfl_sync(0xffffffff,codes,(first+2)%32);
            u64 d = __shfl_sync(0xffffffff,codes,(first+3)%32);
            if (lane < 12) reinterpret_cast<unsigned int*>(target+128)[lane] = (a|b<<12|c<<24|d<<36)>>shift;
        }
    }
    if constexpr (Audit) {
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane*4+i;
            if (word(base+header,desc,d) != input[d]) atomicAdd(errors,1);
        }
    }
    // Consumers may read the new table only after this entire launch finishes.
    if (local == 0 && lane == 0) {
        payload_table[page*table_stride] = reinterpret_cast<u64>(base+header);
        descriptor_table[page*table_stride] = raw_page ? 0 : reinterpret_cast<u64>(base);
    }
}

#define PACK(NAME, AUDIT) \
extern "C" __global__ void NAME(const u16* r, const int* e, const int* f, const int* p, u8* b, \
                             u64* pt, u64* dt, int s, int n, int c, int* error) { \
    pack_linear<AUDIT>(r,e,f,p,b,pt,dt,s,n,c,error); \
}
PACK(pack_cohort,false)
PACK(audit_cohort,true)
