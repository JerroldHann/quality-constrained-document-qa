// One warp handles a KV head and shares restored K and V across its Q heads.
// Row descriptors contain offsets to 16-byte-aligned raw or range records.
using u8 = unsigned char;
using u16 = unsigned short;
using u64 = unsigned long long;

__device__ u16 word(const u8* payload, u64 desc, int d) {
    const u8* base = payload + static_cast<unsigned int>(desc);
    int bits = (desc >> 40) & 255;
    if (bits == 8) return reinterpret_cast<const u16*>(base)[d];
    // Packed plane is a whole number of 32-bit words. Load the next word
    // only when a code crosses the current word boundary.
    const unsigned int* codes = reinterpret_cast<const unsigned int*>(base + 128);
    int bit = d * bits;
    int offset = bit & 31;
    unsigned int code = codes[bit >> 5] >> offset;
    if (offset + bits > 32) code |= codes[(bit >> 5) + 1] << (32 - offset);
    int exp = ((desc >> 32) & 255) + (code & ((1u << bits) - 1));
    int sf = base[d];
    return (exp << 7) | (sf & 127) | ((sf & 128) << 8);
}

extern "C" __global__ void restore(const u8* payload, const u64* desc, u16* out, int rows) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < rows * 128) out[index] = word(payload, desc[index >> 7], index & 127);
}

extern "C" __global__ void measure_pages(const u64* raw_pages, int* sizes, int* formats,
                                         int pages, int rows_per_page) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x) >> 5;
    if (row >= pages*rows_per_page) return;
    int lane = threadIdx.x & 31;
    auto* input = reinterpret_cast<const u16*>(raw_pages[row/rows_per_page]) + (row%rows_per_page)*128;
    int low = 255, high = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int exp = (input[lane*4+i] >> 7) & 255;
        low = min(low,exp); high = max(high,exp);
    }
    for (int shift = 16; shift > 0; shift >>= 1) {
        low = min(low,__shfl_xor_sync(0xffffffff,low,shift));
        high = max(high,__shfl_xor_sync(0xffffffff,high,shift));
    }
    if (lane == 0) {
        int span = high-low;
        int bits = span <= 3 ? 2 : span <= 7 ? 3 : span <= 15 ? 4 : 8;
        formats[row] = (bits<<8) | low;
        sizes[row] = 128+16*bits;
    }
}

extern "C" __global__ void pack_pages(const u64* raw_pages, const int* ends, const int* formats,
                                      const u64* destinations, int* errors, int pages, int rows_per_page) {
    int row = (blockIdx.x*blockDim.x+threadIdx.x) >> 5;
    if (row >= pages*rows_per_page) return;
    int page = row/rows_per_page, local = row%rows_per_page, lane = threadIdx.x & 31;
    auto* target = reinterpret_cast<u64*>(destinations[page]);
    if (!target) return;
    auto* payload = reinterpret_cast<u8*>(target+rows_per_page);
    int offset = local ? ends[row-1] : 0;
    int fmt = formats[row], bits = fmt >> 8, low = fmt & 255;
    u64 desc = static_cast<unsigned int>(offset) | (static_cast<u64>(fmt)<<32);
    if (lane == 0) target[local] = desc;
    const auto* input = reinterpret_cast<const u16*>(raw_pages[page]) + local*128;
    u8* output = payload+offset;
    if (bits == 8) {
        reinterpret_cast<u64*>(output)[lane] = reinterpret_cast<const u64*>(input)[lane];
    } else {
        unsigned int sf = 0, codes = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int value = input[lane*4+i];
            sf |= ((value & 127) | ((value>>8)&128)) << (i*8);
            codes |= (((value>>7)&255)-low) << (bits*i);
        }
        reinterpret_cast<unsigned int*>(output)[lane] = sf;
        if (bits == 2) output[128+lane] = codes;
        if (bits == 4) reinterpret_cast<u16*>(output+128)[lane] = codes;
        if (bits == 3) {
            int first = (lane*32/12)%32, shift = lane*32%12;
            u64 c0 = __shfl_sync(0xffffffff,codes,first);
            u64 c1 = __shfl_sync(0xffffffff,codes,(first+1)%32);
            u64 c2 = __shfl_sync(0xffffffff,codes,(first+2)%32);
            u64 c3 = __shfl_sync(0xffffffff,codes,(first+3)%32);
            if (lane < 12) reinterpret_cast<unsigned int*>(output+128)[lane] = (c0 | c1<<12 | c2<<24 | c3<<36) >> shift;
        }
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane*4+i;
        if (word(payload,desc,d) != input[d]) atomicAdd(errors,1);
    }
}

__device__ float as_float(u16 bits) { return __uint_as_float(static_cast<unsigned int>(bits) << 16); }

__device__ void load4(const u8* payload, u64 desc, int lane, float* dst) {
    const u8* row = payload + static_cast<unsigned int>(desc);
    int bits = (desc >> 40) & 255;
    if (bits == 8) {
        u64 raw = reinterpret_cast<const u64*>(row)[lane];
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = as_float(raw >> (16*i));
        return;
    }
    unsigned int sf = reinterpret_cast<const unsigned int*>(row)[lane];
    int count = 4*bits;
    int start = lane*count;
    int shift = start & 31;
    const unsigned int* plane = reinterpret_cast<const unsigned int*>(row+128);
    unsigned int exponents = plane[start >> 5] >> shift;
    if (shift+count > 32) exponents |= plane[(start >> 5) + 1] << (32-shift);
    int base_exp = (desc >> 32) & 255;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int byte = (sf >> (8*i)) & 255;
        int exp = base_exp + ((exponents >> (i*bits)) & ((1u << bits)-1));
        dst[i] = as_float((exp << 7) | (byte & 127) | ((byte & 128) << 8));
    }
}

template<int REUSE, bool VECTOR, bool PAGED = false>
__device__ void consume(const u8* payload, const u64* desc, const u16* q,
                        float* partial, float* moments, int tokens, int heads, int group, float scale) {
    int lane = threadIdx.x;
    int series = blockIdx.x;
    int q_first = series * REUSE;
    int head = q_first / group;
    int chunk = blockIdx.y;
    float query[REUSE][4], acc[REUSE][4] = {};
    float high[REUSE], mass[REUSE] = {};
    #pragma unroll
    for (int g = 0; g < REUSE; ++g) {
        high[g] = -__int_as_float(0x7f800000);
        #pragma unroll
        for (int i = 0; i < 4; ++i) query[g][i] = as_float(q[(q_first + g) * 128 + lane * 4 + i]);
    }
    for (int t = chunk * 32; t < min(tokens, (chunk + 1) * 32); ++t) {
        int krow = t * heads + head;
        int vrow = (tokens+t) * heads + head;
        const u8* page_payload = payload;
        const u64* page_desc = desc;
        if constexpr (PAGED) {
            int page = t >> 4;
            page_payload = reinterpret_cast<const u8*>(reinterpret_cast<const u64*>(payload)[page]);
            page_desc = reinterpret_cast<const u64*>(desc[page]);
            krow = (t & 15)*heads + head;
            vrow = krow+16*heads;
        }
        u64 kd = page_desc ? page_desc[krow] : ((8ull << 40) | (krow*256));
        u64 vd = page_desc ? page_desc[vrow] : ((8ull << 40) | (vrow*256));
        float k[4], v[4];
        if constexpr (VECTOR) {
            load4(page_payload, kd, lane, k);
            load4(page_payload, vd, lane, v);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[i] = as_float(word(payload, kd, lane * 4 + i));
                v[i] = as_float(word(payload, vd, lane * 4 + i));
            }
        }
        #pragma unroll
        for (int g = 0; g < REUSE; ++g) {
            float score = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) score = fmaf(query[g][i], k[i], score);
            for (int delta = 16; delta > 0; delta >>= 1)
                score += __shfl_xor_sync(0xffffffff, score, delta);
            score = __shfl_sync(0xffffffff, score, 0) * scale;
            float maximum = fmaxf(high[g], score);
            float previous = expf(high[g] - maximum), current = expf(score - maximum);
            mass[g] = fmaf(mass[g], previous, current);
            high[g] = maximum;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i] = fmaf(v[i], current, acc[g][i] * previous);
        }
    }
    #pragma unroll
    for (int g = 0; g < REUSE; ++g) {
        int dest = chunk * heads * group + q_first + g;
        if (lane == 0) { moments[2 * dest] = high[g]; moments[2 * dest + 1] = mass[g]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) partial[128 * dest + lane * 4 + i] = acc[g][i];
    }
}

#define ENTRY(NAME, N, V) \
extern "C" __global__ void NAME(const u8* p, const u64* d, const u16* q, float* a, float* m, \
                                int t, int h, int g, float s) { consume<N, V>(p, d, q, a, m, t, h, g, s); }
ENTRY(attend1, 1, false)
ENTRY(attend2, 2, false)
ENTRY(attend2_vector, 2, true)

extern "C" __global__ void attend_paged(const u8* p, const u64* d, const u16* q, float* a, float* m,
                                         int t, int h, int g, float s) {
    consume<2, true, true>(p, d, q, a, m, t, h, g, s);
}

extern "C" __global__ void merge(const float* partial, const float* moments,
                                 float* out, int count, int queries) {
    int q = blockIdx.x, d = threadIdx.x;
    float high = -__int_as_float(0x7f800000);
    for (int chunk = 0; chunk < count; ++chunk) high = fmaxf(high, moments[2*(chunk*queries+q)]);
    float sum = 0, mass = 0;
    for (int chunk = 0; chunk < count; ++chunk) {
        int offset = chunk*queries+q;
        float adjust = expf(moments[2*offset] - high);
        sum = fmaf(partial[offset*128+d], adjust, sum);
        mass = fmaf(moments[2*offset+1], adjust, mass);
    }
    out[q*128+d] = sum / mass;
}
