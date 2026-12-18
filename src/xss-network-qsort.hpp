#ifndef XSS_NETWORK_QSORT
#define XSS_NETWORK_QSORT

#include "xss-optimal-networks.hpp"

template <typename vtype,
          typename comparator,
          int numVecs,
          typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_FINLINE void bitonic_sort_n_vec(reg_t *regs)
{
    if constexpr (numVecs == 1) {
        UNUSED(regs);
        return;
    }
    else if constexpr (numVecs == 2) {
        comparator::COEX(regs[0], regs[1]);
    }
    else if constexpr (numVecs == 4) {
        optimal_sort_4<vtype, comparator>(regs);
    }
    else if constexpr (numVecs == 8) {
        optimal_sort_8<vtype, comparator>(regs);
    }
    else if constexpr (numVecs == 16) {
        optimal_sort_16<vtype, comparator>(regs);
    }
    else if constexpr (numVecs == 32) {
        optimal_sort_32<vtype, comparator>(regs);
    }
    else {
        static_assert(numVecs == -1, "should not reach here");
    }
}

/*
 * Swizzle ops explained:
 * swap_n<scale>: swap neighbouring blocks of size <scale/2> within block of size <scale>
 * reg i        = [7,6,5,4,3,2,1,0]
 * swap_n<2>:   = [[6,7],[4,5],[2,3],[0,1]]
 * swap_n<4>:   = [[5,4,7,6],[1,0,3,2]]
 * swap_n<8>:   = [[3,2,1,0,7,6,5,4]]
 * reverse_n<scale>: reverse elements within block of size <scale>
 * reg i        = [7,6,5,4,3,2,1,0]
 * rev_n<2>:    = [[6,7],[4,5],[2,3],[0,1]]
 * rev_n<4>:    = [[4,5,6,7],[0,1,2,3]]
 * rev_n<8>:    = [[0,1,2,3,4,5,6,7]]
 * merge_n<scale>: merge blocks of <scale/2> elements from two regs
 * reg b,a      = [a,a,a,a,a,a,a,a], [b,b,b,b,b,b,b,b]
 * merge_n<2>   = [a,b,a,b,a,b,a,b]
 * merge_n<4>   = [a,a,b,b,a,a,b,b]
 * merge_n<8>   = [a,a,a,a,b,b,b,b]
 */

constexpr uint64_t standard_hi_mask(int numlanes, int scale)
{
    int half = scale / 2;
    uint64_t mask = 0;
    for (int i = 0; i < numlanes; i++) {
        if ((i % scale) >= half) { mask |= (1ull << i); }
    }
    return mask;
}

constexpr uint64_t alternating_hi_mask(int numlanes, int numPer, int scale)
{
    int half = scale / 2;
    uint64_t mask = 0;
    for (int i = 0; i < numlanes; i++) {
        int outer_block = i / numPer;
        bool in_upper_half = ((i % scale) >= half);
        bool is_desc_block = ((outer_block & 1) != 0);
        if (in_upper_half != is_desc_block) { mask |= (1ull << i); }
    }
    return mask;
}

template <typename vtype,
          typename comparator,
          int numVecs,
          int scale,
          bool first = true>
X86_SIMD_SORT_FINLINE void internal_merge_n_vec(typename vtype::reg_t *reg)
{
    using reg_t = typename vtype::reg_t;
    using swizzle = typename vtype::swizzle_ops;
    if constexpr (scale <= 1) {
        UNUSED(reg);
        return;
    }
    else {
        constexpr uint64_t hi_mask = standard_hi_mask(vtype::numlanes, scale);
        if constexpr (first) {
            // Use reverse then merge
            X86_SIMD_SORT_UNROLL_LOOP(64)
            for (int i = 0; i < numVecs; i++) {
                reg_t &v = reg[i];
                reg_t rev = swizzle::template reverse_n<vtype, scale>(v);
                // Mirrored pairs are compared in both lane orders before merging.
                v = comparator::template cmp_merge_internal<hi_mask>(rev, v);
            }
        }
        else {
            // Use swap then merge
            X86_SIMD_SORT_UNROLL_LOOP(64)
            for (int i = 0; i < numVecs; i++) {
                reg_t &v = reg[i];
                reg_t swap = swizzle::template swap_n<vtype, scale>(v);
                v = comparator::template cmp_merge_internal<hi_mask>(swap, v);
            }
        }
        internal_merge_n_vec<vtype, comparator, numVecs, scale / 2, false>(reg);
    }
}

template <typename vtype,
          typename comparator,
          int numVecs,
          int numPer,
          int scale>
X86_SIMD_SORT_FINLINE void internal_merge_n_vec_alt(typename vtype::reg_t *reg)
{
    using reg_t = typename vtype::reg_t;
    using swizzle = typename vtype::swizzle_ops;
    if constexpr (scale <= 1) {
        UNUSED(reg);
        return;
    }
    else {
        constexpr uint64_t hi_mask
                = alternating_hi_mask(vtype::numlanes, numPer, scale);
        X86_SIMD_SORT_UNROLL_LOOP(64)
        for (int i = 0; i < numVecs; i++) {
            reg_t &v = reg[i];
            reg_t swap = swizzle::template swap_n<vtype, scale>(v);
            v = comparator::template cmp_merge_internal<hi_mask>(swap, v);
        }
        internal_merge_n_vec_alt<vtype, comparator, numVecs, numPer, scale / 2>(
                reg);
    }
}

template <typename vtype,
          typename comparator,
          int numVecs,
          int scale,
          bool use_alt = false,
          typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_FINLINE void merge_substep_n_vec(reg_t *regs)
{
    using swizzle = typename vtype::swizzle_ops;
    if constexpr (numVecs <= 1) {
        UNUSED(regs);
        return;
    }

    // Reverse (or swap when alternating blocks are already bitonic) upper half
    X86_SIMD_SORT_UNROLL_LOOP(64)
    for (int i = numVecs / 2; i < numVecs; i++) {
        if constexpr (use_alt) {
            regs[i] = swizzle::template swap_n<vtype, scale>(regs[i]);
        }
        else {
            regs[i] = swizzle::template reverse_n<vtype, scale>(regs[i]);
        }
    }
    // Do compare exchanges
    X86_SIMD_SORT_UNROLL_LOOP(64)
    for (int i = 0; i < numVecs / 2; i++) {
        comparator::COEX(regs[i], regs[numVecs - 1 - i]);
    }

    merge_substep_n_vec<vtype, comparator, numVecs / 2, scale, use_alt>(regs);
    merge_substep_n_vec<vtype, comparator, numVecs / 2, scale, use_alt>(
            regs + numVecs / 2);
}

template <typename vtype,
          typename comparator,
          int numVecs,
          int scale,
          bool use_alt = false,
          typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_FINLINE void merge_step_n_vec(reg_t *regs)
{
    // Do cross vector merges
    merge_substep_n_vec<vtype, comparator, numVecs, scale, use_alt>(regs);

    // Do internal vector merges
    if constexpr (use_alt) {
        internal_merge_n_vec_alt<vtype, comparator, numVecs, scale, scale>(
                regs);
    }
    else {
        internal_merge_n_vec<vtype, comparator, numVecs, scale>(regs);
    }
}

template <typename vtype,
          typename comparator,
          int numVecs,
          int numPer = 2,
          bool use_alt = false,
          typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_FINLINE void merge_n_vec(reg_t *regs)
{
    if constexpr (numPer > vtype::numlanes) {
        UNUSED(regs);
        return;
    }
    else {
        merge_step_n_vec<vtype, comparator, numVecs, numPer, use_alt>(regs);
        merge_n_vec<vtype, comparator, numVecs, numPer * 2, use_alt>(regs);
    }
}

template <typename vtype,
          typename comparator,
          int numVecs,
          typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_FINLINE void sort_vectors(reg_t *vecs)
{
    /* Run the initial sorting network to sort the columns of the [numVecs x
     * num_lanes] matrix
     */
    bitonic_sort_n_vec<vtype, comparator, numVecs>(vecs);

    // For 16-bit integer/emulated-fp16 AVX-512 (32 lanes), alternating-direction
    // merges replace vpermw reversals (2 Port-5 uops + constant loads) with
    // 0-constant vprold/vpshufd/vshufi64x2 swaps. Keep 4-mask for 32/64-bit,
    // native _Float16 (higher vminph/vmaxph latency, small threshold=128), and
    // single-vector 16-bit to avoid opmask setup overhead.
    constexpr bool is_fp = xss::fp::is_floating_point_v<typename vtype::type_t>;
    constexpr bool use_alt = (vtype::numlanes == 32 && numVecs >= 2 && !is_fp);

    // Merge the vectors using bitonic merging networks
    merge_n_vec<vtype, comparator, numVecs, 2, use_alt>(vecs);
}

template <typename vtype,
          typename comparator,
          int numVecs,
          typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_INLINE void sort_n_vec(typename vtype::type_t *arr, int N)
{
    static_assert(numVecs > 0, "numVecs should be > 0");
    if constexpr (numVecs > 1) {
        if (N * 2 <= numVecs * vtype::numlanes) {
            sort_n_vec<vtype, comparator, numVecs / 2>(arr, N);
            return;
        }
    }

    reg_t vecs[numVecs];

    // Generate masks for loading and storing
    typename vtype::opmask_t ioMasks[numVecs - numVecs / 2];
    X86_SIMD_SORT_UNROLL_LOOP(64)
    for (int i = numVecs / 2, j = 0; i < numVecs; i++, j++) {
        uint64_t num_to_read
                = std::min((uint64_t)std::max(0, N - i * vtype::numlanes),
                           (uint64_t)vtype::numlanes);
        ioMasks[j] = vtype::get_partial_loadmask(num_to_read);
    }

    // Unmasked part of the load
    X86_SIMD_SORT_UNROLL_LOOP(64)
    for (int i = 0; i < numVecs / 2; i++) {
        vecs[i] = vtype::loadu(arr + i * vtype::numlanes);
    }
    // Masked part of the load
    X86_SIMD_SORT_UNROLL_LOOP(64)
    for (int i = numVecs / 2, j = 0; i < numVecs; i++, j++) {
        vecs[i] = vtype::mask_loadu(comparator::rightmostPossibleVec(),
                                    ioMasks[j],
                                    arr + i * vtype::numlanes);
    }

    sort_vectors<vtype, comparator, numVecs>(vecs);

    // Unmasked part of the store
    X86_SIMD_SORT_UNROLL_LOOP(64)
    for (int i = 0; i < numVecs / 2; i++) {
        vtype::storeu(arr + i * vtype::numlanes, vecs[i]);
    }
    // Masked part of the store
    X86_SIMD_SORT_UNROLL_LOOP(64)
    for (int i = numVecs / 2, j = 0; i < numVecs; i++, j++) {
        vtype::mask_storeu(arr + i * vtype::numlanes, ioMasks[j], vecs[i]);
    }
}

template <typename vtype, typename comparator, int maxN>
X86_SIMD_SORT_INLINE void sort_n(typename vtype::type_t *arr, int N)
{
    constexpr int numVecs = maxN / vtype::numlanes;
    constexpr bool isMultiple = (maxN == (vtype::numlanes * numVecs));
    constexpr bool powerOfTwo = (numVecs != 0 && !(numVecs & (numVecs - 1)));
    static_assert(powerOfTwo == true && isMultiple == true,
                  "maxN must be vtype::numlanes times a power of 2");

    sort_n_vec<vtype, comparator, numVecs>(arr, N);
}
#endif
