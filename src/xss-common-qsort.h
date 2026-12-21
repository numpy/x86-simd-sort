/*******************************************************************
 * Copyright (C) 2022 Intel Corporation
 * Copyright (C) 2021 Serge Sans Paille
 * SPDX-License-Identifier: BSD-3-Clause
 * Authors: Raghuveer Devulapalli <raghuveer.devulapalli@intel.com>
 *          Serge Sans Paille <serge.guelton@telecom-bretagne.eu>
 *          Liu Zhuan <zhuan.liu@intel.com>
 *          Tang Xi <xi.tang@intel.com>
 * ****************************************************************/

#ifndef XSS_COMMON_QSORT
#define XSS_COMMON_QSORT

/*
 * Quicksort using AVX-512. The ideas and code are based on these two research
 * papers [1] and [2]. On a high level, the idea is to vectorize quicksort
 * partitioning using AVX-512 compressstore instructions. If the array size is
 * < 128, then use Bitonic sorting network implemented on 512-bit registers.
 * The precise network definitions depend on the dtype and are defined in
 * separate files: avx512-16bit-qsort.hpp, avx512-32bit-qsort.hpp and
 * avx512-64bit-qsort.hpp. Article [4] is a good resource for bitonic sorting
 * network. The core implementations of the vectorized qsort functions
 * avx512_qsort<T>(T*, arrsize_t) are modified versions of avx2 quicksort
 * presented in the paper [2] and source code associated with that paper [3].
 *
 * [1] Fast and Robust Vectorized In-Place Sorting of Primitive Types
 *     https://drops.dagstuhl.de/opus/volltexte/2021/13775/
 *
 * [2] A Novel Hybrid Quicksort Algorithm Vectorized using AVX-512 on Intel
 * Skylake https://arxiv.org/pdf/1704.08579.pdf
 *
 * [3] https://github.com/simd-sorting/fast-and-robust: SPDX-License-Identifier: MIT
 *
 * [4] https://mitp-content-server.mit.edu/books/content/sectbyfn?collid=books_pres_0&fn=Chapter%2027.pdf&id=8030
 *
 */
#include "xss-pivot-selection.hpp"
#include "xss-network-qsort.hpp"
#include "xss-common-comparators.hpp"
#include "xss-reg-networks.hpp"

template <typename T>
bool is_a_nan(T elem)
{
    return std::isnan(elem);
}

template <>
X86_SIMD_SORT_INLINE_ONLY bool is_a_nan<uint16_t>(uint16_t elem)
{
    return ((elem & 0x7c00u) == 0x7c00u) && ((elem & 0x03ffu) != 0);
}

template <typename vtype, typename type_t>
X86_SIMD_SORT_INLINE bool array_has_nan(const type_t *arr, arrsize_t size)
{
    using opmask_t = typename vtype::opmask_t;
    using reg_t = typename vtype::reg_t;
    bool found_nan = false;
    opmask_t loadmask;
    reg_t in;
    for (arrsize_t ii = 0; ii < size; ii = ii + vtype::numlanes) {
        if (size - ii < vtype::numlanes) {
            loadmask = vtype::get_partial_loadmask(size - ii);
            in = vtype::maskz_loadu(loadmask, arr + ii);
        }
        else {
            in = vtype::loadu(arr + ii);
        }
        auto nanmask = vtype::convert_mask_to_int(
                vtype::template fpclass<0x01 | 0x80>(in));
        if (nanmask != 0x00) {
            found_nan = true;
            break;
        }
    }
    return found_nan;
}

/*
 * Sort all the NAN's to end of the array and return the index of the last elem
 * in the array which is not a nan
 */
template <typename T>
X86_SIMD_SORT_INLINE arrsize_t move_nans_to_end_of_array(T *arr, arrsize_t size)
{
    arrsize_t jj = size - 1;
    arrsize_t ii = 0;
    arrsize_t count = 0;
    while (ii < jj) {
        if (is_a_nan(arr[ii])) {
            std::swap(arr[ii], arr[jj]);
            jj -= 1;
            count++;
        }
        else {
            ii += 1;
        }
    }
    /* Haven't checked for nan when ii == jj */
    if (is_a_nan(arr[ii])) { count++; }
    return size - count - 1;
}

/*
 * Sort all the NAN's to start of the array and return the index of the first elem
 * in the array which is not a nan
 */
template <typename T>
X86_SIMD_SORT_INLINE arrsize_t move_nans_to_start_of_array(T *arr,
                                                           arrsize_t size)
{
    arrsize_t count = 0;

    for (arrsize_t i = 0; i < size; i++) {
        if (is_a_nan(arr[i])) {
            std::swap(arr[count], arr[i]);
            count++;
        }
    }

    return count;
}

template <typename vtype, typename T>
X86_SIMD_SORT_INLINE bool comparison_func(const T &a, const T &b)
{
    return a < b;
}

/*
 * COEX == Compare and Exchange two registers by swapping min and max values
 */
template <typename vtype, bool keep_lane_on_tie, typename mm_t>
X86_SIMD_SORT_INLINE void COEX(mm_t &a, mm_t &b)
{
    mm_t temp = a;
    // Floating-point min and max select their second operand on a tie.
    if constexpr (keep_lane_on_tie
                  && xss::fp::is_floating_point_v<typename vtype::type_t>) {
        a = vtype::min(b, a);
    }
    else {
        a = vtype::min(a, b);
    }
    b = vtype::max(temp, b);
}

template <typename vtype,
          typename reg_t = typename vtype::reg_t,
          typename opmask_t = typename vtype::opmask_t>
X86_SIMD_SORT_INLINE reg_t cmp_merge(reg_t in1, reg_t in2, opmask_t mask)
{
    reg_t min = vtype::min(in2, in1);
    reg_t max = vtype::max(in2, in1);
    return vtype::mask_mov(min, mask, max); // 0 -> min, 1 -> max
}

template <typename vtype, typename type_t, typename reg_t>
int avx512_double_compressstore(type_t *left_addr,
                                type_t *right_addr,
                                typename vtype::opmask_t k,
                                reg_t reg)
{
    int amount_ge_pivot = _mm_popcnt_u32((int)k);

    vtype::mask_compressstoreu(left_addr, vtype::knot_opmask(k), reg);
    vtype::mask_compressstoreu(
            right_addr + vtype::numlanes - amount_ge_pivot, k, reg);

    return amount_ge_pivot;
}

// Generic function dispatches to AVX2 or AVX512 code
template <typename vtype,
          typename comparator,
          typename type_t,
          typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_INLINE arrsize_t partition_vec(type_t *l_store,
                                             type_t *r_store,
                                             const reg_t curr_vec,
                                             const reg_t pivot_vec,
                                             reg_t &smallest_vec,
                                             reg_t &biggest_vec)
{
    typename vtype::opmask_t right_mask
            = comparator::PartitionComparator(curr_vec, pivot_vec);

    int amount_ge_pivot = vtype::double_compressstore(
            l_store, r_store, right_mask, curr_vec);

    smallest_vec = vtype::min(curr_vec, smallest_vec);
    biggest_vec = vtype::max(curr_vec, biggest_vec);

    return amount_ge_pivot;
}

/*
 * Parition an array based on the pivot and returns the index of the
 * first element that is greater than or equal to the pivot.
 */
template <typename vtype, typename comparator, typename type_t>
X86_SIMD_SORT_INLINE arrsize_t partition(type_t *arr,
                                         arrsize_t left,
                                         arrsize_t right,
                                         type_t pivot,
                                         type_t *smallest,
                                         type_t *biggest)
{
    /* make array length divisible by vtype::numlanes , shortening the array */
    for (int32_t i = (right - left) % vtype::numlanes; i > 0; --i) {
        *smallest = std::min(*smallest, arr[left], comparison_func<vtype>);
        *biggest = std::max(*biggest, arr[left], comparison_func<vtype>);
        if (!comparator::STDSortComparator(arr[left], pivot)) {
            std::swap(arr[left], arr[--right]);
        }
        else {
            ++left;
        }
    }

    if (left == right)
        return left; /* less than vtype::numlanes elements in the array */

    using reg_t = typename vtype::reg_t;
    reg_t pivot_vec = vtype::set1(pivot);
    reg_t min_vec = vtype::set1(*smallest);
    reg_t max_vec = vtype::set1(*biggest);

    if (right - left == vtype::numlanes) {
        reg_t vec = vtype::loadu(arr + left);
        arrsize_t unpartitioned = right - left - vtype::numlanes;
        arrsize_t l_store = left;

        arrsize_t amount_ge_pivot = partition_vec<vtype, comparator>(
                arr + l_store,
                arr + l_store + unpartitioned,
                vec,
                pivot_vec,
                min_vec,
                max_vec);
        l_store += (vtype::numlanes - amount_ge_pivot);
        *smallest = vtype::reducemin(min_vec);
        *biggest = vtype::reducemax(max_vec);
        return l_store;
    }

    // first and last vtype::numlanes values are partitioned at the end
    reg_t vec_left = vtype::loadu(arr + left);
    reg_t vec_right = vtype::loadu(arr + (right - vtype::numlanes));
    // store points of the vectors
    arrsize_t unpartitioned = right - left - vtype::numlanes;
    arrsize_t l_store = left;
    // indices for loading the elements
    left += vtype::numlanes;
    right -= vtype::numlanes;
    while (right - left != 0) {
        reg_t curr_vec;
        /*
         * if fewer elements are stored on the right side of the array,
         * then next elements are loaded from the right side,
         * otherwise from the left side
         */
        if ((l_store + unpartitioned + vtype::numlanes) - right
            < left - l_store) {
            right -= vtype::numlanes;
            curr_vec = vtype::loadu(arr + right);
        }
        else {
            curr_vec = vtype::loadu(arr + left);
            left += vtype::numlanes;
        }
        // partition the current vector and save it on both sides of the array
        arrsize_t amount_ge_pivot = partition_vec<vtype, comparator>(
                arr + l_store,
                arr + l_store + unpartitioned,
                curr_vec,
                pivot_vec,
                min_vec,
                max_vec);
        l_store += (vtype::numlanes - amount_ge_pivot);
        unpartitioned -= vtype::numlanes;
    }

    /* partition and save vec_left and vec_right */
    arrsize_t amount_ge_pivot
            = partition_vec<vtype, comparator>(arr + l_store,
                                               arr + l_store + unpartitioned,
                                               vec_left,
                                               pivot_vec,
                                               min_vec,
                                               max_vec);
    l_store += (vtype::numlanes - amount_ge_pivot);
    unpartitioned -= vtype::numlanes;

    amount_ge_pivot
            = partition_vec<vtype, comparator>(arr + l_store,
                                               arr + l_store + unpartitioned,
                                               vec_right,
                                               pivot_vec,
                                               min_vec,
                                               max_vec);
    l_store += (vtype::numlanes - amount_ge_pivot);
    unpartitioned -= vtype::numlanes;

    *smallest = vtype::reducemin(min_vec);
    *biggest = vtype::reducemax(max_vec);
    return l_store;
}

template <typename vtype,
          typename comparator,
          int num_unroll,
          typename type_t = typename vtype::type_t>
X86_SIMD_SORT_INLINE arrsize_t partition_unrolled(type_t *arr,
                                                  arrsize_t left,
                                                  arrsize_t right,
                                                  type_t pivot,
                                                  type_t *smallest,
                                                  type_t *biggest)
{
    if constexpr (num_unroll == 0) {
        return partition<vtype, comparator>(
                arr, left, right, pivot, smallest, biggest);
    }

    /* Use regular partition for smaller arrays */
    if (right - left < 3 * num_unroll * vtype::numlanes) {
        return partition<vtype, comparator>(
                arr, left, right, pivot, smallest, biggest);
    }

    /* make array length divisible by vtype::numlanes, shortening the array */
    for (int32_t i = ((right - left) % (vtype::numlanes)); i > 0; --i) {
        *smallest = std::min(*smallest, arr[left], comparison_func<vtype>);
        *biggest = std::max(*biggest, arr[left], comparison_func<vtype>);
        if (!comparator::STDSortComparator(arr[left], pivot)) {
            std::swap(arr[left], arr[--right]);
        }
        else {
            ++left;
        }
    }

    arrsize_t unpartitioned = right - left - vtype::numlanes;
    arrsize_t l_store = left;

    using reg_t = typename vtype::reg_t;
    reg_t pivot_vec = vtype::set1(pivot);
    reg_t min_vec = vtype::set1(*smallest);
    reg_t max_vec = vtype::set1(*biggest);

    /* Calculate and load more registers to make the rest of the array a
     * multiple of num_unroll. These registers will be partitioned at the very
     * end. */
    int vecsToPartition = ((right - left) / vtype::numlanes) % num_unroll;
    reg_t vec_align[num_unroll];
    for (int i = 0; i < vecsToPartition; i++) {
        vec_align[i] = vtype::loadu(arr + left + i * vtype::numlanes);
    }
    left += vecsToPartition * vtype::numlanes;

    /* We will now have atleast 3*num_unroll registers worth of data to
     * process. Load left and right vtype::numlanes*num_unroll values into
     * registers to make space for in-place parition. The vec_left and
     * vec_right registers are partitioned at the end */
    reg_t vec_left[num_unroll], vec_right[num_unroll];
    X86_SIMD_SORT_UNROLL_LOOP(8)
    for (int ii = 0; ii < num_unroll; ++ii) {
        vec_left[ii] = vtype::loadu(arr + left + vtype::numlanes * ii);
        vec_right[ii] = vtype::loadu(
                arr + (right - vtype::numlanes * (num_unroll - ii)));
    }
    /* indices for loading the elements */
    left += num_unroll * vtype::numlanes;
    right -= num_unroll * vtype::numlanes;
    while (right - left != 0) {
        reg_t curr_vec[num_unroll];
        /*
         * if fewer elements are stored on the right side of the array,
         * then next elements are loaded from the right side,
         * otherwise from the left side
         */
        if ((l_store + unpartitioned + vtype::numlanes) - right
            < left - l_store) {
            right -= num_unroll * vtype::numlanes;
            X86_SIMD_SORT_UNROLL_LOOP(8)
            for (int ii = 0; ii < num_unroll; ++ii) {
                curr_vec[ii] = vtype::loadu(arr + right + ii * vtype::numlanes);
                /*
                 * error: '_mm_prefetch' needs target feature mmx on clang-cl
                 */
#if !(defined(_MSC_VER) && defined(__clang__))
                _mm_prefetch((char *)(arr + right + ii * vtype::numlanes
                                      - num_unroll * vtype::numlanes),
                             _MM_HINT_T0);
#endif
            }
        }
        else {
            X86_SIMD_SORT_UNROLL_LOOP(8)
            for (int ii = 0; ii < num_unroll; ++ii) {
                curr_vec[ii] = vtype::loadu(arr + left + ii * vtype::numlanes);
                /*
                 * error: '_mm_prefetch' needs target feature mmx on clang-cl
                 */
#if !(defined(_MSC_VER) && defined(__clang__))
                _mm_prefetch((char *)(arr + left + ii * vtype::numlanes
                                      + num_unroll * vtype::numlanes),
                             _MM_HINT_T0);
#endif
            }
            left += num_unroll * vtype::numlanes;
        }
        /* partition the current vector and save it on both sides of the array
         * */
        X86_SIMD_SORT_UNROLL_LOOP(8)
        for (int ii = 0; ii < num_unroll; ++ii) {
            arrsize_t amount_ge_pivot = partition_vec<vtype, comparator>(
                    arr + l_store,
                    arr + l_store + unpartitioned,
                    curr_vec[ii],
                    pivot_vec,
                    min_vec,
                    max_vec);
            l_store += (vtype::numlanes - amount_ge_pivot);
            unpartitioned -= vtype::numlanes;
        }
    }

    /* partition and save vec_left[num_unroll] and vec_right[num_unroll] */
    X86_SIMD_SORT_UNROLL_LOOP(8)
    for (int ii = 0; ii < num_unroll; ++ii) {
        arrsize_t amount_ge_pivot = partition_vec<vtype, comparator>(
                arr + l_store,
                arr + l_store + unpartitioned,
                vec_left[ii],
                pivot_vec,
                min_vec,
                max_vec);
        l_store += (vtype::numlanes - amount_ge_pivot);
        unpartitioned -= vtype::numlanes;
    }
    X86_SIMD_SORT_UNROLL_LOOP(8)
    for (int ii = 0; ii < num_unroll; ++ii) {
        arrsize_t amount_ge_pivot = partition_vec<vtype, comparator>(
                arr + l_store,
                arr + l_store + unpartitioned,
                vec_right[ii],
                pivot_vec,
                min_vec,
                max_vec);
        l_store += (vtype::numlanes - amount_ge_pivot);
        unpartitioned -= vtype::numlanes;
    }

    /* partition and save vec_align[vecsToPartition] */
    X86_SIMD_SORT_UNROLL_LOOP(8)
    for (int ii = 0; ii < vecsToPartition; ++ii) {
        arrsize_t amount_ge_pivot = partition_vec<vtype, comparator>(
                arr + l_store,
                arr + l_store + unpartitioned,
                vec_align[ii],
                pivot_vec,
                min_vec,
                max_vec);
        l_store += (vtype::numlanes - amount_ge_pivot);
        unpartitioned -= vtype::numlanes;
    }

    *smallest = vtype::reducemin(min_vec);
    *biggest = vtype::reducemax(max_vec);
    return l_store;
}

template <typename vtype, int maxN>
void sort_n(typename vtype::type_t *arr, int N);

template <typename vtype, typename comparator, typename type_t>
static void qsort_(type_t *arr,
                   arrsize_t left,
                   arrsize_t right,
                   arrsize_t max_iters,
                   arrsize_t task_threshold)
{
    /*
     * Resort to std::sort if quicksort isnt making any progress
     */
    if (max_iters <= 0) {
        // A lambda rather than a function pointer: its type is local to this
        // function, so the std::sort instantiation is too, and builds of this
        // header for different ISAs do not share (and the linker does not
        // merge) one copy of the std::sort internals.
        XSS_STD_SORT(arr + left,
                     arr + right + 1,
                     [](const type_t &a, const type_t &b) {
                         return comparator::STDSortComparator(a, b);
                     });
        return;
    }
    /*
     * Base case: use bitonic networks to sort arrays <= vtype::network_sort_threshold
     */
    if (right + 1 - left <= vtype::network_sort_threshold) {
        sort_n<vtype, comparator, vtype::network_sort_threshold>(
                arr + left, (int32_t)(right + 1 - left));
        return;
    }

    auto pivot_result
            = get_pivot_smart<vtype, comparator, type_t>(arr, left, right);
    type_t pivot = pivot_result.pivot;

    if (pivot_result.result == pivot_result_t::Sorted) { return; }

    type_t smallest = vtype::type_max();
    type_t biggest = vtype::type_min();

    arrsize_t pivot_index = partition_unrolled<vtype,
                                               comparator,
                                               vtype::partition_unroll_factor>(
            arr, left, right + 1, pivot, &smallest, &biggest);

    if (pivot_result.result == pivot_result_t::Only2Values) { return; }

    type_t leftmostValue = comparator::leftmost(smallest, biggest);
    type_t rightmostValue = comparator::rightmost(smallest, biggest);

#ifdef XSS_COMPILE_OPENMP
    if (pivot != leftmostValue) {
        bool parallel_left = (pivot_index - left) > task_threshold;
        if (parallel_left) {
#pragma omp task
            qsort_<vtype, comparator>(
                    arr, left, pivot_index - 1, max_iters - 1, task_threshold);
        }
        else {
            qsort_<vtype, comparator>(
                    arr, left, pivot_index - 1, max_iters - 1, task_threshold);
        }
    }
    if (pivot != rightmostValue) {
        bool parallel_right = (right - pivot_index) > task_threshold;

        if (parallel_right) {
#pragma omp task
            qsort_<vtype, comparator>(
                    arr, pivot_index, right, max_iters - 1, task_threshold);
        }
        else {
            qsort_<vtype, comparator>(
                    arr, pivot_index, right, max_iters - 1, task_threshold);
        }
    }
#else
    UNUSED(task_threshold);

    if (pivot != leftmostValue)
        qsort_<vtype, comparator>(arr, left, pivot_index - 1, max_iters - 1, 0);
    if (pivot != rightmostValue)
        qsort_<vtype, comparator>(arr, pivot_index, right, max_iters - 1, 0);
#endif
}

template <typename vtype, typename comparator, int scale = vtype::numlanes>
X86_SIMD_SORT_FINLINE typename vtype::reg_t
broadcast_rightmost(typename vtype::reg_t v)
{
    if constexpr (scale <= 1) { return v; }
    else {
        typename vtype::reg_t swapped
                = vtype::swizzle_ops::template swap_n<vtype, scale>(v);
        v = comparator::rightmost_vec(v, swapped);
        return broadcast_rightmost<vtype, comparator, scale / 2>(v);
    }
}

template <typename vtype, typename comparator, int step = 0>
X86_SIMD_SORT_FINLINE void cayley_halver(typename vtype::reg_t &r0,
                                         typename vtype::reg_t &c)
{
    comparator::COEX(r0, c);
    if constexpr (step + 1 < vtype::numlanes) {
        r0 = vtype::swizzle_ops::template cayley_step<vtype, step>(r0);
        cayley_halver<vtype, comparator, step + 1>(r0, c);
    }
}

template <typename vtype, typename comparator>
X86_SIMD_SORT_FINLINE bool any_left_of(typename vtype::reg_t v,
                                       typename vtype::reg_t thresh)
{
    return !vtype::all_false(
            vtype::knot_opmask(comparator::PartitionComparator(v, thresh)));
}

template <typename vtype, typename comparator, typename type_t>
X86_SIMD_SORT_FINLINE void merge_1vec_if_hit(typename vtype::reg_t &r0,
                                             typename vtype::reg_t &thresh,
                                             typename vtype::reg_t c,
                                             type_t *dst)
{
    if (any_left_of<vtype, comparator>(c, thresh)) {
        cayley_halver<vtype, comparator>(r0, c);
        vtype::storeu(dst, c);
        thresh = broadcast_rightmost<vtype, comparator>(r0);
    }
}

template <typename vtype, typename comparator, typename type_t>
X86_SIMD_SORT_FINLINE void merge_2vec_if_hit(typename vtype::reg_t &t0,
                                             typename vtype::reg_t &t1,
                                             typename vtype::reg_t &thresh,
                                             typename vtype::reg_t c,
                                             type_t *dst)
{
    if (any_left_of<vtype, comparator>(c, thresh)) {
        cayley_halver<vtype, comparator>(t0, c);
        cayley_halver<vtype, comparator>(t1, c);
        vtype::storeu(dst, c);
        thresh = broadcast_rightmost<vtype, comparator>(t1);
    }
}

/*
 * In-place streaming selection of the leftmost L (1 vector) elements using a
 * zero-blend Cayley halver. Returns false and leaves arr as a valid
 * permutation if the hit rate indicates an adversarial distribution.
 */
template <typename vtype, typename comparator, typename type_t>
X86_SIMD_SORT_INLINE bool cayley_qselect_1vec(type_t *arr, arrsize_t n)
{
    using reg_t = typename vtype::reg_t;
    constexpr arrsize_t L = vtype::numlanes;

    reg_t r0 = vtype::loadu(arr);
    // Seed with the tail vector so reverse-sorted inputs converge immediately.
    {
        reg_t tail = vtype::loadu(arr + n - L);
        cayley_halver<vtype, comparator>(r0, tail);
        vtype::storeu(arr + n - L, tail);
    }

    reg_t thresh = broadcast_rightmost<vtype, comparator>(r0);
    const arrsize_t scan_end = n - L;
    arrsize_t i = L;
    arrsize_t post_warmup_hits = 0;
    arrsize_t batches = 0;
    constexpr arrsize_t warmup_batches = 2 * L;
    constexpr arrsize_t min_bail_hits = (3 * L) / 2;

    for (; i + 3 * L <= scan_end; i += 3 * L) {
        ++batches;
        reg_t c1 = vtype::loadu(arr + i);
        reg_t c2 = vtype::loadu(arr + i + L);
        reg_t c3 = vtype::loadu(arr + i + 2 * L);
        reg_t m = comparator::leftmost_vec(c1,
                                           comparator::leftmost_vec(c2, c3));
        if (UNLIKELY((any_left_of<vtype, comparator>(m, thresh)))) {
            merge_1vec_if_hit<vtype, comparator>(r0, thresh, c1, arr + i);
            merge_1vec_if_hit<vtype, comparator>(r0, thresh, c2, arr + i + L);
            merge_1vec_if_hit<vtype, comparator>(
                    r0, thresh, c3, arr + i + 2 * L);
            if (batches > warmup_batches) {
                ++post_warmup_hits;
                if (UNLIKELY(post_warmup_hits >= min_bail_hits
                             && post_warmup_hits * 2
                                     > (batches - warmup_batches))) {
                    vtype::storeu(arr, r0);
                    return false;
                }
            }
        }
    }
    for (; i + L <= scan_end; i += L) {
        reg_t c1 = vtype::loadu(arr + i);
        if (UNLIKELY((any_left_of<vtype, comparator>(c1, thresh)))) {
            cayley_halver<vtype, comparator>(r0, c1);
            vtype::storeu(arr + i, c1);
            thresh = broadcast_rightmost<vtype, comparator>(r0);
        }
    }
    reg_t regs[1] = {r0};
    sort_vectors<vtype, comparator, 1>(regs);
    vtype::storeu(arr, regs[0]);

    for (; i < scan_end; ++i) {
        if (UNLIKELY(comparator::STDSortComparator(arr[i], arr[L - 1]))) {
            std::swap(arr[i], arr[L - 1]);
            for (arrsize_t j = L - 1;
                 j > 0 && comparator::STDSortComparator(arr[j], arr[j - 1]);
                 --j) {
                std::swap(arr[j], arr[j - 1]);
            }
        }
    }
    return true;
}

/*
 * In-place streaming selection of the leftmost 2*L elements maintaining the
 * invariant leftmost(t0..t0) <= rightmost(t0) <= leftmost(t1).
 */
template <typename vtype, typename comparator, typename type_t>
X86_SIMD_SORT_INLINE bool cayley_qselect_2vec(type_t *arr, arrsize_t n)
{
    using reg_t = typename vtype::reg_t;
    constexpr arrsize_t L = vtype::numlanes;

    reg_t t0 = vtype::loadu(arr);
    reg_t t1 = vtype::loadu(arr + L);
    cayley_halver<vtype, comparator>(t0, t1);
    {
        reg_t s0 = vtype::loadu(arr + n - 2 * L);
        reg_t s1 = vtype::loadu(arr + n - L);
        cayley_halver<vtype, comparator>(t0, s0);
        cayley_halver<vtype, comparator>(t1, s0);
        cayley_halver<vtype, comparator>(t0, s1);
        cayley_halver<vtype, comparator>(t1, s1);
        vtype::storeu(arr + n - 2 * L, s0);
        vtype::storeu(arr + n - L, s1);
    }

    reg_t thresh = broadcast_rightmost<vtype, comparator>(t1);
    const arrsize_t scan_end = n - 2 * L;
    arrsize_t i = 2 * L;
    arrsize_t post_warmup_hits = 0;
    arrsize_t batches = 0;
    constexpr arrsize_t warmup_batches = 4 * L;
    constexpr arrsize_t min_bail_hits = 2 * L;

    for (; i + 4 * L <= scan_end; i += 4 * L) {
        ++batches;
        reg_t c0 = vtype::loadu(arr + i);
        reg_t c1 = vtype::loadu(arr + i + L);
        reg_t c2 = vtype::loadu(arr + i + 2 * L);
        reg_t c3 = vtype::loadu(arr + i + 3 * L);
        reg_t m = comparator::leftmost_vec(comparator::leftmost_vec(c0, c1),
                                           comparator::leftmost_vec(c2, c3));
        if (UNLIKELY((any_left_of<vtype, comparator>(m, thresh)))) {
            merge_2vec_if_hit<vtype, comparator>(t0, t1, thresh, c0, arr + i);
            merge_2vec_if_hit<vtype, comparator>(
                    t0, t1, thresh, c1, arr + i + L);
            merge_2vec_if_hit<vtype, comparator>(
                    t0, t1, thresh, c2, arr + i + 2 * L);
            merge_2vec_if_hit<vtype, comparator>(
                    t0, t1, thresh, c3, arr + i + 3 * L);
            if (batches > warmup_batches) {
                ++post_warmup_hits;
                if (UNLIKELY(post_warmup_hits >= min_bail_hits
                             && post_warmup_hits * 2
                                     > (batches - warmup_batches))) {
                    vtype::storeu(arr, t0);
                    vtype::storeu(arr + L, t1);
                    return false;
                }
            }
        }
    }
    for (; i + L <= scan_end; i += L) {
        reg_t c = vtype::loadu(arr + i);
        if (UNLIKELY((any_left_of<vtype, comparator>(c, thresh)))) {
            cayley_halver<vtype, comparator>(t0, c);
            cayley_halver<vtype, comparator>(t1, c);
            vtype::storeu(arr + i, c);
            thresh = broadcast_rightmost<vtype, comparator>(t1);
        }
    }

    reg_t r0[1] = {t0};
    reg_t r1[1] = {t1};
    sort_vectors<vtype, comparator, 1>(r0);
    sort_vectors<vtype, comparator, 1>(r1);
    vtype::storeu(arr, r0[0]);
    vtype::storeu(arr + L, r1[0]);

    for (; i < scan_end; ++i) {
        if (UNLIKELY(comparator::STDSortComparator(arr[i], arr[2 * L - 1]))) {
            std::swap(arr[i], arr[2 * L - 1]);
            for (arrsize_t j = 2 * L - 1;
                 j > 0 && comparator::STDSortComparator(arr[j], arr[j - 1]);
                 --j) {
                std::swap(arr[j], arr[j - 1]);
            }
        }
    }
    return true;
}

template <typename vtype,
          typename comparator,
          typename type_t,
          bool allow_stream = true>
X86_SIMD_SORT_INLINE void qselect_(type_t *arr,
                                   arrsize_t pos,
                                   arrsize_t left,
                                   arrsize_t right,
                                   arrsize_t max_iters)
{
    /*
     * Resort to std::sort if quicksort isnt making any progress
     */
    if (max_iters <= 0) {
        // A lambda rather than a function pointer: see qsort_.
        XSS_STD_SORT(arr + left,
                     arr + right + 1,
                     [](const type_t &a, const type_t &b) {
                         return comparator::STDSortComparator(a, b);
                     });
        return;
    }
    /*
     * Base case: use bitonic networks to sort arrays <= vtype::network_sort_threshold
     */
    const arrsize_t n = right + 1 - left;
    if (n <= vtype::network_sort_threshold) {
        sort_n<vtype, comparator, vtype::network_sort_threshold>(arr + left,
                                                                 (int32_t)n);
        return;
    }

    if constexpr (allow_stream) {
        const arrsize_t rel_k = pos - left;
        constexpr arrsize_t L = vtype::numlanes;
        constexpr arrsize_t min_n_1vec = (L >= 32) ? 2048 : 1024;
        if (n >= min_n_1vec && rel_k < L) {
            if (cayley_qselect_1vec<vtype, comparator>(arr + left, n)) {
                return;
            }
        }
        else if constexpr (L <= 16) {
            if (n >= 2048 && rel_k < 2 * L) {
                if (cayley_qselect_2vec<vtype, comparator>(arr + left, n)) {
                    return;
                }
            }
        }
    }

    type_t pivot = get_pivot<vtype, type_t>(arr, left, right);

    type_t smallest = vtype::type_max();
    type_t biggest = vtype::type_min();

    arrsize_t pivot_index = partition_unrolled<vtype,
                                               comparator,
                                               vtype::partition_unroll_factor>(
            arr, left, right + 1, pivot, &smallest, &biggest);

    type_t leftmostValue = comparator::leftmost(smallest, biggest);
    type_t rightmostValue = comparator::rightmost(smallest, biggest);

    if ((pivot != leftmostValue) && (pos < pivot_index))
        qselect_<vtype, comparator, type_t, false>(
                arr, pos, left, pivot_index - 1, max_iters - 1);
    else if ((pivot != rightmostValue) && (pos >= pivot_index))
        qselect_<vtype, comparator, type_t, false>(
                arr, pos, pivot_index, right, max_iters - 1);
}

// Quicksort routines:
template <typename vtype, typename T, bool descending = false>
X86_SIMD_SORT_INLINE void
xss_qsort(T *arr, arrsize_t arrsize, bool hasnan, bool nans_last = true)
{
    using comparator =
            typename std::conditional<descending,
                                      Comparator<vtype, true>,
                                      Comparator<vtype, false>>::type;

    if (arrsize > 1) {
        arrsize_t index_first_elem = 0;
        arrsize_t index_last_elem = arrsize - 1;
        if constexpr (xss::fp::is_floating_point_v<T>) {
            if (UNLIKELY(hasnan)) {
                if (!nans_last) {
                    index_first_elem
                            = move_nans_to_start_of_array(arr, arrsize);
                }
                else {
                    index_last_elem = move_nans_to_end_of_array(arr, arrsize);
                }
            }
        }

        UNUSED(hasnan);

        if (index_first_elem <= index_last_elem && index_last_elem < arrsize) {
#ifdef XSS_COMPILE_OPENMP

            bool use_parallel
                    = (index_last_elem - index_first_elem + 1) > 100000;

            if (use_parallel) {
                int thread_count = xss_get_num_threads();
                arrsize_t task_threshold = std::max(
                        (arrsize_t)100000,
                        (index_last_elem - index_first_elem + 1) / 100);

                // We use omp parallel and then omp single to setup the threads that will run the omp task calls in qsort_
                // The omp single prevents multiple threads from running the initial qsort_ simultaneously and causing problems
                // Note that we do not use the if(...) clause built into OpenMP, because it causes a performance regression for small arrays
#pragma omp parallel num_threads(thread_count)
#pragma omp single
                qsort_<vtype, comparator, T>(arr,
                                             index_first_elem,
                                             index_last_elem,
                                             2 * (arrsize_t)log2(arrsize),
                                             task_threshold);
#pragma omp taskwait
            }
            else {
                qsort_<vtype, comparator, T>(
                        arr,
                        index_first_elem,
                        index_last_elem,
                        2 * (arrsize_t)log2(arrsize),
                        std::numeric_limits<arrsize_t>::max());
            }
#else
            qsort_<vtype, comparator, T>(arr,
                                         index_first_elem,
                                         index_last_elem,
                                         2 * (arrsize_t)log2(arrsize),
                                         0);
#endif
        }
    }

#ifdef __MMX__
    // Workaround for compiler bug generating MMX instructions without emms
    _mm_empty();
#endif
}

// Quick select methods
template <typename vtype, typename T, bool descending = false>
X86_SIMD_SORT_INLINE void xss_qselect(T *arr,
                                      arrsize_t k,
                                      arrsize_t arrsize,
                                      bool hasnan,
                                      bool nans_last = true)
{
    using comparator =
            typename std::conditional<descending,
                                      Comparator<vtype, true>,
                                      Comparator<vtype, false>>::type;

    // Exit early if no work would be done
    if (arrsize <= 1) return;

    arrsize_t index_first_elem = 0;
    arrsize_t index_last_elem = arrsize - 1;

    if constexpr (xss::fp::is_floating_point_v<T>) {
        if (UNLIKELY(hasnan)) {
            if (!nans_last) {
                index_first_elem = move_nans_to_start_of_array(arr, arrsize);
            }
            else {
                index_last_elem = move_nans_to_end_of_array(arr, arrsize);
            }
        }
    }

    UNUSED(hasnan);
    if (index_first_elem <= k && index_last_elem >= k) {
        qselect_<vtype, comparator, T>(arr,
                                       k,
                                       index_first_elem,
                                       index_last_elem,
                                       2 * (arrsize_t)log2(arrsize));
    }

#ifdef __MMX__
    // Workaround for compiler bug generating MMX instructions without emms
    _mm_empty();
#endif
}

// Partial sort methods:
template <typename vtype, typename T, bool descending = false>
X86_SIMD_SORT_INLINE void xss_partial_qsort(T *arr,
                                            arrsize_t k,
                                            arrsize_t arrsize,
                                            bool hasnan,
                                            bool nans_last = true)
{
    if (k == 0) return;
    xss_qselect<vtype, T, descending>(arr, k - 1, arrsize, hasnan, nans_last);
    xss_qsort<vtype, T, descending>(arr, k - 1, hasnan, nans_last);
}

#define DEFINE_METHODS(ISA, VTYPE) \
    template <typename T> \
    X86_SIMD_SORT_INLINE void ISA##_qsort(T *arr, \
                                          arrsize_t size, \
                                          bool hasnan = false, \
                                          bool descending = false, \
                                          bool nans_last = true) \
    { \
        if (descending) { \
            xss_qsort<VTYPE, T, true>(arr, size, hasnan, nans_last); \
        } \
        else { \
            xss_qsort<VTYPE, T, false>(arr, size, hasnan, nans_last); \
        } \
    } \
    template <typename T> \
    X86_SIMD_SORT_INLINE void ISA##_qselect(T *arr, \
                                            arrsize_t k, \
                                            arrsize_t size, \
                                            bool hasnan = false, \
                                            bool descending = false, \
                                            bool nans_last = true) \
    { \
        if (descending) { \
            xss_qselect<VTYPE, T, true>(arr, k, size, hasnan, nans_last); \
        } \
        else { \
            xss_qselect<VTYPE, T, false>(arr, k, size, hasnan, nans_last); \
        } \
    } \
    template <typename T> \
    X86_SIMD_SORT_INLINE void ISA##_partial_qsort(T *arr, \
                                                  arrsize_t k, \
                                                  arrsize_t size, \
                                                  bool hasnan = false, \
                                                  bool descending = false, \
                                                  bool nans_last = true) \
    { \
        if (descending) { \
            xss_partial_qsort<VTYPE, T, true>( \
                    arr, k, size, hasnan, nans_last); \
        } \
        else { \
            xss_partial_qsort<VTYPE, T, false>( \
                    arr, k, size, hasnan, nans_last); \
        } \
    }

DEFINE_METHODS(avx512, zmm_vector<T>)
DEFINE_METHODS(avx2, avx2_vector<T>)

#endif // XSS_COMMON_QSORT
