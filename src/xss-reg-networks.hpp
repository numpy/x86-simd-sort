#ifndef XSS_REG_NETWORKS
#define XSS_REG_NETWORKS

#include "xss-common-includes.h"

template <typename vtype, uint64_t hi_mask, typename reg_t>
X86_SIMD_SORT_INLINE reg_t cmp_merge_imm(reg_t in1, reg_t in2);

template <typename vtype1,
          typename vtype2,
          uint64_t hi_mask,
          typename reg_t1,
          typename reg_t2>
X86_SIMD_SORT_INLINE reg_t1
cmp_merge_imm(reg_t1 in1, reg_t1 in2, reg_t2 &indexes1, reg_t2 indexes2);

// Single vector functions

/*
 * Assumes reg is random and performs a full sorting network defined in
 * https://en.wikipedia.org/wiki/Bitonic_sorter#/media/File:BitonicSort.svg
 */
template <typename vtype, typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_INLINE reg_t sort_reg_4lanes(reg_t reg)
{
    using swizzle = typename vtype::swizzle_ops;

    reg = cmp_merge_imm<vtype, 0xAu>(
            reg, swizzle::template reverse_n<vtype, 2>(reg));
    reg = cmp_merge_imm<vtype, 0xCu>(
            reg, swizzle::template reverse_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAu>(reg,
                                     swizzle::template swap_n<vtype, 2>(reg));
    return reg;
}

/*
 * Assumes reg is random and performs a full sorting network defined in
 * https://en.wikipedia.org/wiki/Bitonic_sorter#/media/File:BitonicSort.svg
 */
template <typename vtype, typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_INLINE reg_t sort_reg_8lanes(reg_t reg)
{
    using swizzle = typename vtype::swizzle_ops;

    reg = cmp_merge_imm<vtype, 0xAAu>(
            reg, swizzle::template reverse_n<vtype, 2>(reg));
    reg = cmp_merge_imm<vtype, 0xCCu>(
            reg, swizzle::template reverse_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAu>(reg,
                                      swizzle::template swap_n<vtype, 2>(reg));
    reg = cmp_merge_imm<vtype, 0xF0u>(
            reg, swizzle::template reverse_n<vtype, 8>(reg));
    reg = cmp_merge_imm<vtype, 0xCCu>(reg,
                                      swizzle::template swap_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAu>(reg,
                                      swizzle::template swap_n<vtype, 2>(reg));
    return reg;
}

/*
 * Assumes reg is random and performs a full sorting network defined in
 * https://en.wikipedia.org/wiki/Bitonic_sorter#/media/File:BitonicSort.svg
 */
template <typename vtype, typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_INLINE reg_t sort_reg_16lanes(reg_t reg)
{
    using swizzle = typename vtype::swizzle_ops;

    reg = cmp_merge_imm<vtype, 0xAAAAu>(
            reg, swizzle::template reverse_n<vtype, 2>(reg));
    reg = cmp_merge_imm<vtype, 0xCCCCu>(
            reg, swizzle::template reverse_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAAAu>(
            reg, swizzle::template swap_n<vtype, 2>(reg));
    reg = cmp_merge_imm<vtype, 0xF0F0u>(
            reg, swizzle::template reverse_n<vtype, 8>(reg));
    reg = cmp_merge_imm<vtype, 0xCCCCu>(
            reg, swizzle::template swap_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAAAu>(
            reg, swizzle::template swap_n<vtype, 2>(reg));
    reg = cmp_merge_imm<vtype, 0xFF00u>(
            reg, swizzle::template reverse_n<vtype, 16>(reg));
    reg = cmp_merge_imm<vtype, 0xF0F0u>(
            reg, swizzle::template swap_n<vtype, 8>(reg));
    reg = cmp_merge_imm<vtype, 0xCCCCu>(
            reg, swizzle::template swap_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAAAu>(
            reg, swizzle::template swap_n<vtype, 2>(reg));
    return reg;
}

/*
 * Assumes reg is random and performs a full sorting network defined in
 * https://en.wikipedia.org/wiki/Bitonic_sorter#/media/File:BitonicSort.svg
 */
template <typename vtype, typename reg_t = typename vtype::reg_t>
X86_SIMD_SORT_INLINE reg_t sort_reg_32lanes(reg_t reg)
{
    using swizzle = typename vtype::swizzle_ops;

    // Level 1
    reg = cmp_merge_imm<vtype, 0xAAAAAAAAu>(
            reg, swizzle::template reverse_n<vtype, 2>(reg));
    // Level 2
    reg = cmp_merge_imm<vtype, 0xCCCCCCCCu>(
            reg, swizzle::template reverse_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAAAAAAAu>(
            reg, swizzle::template swap_n<vtype, 2>(reg));
    // Level 3
    reg = cmp_merge_imm<vtype, 0xF0F0F0F0u>(
            reg, swizzle::template reverse_n<vtype, 8>(reg));
    reg = cmp_merge_imm<vtype, 0xCCCCCCCCu>(
            reg, swizzle::template swap_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAAAAAAAu>(
            reg, swizzle::template swap_n<vtype, 2>(reg));
    // Level 4
    reg = cmp_merge_imm<vtype, 0xFF00FF00u>(
            reg, swizzle::template reverse_n<vtype, 16>(reg));
    reg = cmp_merge_imm<vtype, 0xF0F0F0F0u>(
            reg, swizzle::template swap_n<vtype, 8>(reg));
    reg = cmp_merge_imm<vtype, 0xCCCCCCCCu>(
            reg, swizzle::template swap_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAAAAAAAu>(
            reg, swizzle::template swap_n<vtype, 2>(reg));
    // Level 5
    reg = cmp_merge_imm<vtype, 0xFFFF0000u>(
            reg, swizzle::template reverse_n<vtype, 32>(reg));
    reg = cmp_merge_imm<vtype, 0xFF00FF00u>(
            reg, swizzle::template swap_n<vtype, 16>(reg));
    reg = cmp_merge_imm<vtype, 0xF0F0F0F0u>(
            reg, swizzle::template swap_n<vtype, 8>(reg));
    reg = cmp_merge_imm<vtype, 0xCCCCCCCCu>(
            reg, swizzle::template swap_n<vtype, 4>(reg));
    reg = cmp_merge_imm<vtype, 0xAAAAAAAAu>(
            reg, swizzle::template swap_n<vtype, 2>(reg));
    return reg;
}

// Key-index functions for kv-sort

template <typename vtype1,
          typename vtype2,
          typename reg_t = typename vtype1::reg_t,
          typename index_type = typename vtype2::reg_t>
X86_SIMD_SORT_INLINE reg_t sort_reg_4lanes(reg_t key_reg, index_type &index_reg)
{
    using key_swizzle = typename vtype1::swizzle_ops;
    using index_swizzle = typename vtype2::swizzle_ops;

    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAu>(
            key_reg,
            key_swizzle::template reverse_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template reverse_n<vtype2, 2>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCu>(
            key_reg,
            key_swizzle::template reverse_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template reverse_n<vtype2, 4>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 2>(index_reg));
    return key_reg;
}

template <typename vtype1,
          typename vtype2,
          typename reg_t = typename vtype1::reg_t,
          typename index_type = typename vtype2::reg_t>
X86_SIMD_SORT_INLINE reg_t sort_reg_8lanes(reg_t key_reg, index_type &index_reg)
{
    using key_swizzle = typename vtype1::swizzle_ops;
    using index_swizzle = typename vtype2::swizzle_ops;

    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAAu>(
            key_reg,
            key_swizzle::template reverse_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template reverse_n<vtype2, 2>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCCu>(
            key_reg,
            key_swizzle::template reverse_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template reverse_n<vtype2, 4>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAAu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 2>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xF0u>(
            key_reg,
            key_swizzle::template reverse_n<vtype1, 8>(key_reg),
            index_reg,
            index_swizzle::template reverse_n<vtype2, 8>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCCu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 4>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAAu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 2>(index_reg));
    return key_reg;
}

template <typename vtype1,
          typename vtype2,
          typename reg_t = typename vtype1::reg_t,
          typename index_type = typename vtype2::reg_t>
X86_SIMD_SORT_INLINE reg_t sort_reg_16lanes(reg_t key_reg,
                                            index_type &index_reg)
{
    using key_swizzle = typename vtype1::swizzle_ops;
    using index_swizzle = typename vtype2::swizzle_ops;

    // Depth-optimal 9-stage 16-lane sorting network (65 comparators)
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xF0F0u>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 8>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 8>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xFF00u>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 16>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 16>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCCCCu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 4>(index_reg));
    {
        const auto idx = vtype1::seti(
                14, 15, 10, 7, 6, 13, 4, 3, 12, 11, 2, 9, 8, 5, 0, 1);
        key_reg = cmp_merge_imm<vtype1, vtype2, 0xBB22u>(
                key_reg,
                vtype1::permutexvar(idx, key_reg),
                index_reg,
                vtype2::permutexvar(idx, index_reg));
    }
    {
        const auto idx = vtype1::seti(
                15, 12, 11, 14, 13, 5, 8, 9, 6, 7, 10, 2, 1, 4, 3, 0);
        key_reg = cmp_merge_imm<vtype1, vtype2, 0x6698u>(
                key_reg,
                vtype1::permutexvar(idx, key_reg),
                index_reg,
                vtype2::permutexvar(idx, index_reg));
    }
    {
        const auto idx = vtype1::seti(
                15, 14, 13, 11, 12, 6, 5, 7, 8, 10, 9, 3, 4, 2, 1, 0);
        key_reg = cmp_merge_imm<vtype1, vtype2, 0x1710u>(
                key_reg,
                vtype1::permutexvar(idx, key_reg),
                index_reg,
                vtype2::permutexvar(idx, index_reg));
    }
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCCCCu>(
            key_reg,
            key_swizzle::template reverse_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template reverse_n<vtype2, 4>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAAAAu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 2>(index_reg));
    {
        const auto idx = vtype1::seti(
                15, 14, 13, 11, 12, 9, 10, 7, 8, 5, 6, 3, 4, 2, 1, 0);
        key_reg = cmp_merge_imm<vtype1, vtype2, 0x1550u>(
                key_reg,
                vtype1::permutexvar(idx, key_reg),
                index_reg,
                vtype2::permutexvar(idx, index_reg));
    }
    return key_reg;
}

// Assumes reg is bitonic and performs a recursive half cleaner
template <typename vtype1,
          typename vtype2,
          typename reg_t = typename vtype1::reg_t,
          typename index_type = typename vtype2::reg_t>
X86_SIMD_SORT_INLINE reg_t bitonic_merge_reg_4lanes(reg_t key_reg,
                                                    index_type &index_reg)
{
    using key_swizzle = typename vtype1::swizzle_ops;
    using index_swizzle = typename vtype2::swizzle_ops;

    // 2) half_cleaner[4]
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 4>(index_reg));
    // 3) half_cleaner[1]
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 2>(index_reg));
    return key_reg;
}

// Assumes reg is bitonic and performs a recursive half cleaner
template <typename vtype1,
          typename vtype2,
          typename reg_t = typename vtype1::reg_t,
          typename index_type = typename vtype2::reg_t>
X86_SIMD_SORT_INLINE reg_t bitonic_merge_reg_8lanes(reg_t key_reg,
                                                    index_type &index_reg)
{
    using key_swizzle = typename vtype1::swizzle_ops;
    using index_swizzle = typename vtype2::swizzle_ops;

    // 1) half_cleaner[8]: compare 0-4, 1-5, 2-6, 3-7
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xF0u>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 8>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 8>(index_reg));
    // 2) half_cleaner[4]
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCCu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 4>(index_reg));
    // 3) half_cleaner[1]
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAAu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 2>(index_reg));
    return key_reg;
}

// Assumes reg is bitonic and performs a recursive half cleaner
template <typename vtype1,
          typename vtype2,
          typename reg_t = typename vtype1::reg_t,
          typename index_type = typename vtype2::reg_t>
X86_SIMD_SORT_INLINE reg_t bitonic_merge_reg_16lanes(reg_t key_reg,
                                                     index_type &index_reg)
{
    using key_swizzle = typename vtype1::swizzle_ops;
    using index_swizzle = typename vtype2::swizzle_ops;

    key_reg = cmp_merge_imm<vtype1, vtype2, 0xFF00u>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 16>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 16>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xF0F0u>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 8>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 8>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xCCCCu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 4>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 4>(index_reg));
    key_reg = cmp_merge_imm<vtype1, vtype2, 0xAAAAu>(
            key_reg,
            key_swizzle::template swap_n<vtype1, 2>(key_reg),
            index_reg,
            index_swizzle::template swap_n<vtype2, 2>(index_reg));
    return key_reg;
}

#endif // XSS_REG_NETWORKS