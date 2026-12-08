/*******************************************
 * * Copyright (C) 2022 Intel Corporation
 * * SPDX-License-Identifier: BSD-3-Clause
 * *******************************************/

#include "test-qsort-common.h"

#include <cmath>

template <typename T>
class simdsort : public ::testing::Test {
public:
    simdsort()
    {
        std::iota(arrsize.begin(), arrsize.end(), 0);
        std::iota(arrsize_long.begin(), arrsize_long.end(), 0);
#ifdef XSS_USE_OPENMP
        // These extended tests are only needed for the OpenMP logic
        arrsize_long.push_back(10'000);
        arrsize_long.push_back(100'000);
        arrsize_long.push_back(1'000'000);
#endif

        arrtype = {"random",
                   "constant",
                   "sorted",
                   "reverse",
                   "smallrange",
                   "max_at_the_end",
                   "random_5d",
                   "mostly_min",
                   "rand_max",
                   "rand_with_nan",
                   "rand_with_max_and_nan"};
    }
    std::vector<std::string> arrtype;
    std::vector<size_t> arrsize = std::vector<size_t>(1024);
    std::vector<size_t> arrsize_long = std::vector<size_t>(1024);
};

TYPED_TEST_SUITE_P(simdsort);

TYPED_TEST_P(simdsort, preserves_signed_zeros)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        // 33 half-precision values span two AVX-512 registers.
        for (size_t size : {5, 17, 33}) {
            for (bool descending : {false, true}) {
                std::vector<TypeParam> values(size);
                values.back() = static_cast<TypeParam>(-0.0);
                x86simdsort::qsort(values.data(), size, false, descending);

                // Equal zeros may move, but each sign must keep its multiplicity.
                const auto negative_zeros = std::count_if(
                        values.begin(), values.end(), [](TypeParam x) {
                            return x == 0
                                    && std::signbit(static_cast<double>(x));
                        });
                EXPECT_EQ(negative_zeros, 1)
                        << "size=" << size << ", descending=" << descending;
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_qsort_ascending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize_long) {
            std::vector<TypeParam> basearr = get_array<TypeParam>(type, size);

            // Ascending order
            std::vector<TypeParam> arr = basearr;
            std::vector<TypeParam> sortedarr = arr;

            x86simdsort::qsort(arr.data(), arr.size(), hasnan);
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sortedarr.begin(),
                      sortedarr.end(),
                      compare<TypeParam, std::less<TypeParam>>());
            IS_SORTED(sortedarr, arr, type);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_qsort_descending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize_long) {
            std::vector<TypeParam> basearr = get_array<TypeParam>(type, size);

            // Descending order
            std::vector<TypeParam> arr = basearr;
            std::vector<TypeParam> sortedarr = arr;

            x86simdsort::qsort(arr.data(), arr.size(), hasnan, true);
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sortedarr.begin(),
                      sortedarr.end(),
                      compare_nan_end<TypeParam, std::greater<TypeParam>>());
            IS_SORTED(sortedarr, arr, type);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_argsort_ascending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize_long) {
            std::vector<TypeParam> arr = get_array<TypeParam>(type, size);
            std::vector<TypeParam> sortedarr = arr;

            auto arg = x86simdsort::argsort(arr.data(), arr.size(), hasnan);
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sortedarr.begin(),
                      sortedarr.end(),
                      compare<TypeParam, std::less<TypeParam>>());
            IS_ARG_SORTED(sortedarr, arr, arg, type);
#endif
            arr.clear();
            arg.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_argsort_descending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize_long) {
            std::vector<TypeParam> arr = get_array<TypeParam>(type, size);
            std::vector<TypeParam> sortedarr = arr;

            auto arg = x86simdsort::argsort(
                    arr.data(), arr.size(), hasnan, true);
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sortedarr.begin(),
                      sortedarr.end(),
                      compare_nan_end<TypeParam, std::greater<TypeParam>>());
            IS_ARG_SORTED(sortedarr, arr, arg, type);
#endif
            arr.clear();
            arg.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_argsort_nans_last)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize_long) {
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argsort(
                            arr.data(), arr.size(), true, false, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(
                            sortedarr.begin(),
                            sortedarr.end(),
                            compare_nan_end<TypeParam, std::less<TypeParam>>());
                    IS_ARG_SORTED(sortedarr, arr, arg, type);
#endif
                }

                // descending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argsort(
                            arr.data(), arr.size(), true, true, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(sortedarr.begin(),
                              sortedarr.end(),
                              compare_nan_end<TypeParam,
                                              std::greater<TypeParam>>());
                    IS_ARG_SORTED(sortedarr, arr, arg, type);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_argsort_leading_nans)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize_long) {
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argsort(
                            arr.data(), arr.size(), true, false, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(sortedarr.begin(),
                              sortedarr.end(),
                              compare_nan_begin<TypeParam,
                                                std::less<TypeParam>>());
                    IS_ARG_SORTED(sortedarr, arr, arg, type);
#endif
                }

                // descending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argsort(
                            arr.data(), arr.size(), true, true, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(sortedarr.begin(),
                              sortedarr.end(),
                              compare_nan_begin<TypeParam,
                                                std::greater<TypeParam>>());
                    IS_ARG_SORTED(sortedarr, arr, arg, type);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_qselect_ascending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize) {
            size_t k = size != 0 ? rand() % size : 0;
            std::vector<TypeParam> basearr = get_array<TypeParam>(type, size);

            // Ascending order
            std::vector<TypeParam> arr = basearr;
            std::vector<TypeParam> sortedarr = arr;

            x86simdsort::qselect(arr.data(), k, arr.size(), hasnan);
#ifndef XSS_ASAN_CI_NOCHECK
            std::nth_element(sortedarr.begin(),
                             sortedarr.begin() + k,
                             sortedarr.end(),
                             compare<TypeParam, std::less<TypeParam>>());
            if (size == 0) continue;
            IS_ARR_PARTITIONED(arr, k, sortedarr[k], type);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_qselect_descending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize) {
            size_t k = size != 0 ? rand() % size : 0;
            std::vector<TypeParam> basearr = get_array<TypeParam>(type, size);

            // Descending order
            std::vector<TypeParam> arr = basearr;
            std::vector<TypeParam> sortedarr = arr;

            x86simdsort::qselect(arr.data(), k, arr.size(), hasnan, true);
#ifndef XSS_ASAN_CI_NOCHECK
            std::nth_element(
                    sortedarr.begin(),
                    sortedarr.begin() + k,
                    sortedarr.end(),
                    compare_nan_end<TypeParam, std::greater<TypeParam>>());
            if (size == 0) continue;
            IS_ARR_PARTITIONED(arr, k, sortedarr[k], type, true);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_qselect_nans_last)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize) {
                size_t k = size != 0 ? rand() % size : 0;
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qselect(
                            arr.data(), k, arr.size(), true, false, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(
                            sortedarr.begin(),
                            sortedarr.begin() + k,
                            sortedarr.end(),
                            compare_nan_end<TypeParam, std::less<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARR_PARTITIONED(arr, k, sortedarr[k], type);
#endif
                }

                // descending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qselect(
                            arr.data(), k, arr.size(), true, true, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(
                            sortedarr.begin(),
                            sortedarr.begin() + k,
                            sortedarr.end(),
                            compare_nan_end<TypeParam,
                                            std::greater<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARR_PARTITIONED(arr, k, sortedarr[k], type, true);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_qselect_leading_nans)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize) {
                size_t k = size != 0 ? rand() % size : 0;
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qselect(
                            arr.data(), k, arr.size(), true, false, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(sortedarr.begin(),
                                     sortedarr.begin() + k,
                                     sortedarr.end(),
                                     compare_nan_begin<TypeParam,
                                                       std::less<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARR_PARTITIONED(arr, k, sortedarr[k], type);
#endif
                }

                // descending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qselect(
                            arr.data(), k, arr.size(), true, true, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(
                            sortedarr.begin(),
                            sortedarr.begin() + k,
                            sortedarr.end(),
                            compare_nan_begin<TypeParam,
                                              std::greater<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARR_PARTITIONED(arr, k, sortedarr[k], type, true);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_argselect_ascending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize) {
            size_t k = size != 0 ? rand() % size : 0;
            std::vector<TypeParam> arr = get_array<TypeParam>(type, size);
            std::vector<TypeParam> sortedarr = arr;

            auto arg
                    = x86simdsort::argselect(arr.data(), k, arr.size(), hasnan);
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sortedarr.begin(),
                      sortedarr.end(),
                      compare<TypeParam, std::less<TypeParam>>());
            if (size == 0) continue;
            IS_ARG_PARTITIONED(arr, arg, sortedarr[k], k, type);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_argselect_descending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize) {
            size_t k = size != 0 ? rand() % size : 0;
            std::vector<TypeParam> arr = get_array<TypeParam>(type, size);
            std::vector<TypeParam> sortedarr = arr;

            auto arg = x86simdsort::argselect(
                    arr.data(), k, arr.size(), hasnan, true);
#ifndef XSS_ASAN_CI_NOCHECK
            std::nth_element(
                    sortedarr.begin(),
                    sortedarr.begin() + k,
                    sortedarr.end(),
                    compare_nan_end<TypeParam, std::greater<TypeParam>>());
            if (size == 0) continue;
            IS_ARG_PARTITIONED(arr, arg, sortedarr[k], k, type, true);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_argselect_nans_last)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize) {
                size_t k = size != 0 ? rand() % size : 0;
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argselect(
                            arr.data(), k, arr.size(), true, false, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(
                            sortedarr.begin(),
                            sortedarr.begin() + k,
                            sortedarr.end(),
                            compare_nan_end<TypeParam, std::less<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARG_PARTITIONED(arr, arg, sortedarr[k], k, type);
#endif
                }

                // descending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argselect(
                            arr.data(), k, arr.size(), true, true, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(
                            sortedarr.begin(),
                            sortedarr.begin() + k,
                            sortedarr.end(),
                            compare_nan_end<TypeParam,
                                            std::greater<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARG_PARTITIONED(arr, arg, sortedarr[k], k, type, true);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_argselect_leading_nans)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize) {
                size_t k = size != 0 ? rand() % size : 0;
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argselect(
                            arr.data(), k, arr.size(), true, false, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(sortedarr.begin(),
                                     sortedarr.begin() + k,
                                     sortedarr.end(),
                                     compare_nan_begin<TypeParam,
                                                       std::less<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARG_PARTITIONED(arr, arg, sortedarr[k], k, type);
#endif
                }

                // descending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    auto arg = x86simdsort::argselect(
                            arr.data(), k, arr.size(), true, true, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::nth_element(
                            sortedarr.begin(),
                            sortedarr.begin() + k,
                            sortedarr.end(),
                            compare_nan_begin<TypeParam,
                                              std::greater<TypeParam>>());
                    if (size == 0) continue;
                    IS_ARG_PARTITIONED(arr, arg, sortedarr[k], k, type, true);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_partial_qsort_ascending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize) {
            size_t k = size != 0 ? rand() % size : 0;
            std::vector<TypeParam> basearr = get_array<TypeParam>(type, size);

            // Ascending order
            std::vector<TypeParam> arr = basearr;
            std::vector<TypeParam> sortedarr = arr;

            x86simdsort::partial_qsort(arr.data(), k, arr.size(), hasnan);
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sortedarr.begin(),
                      sortedarr.end(),
                      compare<TypeParam, std::less<TypeParam>>());
            if (size == 0) continue;
            IS_ARR_PARTIALSORTED(arr, k, sortedarr, type);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_partial_qsort_descending)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (auto size : this->arrsize) {
            size_t k = size != 0 ? rand() % size : 0;
            std::vector<TypeParam> basearr = get_array<TypeParam>(type, size);

            // Descending order
            std::vector<TypeParam> arr = basearr;
            std::vector<TypeParam> sortedarr = arr;

            x86simdsort::partial_qsort(arr.data(), k, arr.size(), hasnan, true);
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sortedarr.begin(),
                      sortedarr.end(),
                      compare_nan_end<TypeParam, std::greater<TypeParam>>());
            if (size == 0) continue;
            IS_ARR_PARTIALSORTED(arr, k, sortedarr, type);
#endif
            arr.clear();
            sortedarr.clear();
        }
    }
}

TYPED_TEST_P(simdsort, test_comparator)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        auto less = compare<TypeParam, std::less<TypeParam>>();
        auto leq = compare<TypeParam, std::less_equal<TypeParam>>();
        auto greater = compare<TypeParam, std::greater<TypeParam>>();
        auto geq = compare<TypeParam, std::greater_equal<TypeParam>>();
        auto equal = compare<TypeParam, std::equal_to<TypeParam>>();
        TypeParam nan = xss::fp::quiet_NaN<TypeParam>();
        TypeParam inf = xss::fp::infinity<TypeParam>();
        ASSERT_EQ(less(nan, inf), false);
        ASSERT_EQ(less(nan, nan), false);
        ASSERT_EQ(less(inf, nan), true);
        ASSERT_EQ(less(inf, inf), false);
        ASSERT_EQ(leq(nan, inf), false);
        ASSERT_EQ(leq(nan, nan), true);
        ASSERT_EQ(leq(inf, nan), true);
        ASSERT_EQ(leq(inf, inf), true);
        ASSERT_EQ(geq(nan, inf), true);
        ASSERT_EQ(geq(nan, nan), true);
        ASSERT_EQ(geq(inf, nan), false);
        ASSERT_EQ(geq(inf, inf), true);
        ASSERT_EQ(greater(nan, inf), true);
        ASSERT_EQ(greater(nan, nan), false);
        ASSERT_EQ(greater(inf, nan), false);
        ASSERT_EQ(greater(inf, inf), false);
        ASSERT_EQ(equal(nan, inf), false);
        ASSERT_EQ(equal(nan, nan), true);
        ASSERT_EQ(equal(inf, nan), false);
        ASSERT_EQ(equal(inf, inf), true);
    }
}

TYPED_TEST_P(simdsort, test_qsort_nans_last)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize_long) {
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qsort(
                            arr.data(), arr.size(), true, false, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(
                            sortedarr.begin(),
                            sortedarr.end(),
                            compare_nan_end<TypeParam, std::less<TypeParam>>());
                    IS_SORTED(sortedarr, arr, type);
#endif
                }

                // descending, NaNs at end
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qsort(
                            arr.data(), arr.size(), true, true, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(sortedarr.begin(),
                              sortedarr.end(),
                              compare_nan_end<TypeParam,
                                              std::greater<TypeParam>>());
                    IS_SORTED(sortedarr, arr, type);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_qsort_leading_nans)
{
    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        std::vector<std::string> nan_types
                = {"rand_with_nan", "rand_with_max_and_nan"};
        for (auto type : nan_types) {
            for (auto size : this->arrsize_long) {
                std::vector<TypeParam> base = get_array<TypeParam>(type, size);

                // ascending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qsort(
                            arr.data(), arr.size(), true, false, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(sortedarr.begin(),
                              sortedarr.end(),
                              compare_nan_begin<TypeParam,
                                                std::less<TypeParam>>());
                    IS_SORTED(sortedarr, arr, type);
#endif
                }

                // descending, NaNs at start
                {
                    std::vector<TypeParam> arr = base;
                    std::vector<TypeParam> sortedarr = base;
                    x86simdsort::qsort(
                            arr.data(), arr.size(), true, true, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    std::sort(sortedarr.begin(),
                              sortedarr.end(),
                              compare_nan_begin<TypeParam,
                                                std::greater<TypeParam>>());
                    IS_SORTED(sortedarr, arr, type);
#endif
                }
            }
        }
    }
}

TYPED_TEST_P(simdsort, test_small_k_streaming_select)
{
    for (auto type : this->arrtype) {
        bool hasnan = is_nan_test(type);
        for (size_t size : {1024, 1025, 2048, 2055, 4097}) {
            std::vector<TypeParam> base = get_array<TypeParam>(type, size);
            std::vector<TypeParam> sorted_asc = base;
            std::vector<TypeParam> sorted_desc = base;
#ifndef XSS_ASAN_CI_NOCHECK
            std::sort(sorted_asc.begin(),
                      sorted_asc.end(),
                      compare_nan_end<TypeParam, std::less<TypeParam>>());
            std::sort(sorted_desc.begin(),
                      sorted_desc.end(),
                      compare_nan_end<TypeParam, std::greater<TypeParam>>());
#endif
            for (size_t k : {0, 1, 5, 7, 8, 10, 15, 16, 31}) {
                {
                    std::vector<TypeParam> arr = base;
                    x86simdsort::qselect(arr.data(), k, size, hasnan, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    IS_ARR_PARTITIONED(arr, k, sorted_asc[k], type);
#endif
                }
                {
                    std::vector<TypeParam> arr = base;
                    x86simdsort::qselect(arr.data(), k, size, hasnan, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    IS_ARR_PARTITIONED(arr, k, sorted_desc[k], type, true);
#endif
                }
                {
                    std::vector<TypeParam> arr = base;
                    x86simdsort::partial_qsort(
                            arr.data(), k + 1, size, hasnan, false);
#ifndef XSS_ASAN_CI_NOCHECK
                    IS_ARR_PARTIALSORTED(arr, k + 1, sorted_asc, type);
#endif
                }
                {
                    std::vector<TypeParam> arr = base;
                    x86simdsort::partial_qsort(
                            arr.data(), k + 1, size, hasnan, true);
#ifndef XSS_ASAN_CI_NOCHECK
                    IS_ARR_PARTIALSORTED(arr, k + 1, sorted_desc, type);
#endif
                }
            }
        }
    }

    if constexpr (xss::fp::is_floating_point_v<TypeParam>) {
        for (size_t size : {1025, 2055}) {
            for (bool descending : {false, true}) {
                for (size_t k : {5, 10, 16}) {
                    std::vector<TypeParam> values(size);
                    values[size / 2] = static_cast<TypeParam>(-0.0);
                    values.back() = static_cast<TypeParam>(-0.0);
                    x86simdsort::qselect(
                            values.data(), k, size, false, descending);
                    const auto negative_zeros = std::count_if(
                            values.begin(), values.end(), [](TypeParam x) {
                                return x == 0
                                        && std::signbit(static_cast<double>(x));
                            });
                    EXPECT_EQ(negative_zeros, 2)
                            << "size=" << size << ", k=" << k
                            << ", descending=" << descending;
                }
            }
        }
    }
}

REGISTER_TYPED_TEST_SUITE_P(simdsort,
                            preserves_signed_zeros,
                            test_qsort_ascending,
                            test_qsort_descending,
                            test_qsort_nans_last,
                            test_qsort_leading_nans,
                            test_argsort_ascending,
                            test_argsort_descending,
                            test_argsort_nans_last,
                            test_argsort_leading_nans,
                            test_argselect_ascending,
                            test_argselect_descending,
                            test_argselect_nans_last,
                            test_argselect_leading_nans,
                            test_qselect_ascending,
                            test_qselect_descending,
                            test_qselect_nans_last,
                            test_qselect_leading_nans,
                            test_partial_qsort_ascending,
                            test_partial_qsort_descending,
                            test_small_k_streaming_select,
                            test_comparator);

using QSortTestTypes = testing::Types<uint16_t,
                                      int16_t,
// support for _Float16 is incomplete in gcc-12, clang < 6
#if __GNUC__ >= 13 || __clang_major__ >= 6
                                      _Float16,
#endif
                                      float,
                                      double,
                                      uint32_t,
                                      int32_t,
                                      uint64_t,
                                      int64_t>;

INSTANTIATE_TYPED_TEST_SUITE_P(xss, simdsort, QSortTestTypes);
