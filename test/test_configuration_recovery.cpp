// This code is part of Qiskit.
//
// (C) Copyright IBM 2025.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

#include "doctest.h"
#include "qiskit/sqd/configuration_recovery.hpp"

#include <array>
#include <bitset>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "bitset_compat.hpp"

using Qiskit::sqd::num_uniform_flips;
using Qiskit::sqd::recover_configurations;

#if !QISKIT_SQD_DISABLE_EXCEPTIONS && !(_MSVC_LANG == 202002L)
#define BITSET2_IF_AVAILABLE , Bitset2::bitset2<4>
#else
#define BITSET2_IF_AVAILABLE
#endif

TEST_CASE_TEMPLATE(
    "Configuration recovery", BitstringType, std::bitset<4>,
    boost::dynamic_bitset<> BITSET2_IF_AVAILABLE
)
{
    constexpr auto N = 4;
    std::mt19937_64 rng;
    std::vector<BitstringType> bitstrings;
    for (unsigned int i = 0; i < 5; ++i) {
        BitstringType bs;
        set_bitset(N, bs, i);
        bitstrings.push_back(bs);
    }
    std::vector<double> probabilities{1, 2, 3, 4, 5};
    std::vector<double> avg_occupancies{0.1, 0.2};
    unsigned int num_elec_a = 1, num_elec_b = 1;

    std::ignore = recover_configurations(
        bitstrings, probabilities, {avg_occupancies, avg_occupancies},
        {num_elec_a, num_elec_b}, rng
    );
    CHECK(true); // FIXME
}

TEST_CASE("Configuration recovery tests from the Python package")
{
    // https://github.com/Qiskit/qiskit-sqd/blob/main/test/test_configuration_recovery.py
    std::mt19937_64 rng;
    SUBCASE("Empty test")
    {
        constexpr auto num_orbs = 6;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr auto ham_r = 0;
        constexpr auto ham_l = 1;
        const std::vector<std::bitset<num_orbs>> empty_bitstring_vec;
        const std::vector<double> empty_probs;
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs), std::vector<double>(half_orbs)
        };
        auto [mat_rec, probs_rec] = recover_configurations(
            empty_bitstring_vec, empty_probs, occs, {ham_r, ham_l}, rng
        );
        CHECK(mat_rec.size() == 0);
        CHECK(probs_rec.size() == 0);
    }
    SUBCASE("Basic test. Zeros to ones.")
    {
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr auto ham_r = 2;
        constexpr auto ham_l = 2;
        const std::vector<std::bitset<num_orbs>> bitstrings(1);
        const std::vector<double> probs(1, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs, 1.000001),
            std::vector<double>(half_orbs, 1.0)
        };
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, {ham_r, ham_l}, rng);
        CHECK(mat_rec.size() == 1);
        CHECK(mat_rec[0] == 0b1111);
        CHECK(probs_rec.size() == 1);
        CHECK(probs_rec[0] == 1.0);
    }
    SUBCASE("Basic test. Ones to zeros.")
    {
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr auto ham_r = 0;
        constexpr auto ham_l = 0;
        const std::vector<std::bitset<num_orbs>> bitstrings(1, 0b1111);
        const std::vector<double> probs(1, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs, -1e6), std::vector<double>(half_orbs)
        };
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, {ham_r, ham_l}, rng);
        CHECK(mat_rec.size() == 1);
        CHECK(mat_rec[0] == 0);
        CHECK(probs_rec.size() == 1);
        CHECK(probs_rec[0] == 1.0);
    }
    SUBCASE("Basic test. Mismatching orbitals.")
    {
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr auto ham_r = 0;
        constexpr auto ham_l = 1;
        const std::vector<std::bitset<num_orbs>> bitstrings(1, 0b1111);
        const std::vector<double> probs(1, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs), std::vector<double>(half_orbs)
        };
        occs[1][0] = 1.0;
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, {ham_r, ham_l}, rng);
        CHECK(mat_rec.size() == 1);
        CHECK(mat_rec[0] == 0b0100);
        CHECK(probs_rec.size() == 1);
        CHECK(probs_rec[0] == 1.0);
    }
    SUBCASE("All input probabilities are zero.")
    {
        // See https://github.com/Qiskit/qiskit-sqd-hpc/issues/33.  When
        // every input probability is zero, the recovered probabilities sum to
        // zero, and internal::_normalize must skip the division rather than
        // produce NaNs.  (The flip weights here are nonzero, so this exercises
        // only output normalization.  The division by zero in
        // https://github.com/Qiskit/qiskit-sqd/issues/274 cannot arise
        // here, since this port never normalizes flip weights; it passes the
        // raw weights to NoReplacementSampler.)
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr auto ham_r = 2;
        constexpr auto ham_l = 2;
        const std::vector<std::bitset<num_orbs>> bitstrings{0b0000, 0b1111};
        const std::vector<double> probs(2, 0.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs, 1.0), std::vector<double>(half_orbs, 1.0)
        };
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, {ham_r, ham_l}, rng);
        REQUIRE(mat_rec.size() == probs_rec.size());
        // Both inputs correct to 0b1111 and are merged into a single entry.
        REQUIRE(mat_rec.size() == 1);
        CHECK(mat_rec[0] == 0b1111);
        for (const auto &prob : probs_rec) {
            CHECK_FALSE(std::isnan(prob));
            CHECK(prob == 0.0);
        }
    }
    SUBCASE("Bad Hamming right")
    {
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr auto ham_r = 3;
        constexpr auto ham_l = 1;
        const std::vector<std::bitset<num_orbs>> bitstrings(1);
        const std::vector<double> probs(1, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs, 1.0), std::vector<double>(half_orbs, 1.0)
        };
        CHECK_THROWS_AS(
            std::ignore =
                recover_configurations(bitstrings, probs, occs, {ham_r, ham_l}, rng),
            std::invalid_argument
        );
    }
    SUBCASE("No orbital is eligible to flip by weight")
    {
        // See https://github.com/Qiskit/qiskit-sqd-hpc/issues/64 and
        // https://github.com/Qiskit/qiskit-sqd-hpc/issues/71.  Fully saturated
        // occupancies drive every 1-to-0 flip weight to zero (density_s == 0, so
        // _p_flip_1_to_0(0.0, 1.0) == 0.0), while the target Hamming weight of
        // zero asks for two flips per sector.  The flips are chosen uniformly
        // instead, and here there is only one way to do it.
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        const std::vector<std::bitset<num_orbs>> bitstrings{0b1111};
        const std::vector<double> probs(1, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs, 1.0), std::vector<double>(half_orbs, 1.0)
        };
        CHECK(
            num_uniform_flips(bitstrings, occs, {0, 0}) == std::vector<std::uint64_t>{4}
        );
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, {0, 0}, rng);
        REQUIRE(mat_rec.size() == 1);
        CHECK(mat_rec[0] == 0b0000);
        CHECK(probs_rec[0] == 1.0);
    }
    SUBCASE("Too few orbitals are eligible to flip by weight")
    {
        // Two 0->1 flips are needed in the right partition, but only one bit
        // has a positive weight; the other must still be flipped.
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        const std::vector<std::bitset<num_orbs>> bitstrings(1);
        const std::vector<double> probs(1, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>{0.0, 0.5}, std::vector<double>(half_orbs)
        };
        CHECK(
            num_uniform_flips(bitstrings, occs, {2, 0}) == std::vector<std::uint64_t>{1}
        );
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, {2, 0}, rng);
        REQUIRE(mat_rec.size() == 1);
        CHECK(mat_rec[0] == 0b0011);
    }
    SUBCASE("Zero-weight orbitals are chosen uniformly")
    {
        // From 0b1111 with target {1, 1} and saturated occupancies, each of
        // the four outcomes (one bit kept per partition) is equally likely.
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr int num_samples = 4000;
        const std::vector<std::bitset<num_orbs>> bitstrings(num_samples, 0b1111);
        const std::vector<double> probs(num_samples, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs, 1.0), std::vector<double>(half_orbs, 1.0)
        };
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, {1, 1}, rng);
        REQUIRE(mat_rec.size() == 4);
        for (std::size_t i = 0; i < mat_rec.size(); ++i) {
            const auto bs = mat_rec[i].to_ulong();
            CHECK((bs == 0b0101 || bs == 0b0110 || bs == 0b1001 || bs == 0b1010));
            // Expected 0.25 each; 0.05 is over 7 standard deviations.
            CHECK(probs_rec[i] == doctest::Approx(0.25).epsilon(0.2));
        }
    }
    SUBCASE("Bad Hamming left")
    {
        constexpr auto num_orbs = 4;
        constexpr auto half_orbs = num_orbs / 2;
        constexpr auto ham_r = 2;
        constexpr auto ham_l = 3;
        const std::vector<std::bitset<num_orbs>> bitstrings(1);
        const std::vector<double> probs(1, 1.0);
        std::array<std::vector<double>, 2> occs{
            std::vector<double>(half_orbs, 1.0), std::vector<double>(half_orbs, 1.0)
        };
        CHECK_THROWS_AS(
            std::ignore =
                recover_configurations(bitstrings, probs, occs, {ham_r, ham_l}, rng),
            std::invalid_argument
        );
    }
}

TEST_CASE_TEMPLATE(
    "Spinless configuration recovery", BitstringType, std::bitset<4>,
    boost::dynamic_bitset<> BITSET2_IF_AVAILABLE
)
{
    constexpr auto N = 4;
    std::mt19937_64 rng;
    SUBCASE("Only the total Hamming weight is conserved")
    {
        // A spinful recovery with one electron per species would move a bit
        // from the right half to the left; the spinless one leaves it alone.
        BitstringType bs;
        set_bitset(N, bs, 0b0011);
        const std::vector<BitstringType> bitstrings{bs};
        const std::vector<double> probs{1.0};
        const std::vector<double> occs(N, 0.5);
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, 2, rng);
        REQUIRE(mat_rec.size() == 1);
        CHECK(mat_rec[0] == bs);
        CHECK(probs_rec == std::vector<double>{1.0});
    }
    SUBCASE("Zeros to ones, guided by occupancies")
    {
        BitstringType bs, expected;
        set_bitset(N, bs, 0b0000);
        set_bitset(N, expected, 0b0100);
        const std::vector<BitstringType> bitstrings{bs};
        const std::vector<double> probs{1.0};
        const std::vector<double> occs{0.0, 0.0, 1.0, 0.0};
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, 1, rng);
        REQUIRE(mat_rec.size() == 1);
        CHECK(mat_rec[0] == expected);
        CHECK(probs_rec == std::vector<double>{1.0});
    }
    SUBCASE("Ones to zeros, guided by occupancies")
    {
        BitstringType bs, expected;
        set_bitset(N, bs, 0b1111);
        set_bitset(N, expected, 0b1011);
        const std::vector<BitstringType> bitstrings{bs};
        const std::vector<double> probs{1.0};
        const std::vector<double> occs{1.0, 1.0, 0.0, 1.0};
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, 3, rng);
        REQUIRE(mat_rec.size() == 1);
        CHECK(mat_rec[0] == expected);
        CHECK(probs_rec == std::vector<double>{1.0});
    }
    SUBCASE("Duplicates are merged and probabilities normalized")
    {
        BitstringType bs0, bs1, expected;
        set_bitset(N, bs0, 0b0000);
        set_bitset(N, bs1, 0b1111);
        set_bitset(N, expected, 0b1111);
        const std::vector<BitstringType> bitstrings{bs0, bs1};
        const std::vector<double> probs{1.0, 3.0};
        const std::vector<double> occs(N, 1.0);
        auto [mat_rec, probs_rec] =
            recover_configurations(bitstrings, probs, occs, N, rng);
        REQUIRE(mat_rec.size() == 1);
        CHECK(mat_rec[0] == expected);
        CHECK(probs_rec == std::vector<double>{1.0});
    }
    SUBCASE("Too many particles")
    {
        BitstringType bs;
        set_bitset(N, bs, 0);
        const std::vector<BitstringType> bitstrings{bs};
        const std::vector<double> probs{1.0};
        const std::vector<double> occs(N, 1.0);
        CHECK_THROWS_AS(
            std::ignore = recover_configurations(bitstrings, probs, occs, N + 1, rng),
            std::invalid_argument
        );
    }
    SUBCASE("Bitstring length does not match occupancies")
    {
        BitstringType bs;
        set_bitset(N, bs, 0);
        const std::vector<BitstringType> bitstrings{bs};
        const std::vector<double> probs{1.0};
        const std::vector<double> occs(N / 2, 1.0);
        CHECK_THROWS_AS(
            std::ignore = recover_configurations(bitstrings, probs, occs, 1, rng),
            std::invalid_argument
        );
    }
    SUBCASE("Probabilities length does not match bitstrings")
    {
        BitstringType bs;
        set_bitset(N, bs, 0);
        const std::vector<BitstringType> bitstrings{bs};
        const std::vector<double> probs{1.0, 1.0};
        const std::vector<double> occs(N, 1.0);
        CHECK_THROWS_AS(
            std::ignore = recover_configurations(bitstrings, probs, occs, 1, rng),
            std::invalid_argument
        );
    }
}

TEST_CASE_TEMPLATE(
    "Bit manipulation", BitstringType, std::bitset<7>, boost::dynamic_bitset<>
)
{
    constexpr std::size_t N = 7;
    BitstringType bs, bs_expected;
    set_bitset(N, bs, 93);
    set_bitset(N, bs_expected, 5);
    Qiskit::sqd::internal::mask_lower_n_bits_inplace(bs, 3);
    CHECK(bs == bs_expected);
}

// Inputs whose correction needs more flips than there are positive-weight
// eligible bits.  These used to be rejected up front; they are now corrected,
// with the remaining flips chosen uniformly (see
// https://github.com/Qiskit/qiskit-sqd-hpc/issues/71).
//
// Both spin sectors have orbitals with average occupancy 0.0, and _p_flip_0_to_1
// returns exactly 0.0 for those -- so those bits are eligible to flip but can
// never be chosen by weight.
TEST_CASE("recover_configurations fills flips that weights cannot choose")
{
    constexpr unsigned int num_orbs = 6;
    std::array<std::vector<double>, 2> occs{
        std::vector<double>{0.0, 0.0, 0.5}, std::vector<double>{0.0, 0.3, 0.5}
    };
    std::vector<double> probs{1.0};

    // Two inputs that need uniform filling for different reasons:
    //   0: needs 2 alpha flips, only 1 alpha bit carries a positive weight.
    //   4: the eligible alpha bits all carry weight 0, so no alpha flip can be
    //      chosen by weight.
    for (unsigned int value : {0u, 4u}) {
        std::vector<std::bitset<num_orbs>> bitstrings{std::bitset<num_orbs>(value)};
        CHECK(
            num_uniform_flips(bitstrings, occs, {2, 2}) == std::vector<std::uint64_t>{1}
        );
        std::mt19937 rng(1234u);
        const auto result =
            recover_configurations(bitstrings, probs, occs, {2, 2}, rng);
        REQUIRE(result.first.size() == 1);
        const auto &bs = result.first[0];
        CHECK((bs & std::bitset<num_orbs>(0b000111)).count() == 2);
        CHECK((bs & std::bitset<num_orbs>(0b111000)).count() == 2);
    }
}

TEST_CASE_TEMPLATE(
    "Counting uniform flips", BitstringType, std::bitset<4>, boost::dynamic_bitset<>
)
{
    constexpr auto N = 4;
    // Orbital 0 of each species is empty in every sample, so flipping a 0 there
    // has weight zero; orbital 1 is half filled, so both of its flips have
    // positive weight.
    const std::array<std::vector<double>, 2> occs{
        std::vector<double>{0.0, 0.5}, std::vector<double>{0.0, 0.5}
    };
    auto counts_for = [&](unsigned int value, std::array<std::uint64_t, 2> num_elec) {
        BitstringType bs;
        set_bitset(N, bs, value);
        return num_uniform_flips(std::vector<BitstringType>{bs}, occs, num_elec);
    };
    using Counts = std::vector<std::uint64_t>;

    SUBCASE("No correction needed")
    {
        CHECK(counts_for(0b1010, {1, 1}) == Counts{0});
    }
    SUBCASE("Correction guided entirely by weight")
    {
        CHECK(counts_for(0b0000, {1, 1}) == Counts{0});
    }
    SUBCASE("Sectors are counted separately and summed")
    {
        CHECK(counts_for(0b0000, {2, 0}) == Counts{1});
        CHECK(counts_for(0b0000, {2, 2}) == Counts{2});
    }
    SUBCASE("Ineligible positive weights do not count")
    {
        // Orbital 1 already holds a 1, so it cannot be flipped from 0 to 1.
        CHECK(counts_for(0b0010, {2, 0}) == Counts{1});
    }
    SUBCASE("One count per bitstring")
    {
        BitstringType bs0, bs1;
        set_bitset(N, bs0, 0b0000);
        set_bitset(N, bs1, 0b1011);
        CHECK(
            num_uniform_flips(std::vector<BitstringType>{bs0, bs1}, occs, {2, 1}) ==
            Counts{1, 0}
        );
    }
#if !QISKIT_SQD_DISABLE_EXCEPTIONS
    SUBCASE("Invalid inputs are rejected")
    {
        CHECK_THROWS_AS(std::ignore = counts_for(0, {3, 0}), std::invalid_argument);
        const std::array<std::vector<double>, 2> bad_occs{
            std::vector<double>{0.0, 0.5, 0.5}, std::vector<double>{0.0, 0.5, 0.5}
        };
        BitstringType bs;
        set_bitset(N, bs, 0);
        CHECK_THROWS_AS(
            std::ignore =
                num_uniform_flips(std::vector<BitstringType>{bs}, bad_occs, {1, 1}),
            std::invalid_argument
        );
    }
#endif
}

// The complement of the case above: zero weights are only a problem when they
// leave too few eligible bits.  An orbital with occupancy 0.0 is ordinary input
// and must still be corrected, not rejected.
TEST_CASE("recover_configurations still corrects when zero weights leave enough bits")
{
    constexpr unsigned int num_orbs = 6;
    std::array<std::vector<double>, 2> occs{
        std::vector<double>{0.0, 0.5, 0.5}, std::vector<double>{0.0, 0.5, 0.5}
    };
    std::vector<std::bitset<num_orbs>> bitstrings{std::bitset<num_orbs>(0)};
    std::vector<double> probs{1.0};
    std::mt19937 rng(1234u);

    // One flip needed per sector, two nonzero-weight eligible bits in each.
    const auto result = recover_configurations(bitstrings, probs, occs, {1, 1}, rng);
    REQUIRE(result.first.size() == 1);
    CHECK(result.first[0].count() == 2); // reached the target Hamming weight
}

// The spinless counterparts of the uniform-fill cases above.  A bit whose weight
// is exactly 0.0 is eligible to flip but is never chosen by weight; flips that
// cannot be chosen by weight are chosen uniformly instead.
//
// With occupancies {0.0, 0.0, 0.5, 0.5} and a density of at least 0.5,
// _p_flip_0_to_1 gives orbitals 0 and 1 weight exactly 0.0 (occupancy below the
// density) and orbitals 2 and 3 a small positive weight.  Symmetrically for
// 1-to-0 flips with occupancies {1.0, 1.0, 0.5, 0.5}: occupancy 1.0 gives weight
// exactly 0.0.
TEST_CASE("Spinless recovery fills flips that weights cannot choose")
{
    using Bits = std::bitset<4>;
    const std::vector<double> probs{1.0};
    std::mt19937 rng(1234u);

    SUBCASE("Adding particles: too few nonzero-weight zeros")
    {
        // Three particles needed, but only orbitals 2 and 3 carry weight.
        const std::vector<double> occs{0.0, 0.0, 0.5, 0.5};
        const std::vector<Bits> bitstrings{Bits(0b0000)};
        CHECK(num_uniform_flips(bitstrings, occs, 3) == std::vector<std::uint64_t>{1});
        const auto result = recover_configurations(bitstrings, probs, occs, 3, rng);
        REQUIRE(result.first.size() == 1);
        CHECK(result.first[0].count() == 3);
        CHECK((result.first[0] & Bits(0b1100)) == Bits(0b1100));
    }
    SUBCASE("Removing particles: too few nonzero-weight ones")
    {
        // One particle kept means three removed, but only orbitals 2 and 3 carry
        // weight.
        const std::vector<double> occs{1.0, 1.0, 0.5, 0.5};
        const std::vector<Bits> bitstrings{Bits(0b1111)};
        CHECK(num_uniform_flips(bitstrings, occs, 1) == std::vector<std::uint64_t>{1});
        const auto result = recover_configurations(bitstrings, probs, occs, 1, rng);
        REQUIRE(result.first.size() == 1);
        CHECK(result.first[0].count() == 1);
        CHECK((result.first[0] & Bits(0b1100)) == Bits(0b0000));
    }
    SUBCASE("Every eligible weight is zero")
    {
        // No flip can be chosen by weight; the one needed is chosen uniformly.
        const std::vector<double> occs(4, 0.0);
        const std::vector<Bits> bitstrings{Bits(0b0000)};
        CHECK(num_uniform_flips(bitstrings, occs, 1) == std::vector<std::uint64_t>{1});
        const auto result = recover_configurations(bitstrings, probs, occs, 1, rng);
        REQUIRE(result.first.size() == 1);
        CHECK(result.first[0].count() == 1);
    }
}

TEST_CASE("Spinless recovery is guided entirely by weight when enough bits carry it")
{
    using Bits = std::bitset<4>;
    const std::vector<double> probs{1.0};
    std::mt19937 rng(1234u);

    SUBCASE("Adding particles")
    {
        // Two particles needed, and exactly two orbitals (2 and 3) carry weight,
        // so the outcome is forced.
        const std::vector<double> occs{0.0, 0.0, 0.5, 0.5};
        const std::vector<Bits> bitstrings{Bits(0b0000)};
        CHECK(num_uniform_flips(bitstrings, occs, 2) == std::vector<std::uint64_t>{0});
        const auto result = recover_configurations(bitstrings, probs, occs, 2, rng);
        REQUIRE(result.first.size() == 1);
        CHECK(result.first[0] == Bits(0b1100));
        CHECK(result.second == std::vector<double>{1.0});
    }
    SUBCASE("Removing particles")
    {
        // Two particles kept means two removed, and exactly two orbitals (2 and 3)
        // carry weight, so the outcome is forced.
        const std::vector<double> occs{1.0, 1.0, 0.5, 0.5};
        const std::vector<Bits> bitstrings{Bits(0b1111)};
        CHECK(num_uniform_flips(bitstrings, occs, 2) == std::vector<std::uint64_t>{0});
        const auto result = recover_configurations(bitstrings, probs, occs, 2, rng);
        REQUIRE(result.first.size() == 1);
        CHECK(result.first[0] == Bits(0b0011));
        CHECK(result.second == std::vector<double>{1.0});
    }
}

#if defined(_OPENMP)

#include <omp.h>

#include "mock_cbrng.hpp"

// With a counter-based RNG, the parallel correction keys each bitstring's random
// stream by its index, so the result -- including the order of the returned
// vectors -- must be identical no matter how many threads run the loop.
//
// Templatized over the counter-based engines rather than written against
// std::philox_engine alone.  philox exists only on C++26, so a philox-only case
// left this -- the headline guarantee of the parallel work -- asserted on exactly
// one row of the CI matrix; the mocks carry it to every row.
#if defined(__cpp_lib_philox_engine)
#define CBRNG_PHILOX_IF_AVAILABLE , std::philox4x64, std::philox4x32
#else
#define CBRNG_PHILOX_IF_AVAILABLE
#endif

TEST_CASE_TEMPLATE_DEFINE(
    "recover_configurations is thread-count independent with a counter-based RNG",
    RNGType, thread_count_independence
)
{
    constexpr unsigned int num_orbs = 8;
    constexpr unsigned int half = num_orbs / 2;

    // A non-trivial workload: many bitstrings needing correction.
    std::vector<std::bitset<num_orbs>> bitstrings;
    std::vector<double> probs;
    for (unsigned int i = 0; i < 500; ++i) {
        bitstrings.emplace_back((i * 37u + 5u) & 0xffu);
        probs.push_back(1.0 + (i % 7));
    }
    std::array<std::vector<double>, 2> occs{
        std::vector<double>(half, 0.3), std::vector<double>(half, 0.7)
    };

    // Single-threaded reference.
    omp_set_num_threads(1);
    RNGType ref_rng(2024u);
    const auto reference =
        recover_configurations(bitstrings, probs, occs, {2, 2}, ref_rng);

    // Sanity: the workload must actually produce something to compare, or the
    // comparisons below would hold vacuously.
    REQUIRE(reference.first.size() > 1);

    // Scope note: this case pins thread-count independence, which is a weaker
    // property than "each item drew its own substream" -- keying every item to
    // the same counter would satisfy it trivially.  Nor is a stronger assertion
    // available here: the recovered set is fixed by the Hamming-weight
    // constraint, so it is identical (36 bitstrings, measured) whether the index
    // is used or replaced by a constant.  That the index is load-bearing is
    // pinned instead by the unit-level `keyed substreams are pairwise distinct`
    // and `... do not overlap under deep draws` cases in
    // test_rng_substitutability.cpp.

    // The result must match at every thread count, element for element.
    for (int nthreads : {2, 4, 8}) {
        omp_set_num_threads(nthreads);
        RNGType rng(2024u);
        const auto result =
            recover_configurations(bitstrings, probs, occs, {2, 2}, rng);
        CHECK(result.first == reference.first);   // same bitstrings, same order
        CHECK(result.second == reference.second); // same frequencies, same order
    }
}
TEST_CASE_TEMPLATE_INVOKE(
    thread_count_independence, MockCBRNGTemplate, MockCBRNGOverloaded,
    MockCBRNGNarrowWord CBRNG_PHILOX_IF_AVAILABLE
);

#endif // _OPENMP
