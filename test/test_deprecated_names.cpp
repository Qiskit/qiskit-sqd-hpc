// This code is part of Qiskit.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

// Smoke test for the deprecated header paths and namespace, which must keep
// working until their removal.  CMakeLists.txt silences their deprecation
// warnings for this file only.

#include "qiskit/addon/sqd/bitset_full.hpp"
#include "qiskit/addon/sqd/configuration_recovery.hpp"
#include "qiskit/addon/sqd/fermion.hpp"
#include "qiskit/addon/sqd/postselection.hpp"
#include "qiskit/addon/sqd/subsampling.hpp"
#include "qiskit/addon/sqd/support/boost_dynamic_bitset.hpp"

#include "doctest.h"

#include <array>
#include <bitset>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

using Qiskit::addon::sqd::recover_configurations;

static_assert(
    std::is_same<
        Qiskit::addon::sqd::MatchesRightLeftHamming<unsigned int>,
        Qiskit::sqd::MatchesRightLeftHamming<unsigned int>
    >::value,
    "The deprecated namespace must alias the new one"
);

TEST_CASE("Deprecated names")
{
    const std::vector<std::bitset<4>> bitstrings = {0b0101, 0b0011};
    const std::vector<double> weights = {0.5, 0.5};
    std::mt19937 rng;

    const auto [postselected, postselected_weights] =
        Qiskit::addon::sqd::postselect_bitstrings(
            bitstrings, weights, Qiskit::addon::sqd::MatchesRightLeftHamming(1u, 1u)
        );
    CHECK(postselected.size() == 1);

    const auto batch = Qiskit::addon::sqd::subsample(bitstrings, weights, 1, rng);
    CHECK(batch.size() == 1);

    const auto batches =
        Qiskit::addon::sqd::subsample_multiple_batches(bitstrings, weights, 1, 2, rng);
    CHECK(batches.size() == 2);

    const auto ci_strings =
        Qiskit::addon::sqd::bitstrings_to_ci_strings_symmetrize_spin(bitstrings);
    CHECK(!ci_strings.empty());

    const std::array<std::vector<double>, 2> avg_occupancies = {
        std::vector<double>{0.5, 0.5}, std::vector<double>{0.5, 0.5}
    };
    const auto [recovered, recovered_weights] = recover_configurations(
        bitstrings, weights, avg_occupancies, std::array<std::uint64_t, 2>{1, 1}, rng
    );
    CHECK(recovered.size() == bitstrings.size());
}
