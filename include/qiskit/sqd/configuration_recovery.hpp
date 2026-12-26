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

#ifndef QISKIT_SQD_CONFIGURATION_RECOVERY_HPP_
#define QISKIT_SQD_CONFIGURATION_RECOVERY_HPP_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "qiskit/sqd/internal/concepts.hpp"
#include "qiskit/sqd/internal/dense_map.hpp"
#include "qiskit/sqd/internal/exception-macros.hpp"
#include "qiskit/sqd/internal/parallel-rng.hpp"
#include "qiskit/sqd/internal/sample-without-replacement.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace Qiskit
{

namespace sqd
{

namespace internal
{

template <typename WeightVectorType>
void _normalize(WeightVectorType &probs)
{
    double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
    if (sum > 0.0) {
        for (double &prob : probs) {
            prob /= sum;
        }
    }
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters)
inline double _p_flip_0_to_1(double ratio_exp, double occ, double eps = 0.01)
{
    // Occupancy is less than the naive expectation.
    // Flip 0s to 1 with small (<eps) probability in this case.
    if (occ < ratio_exp) {
        return occ * eps / ratio_exp;
    }

    // Occupancy is greater than or equal to the naive expectation.
    // Increase the probability to flip the bit linearly as the deviation
    // increases.
    if (ratio_exp == 1.0) {
        return eps;
    }

    double slope = (1.0 - eps) / (1.0 - ratio_exp);
    double intercept = 1.0 - slope;
    return occ * slope + intercept;
}

inline double _p_flip_1_to_0(double ratio_exp, double occ, double eps = 0.01)
{
    return _p_flip_0_to_1(1.0 - ratio_exp, 1.0 - occ, eps);
}
// NOLINTEND(bugprone-easily-swappable-parameters)

template <typename BitstringType>
void mask_lower_n_bits_inplace(BitstringType &bitstring, unsigned int n)
{
    assert(n <= bitstring.size());
    auto shift = bitstring.size() - n;
    bitstring <<= shift;
    bitstring >>= shift;
}

template <typename BitstringType>
constexpr BitstringType
mask_lower_n_bits(const BitstringType &bitstring, unsigned int n)
{
    BitstringType retval(bitstring);
    mask_lower_n_bits_inplace(retval, n);
    return retval;
}

template <
    std::size_t NumSpecies, typename BitstringType, QISKIT_SQD_CONCEPT_RNG_(RNGType)
>
void _bitstring_correcting(
    BitstringType &bitstring,
    const std::array<std::array<std::vector<double>, 2>, NumSpecies> &probs_table,
    const std::array<std::uint64_t, NumSpecies> &num_elec,
    std::pair<std::vector<std::size_t>, std::vector<double>> &scratch_vectors,
    RNGType &rng
)
{
    // Use occupancy information (via probs_table) and target Hamming weight to
    // correct a bitstring.  The bitstring is divided into NumSpecies equal
    // partitions, each with its own target Hamming weight.
    static_assert(NumSpecies == 1 || NumSpecies == 2);

#if QISKIT_SQD_DEBUG_RECOVERY
    std::cerr << "Initial bitstring: " << bitstring << std::endl;
    std::cerr << "Desired Hamming weight:";
    for (const auto n : num_elec) {
        std::cerr << ' ' << n;
    }
    std::cerr << std::endl;
#endif

    // The number of bits is a multiple of NumSpecies - this was already
    // checked in the calling function
    const auto partition_size = probs_table[0][0].size();

    // Determine starting Hamming weights
    std::array<std::uint64_t, NumSpecies> initial_hamming_weight;
    if constexpr (NumSpecies == 1) {
        initial_hamming_weight[0] = bitstring.count();
    } else {
        const auto n_right = mask_lower_n_bits(bitstring, partition_size).count();
        initial_hamming_weight[0] = n_right;
        initial_hamming_weight[1] = bitstring.count() - n_right;
    }

    // Handle each partition, starting with the RIGHT (alpha) bits
    std::uint64_t offset = 0;
    for (std::size_t s = 0; s < NumSpecies; ++s) {
        if (initial_hamming_weight[s] != num_elec[s]) {
            const bool flip = bool(
                initial_hamming_weight[s] > num_elec[s]
            ); // 1 or 0 depending on which should be flipped
            const std::uint64_t num_flip = std::abs(
                static_cast<int>(initial_hamming_weight[s]) -
                static_cast<int>(num_elec[s])
            );
            // Gather the eligible bits: those with a positive flip weight first
            // (parallel to `weights`), followed by those with zero weight.
            auto &[indices, weights] = scratch_vectors;
            indices.clear();
            weights.clear();
            for (std::uint64_t j = 0; j < partition_size; ++j) {
                if (bitstring[j + offset] == flip && probs_table[s][flip][j] > 0) {
                    indices.push_back(j + offset);
                    weights.push_back(probs_table[s][flip][j]);
                }
            }
            const auto num_weighted = weights.size();
            for (std::uint64_t j = 0; j < partition_size; ++j) {
                if (bitstring[j + offset] == flip && !(probs_table[s][flip][j] > 0)) {
                    indices.push_back(j + offset);
                }
            }
            // `recover_configurations` has already checked the target Hamming
            // weight against the partition size, so there are always enough
            // eligible bits.
            assert(indices.size() >= num_flip);

            // Flip bits with a positive weight first, sampling by weight.  The
            // sampler only ever sees positive weights, so no draw can fail --
            // which matters because this function may run inside an OpenMP
            // structured block, where throwing is undefined.
            std::uint64_t num_flipped = 0;
            if (num_weighted != 0) {
                internal::NoReplacementSampler sampler(weights);
                for (; num_flipped < num_flip && num_flipped < num_weighted;
                     ++num_flipped) {
                    bitstring.flip(indices[sampler(rng)]);
                }
            }

            // If more flips are still needed once every positive-weight bit has
            // been flipped, choose the rest uniformly among the zero-weight
            // bits, via a partial Fisher-Yates shuffle.  `num_uniform_flips()`
            // predicts how many flips take this path.
            for (auto k = num_weighted; num_flipped < num_flip; ++k, ++num_flipped) {
                std::uniform_int_distribution<std::size_t> pick(k, indices.size() - 1);
                std::swap(indices[k], indices[pick(rng)]);
                bitstring.flip(indices[k]);
            }
        }
        offset += partition_size;
    }

#if QISKIT_SQD_DEBUG_RECOVERY
    std::cerr << "Final bitstring: " << bitstring << '\n' << std::endl;
#endif
    if constexpr (NumSpecies == 2) {
        assert(mask_lower_n_bits(bitstring, partition_size).count() == num_elec[0]);
    }
    assert(
        bitstring.count() ==
        std::accumulate(num_elec.begin(), num_elec.end(), std::uint64_t{0})
    );
}

// Validate the occupancies and target Hamming weights, and compute the table of
// flip weights from them, indexed as `[species][bit value][orbital]`.
template <std::size_t NumSpecies>
std::array<std::array<std::vector<double>, 2>, NumSpecies> _flip_probabilities_table(
    const std::array<std::vector<double>, NumSpecies> &avg_occupancies,
    const std::array<std::uint64_t, NumSpecies> &num_elec
)
{
    const auto partition_size = avg_occupancies[0].size();
    for (std::size_t s = 1; s < NumSpecies; ++s) {
        if (avg_occupancies[s].size() != partition_size) {
            QISKIT_SQD_THROW_INVALID_ARGUMENT_(
                "Average occupancies vectors must have matching number of alpha and "
                "beta orbitals."
            );
        }
    }
    for (std::size_t s = 0; s < NumSpecies; ++s) {
        if (num_elec[s] > partition_size) {
            QISKIT_SQD_THROW_INVALID_ARGUMENT_(
                "Desired Hamming weight cannot be larger than the number of orbitals."
            );
        }
    }

    std::array<std::array<std::vector<double>, 2>, NumSpecies> probs_table;
    for (std::size_t s = 0; s < NumSpecies; ++s) {
        probs_table[s][0].resize(partition_size);
        probs_table[s][1].resize(partition_size);
        // NOLINTBEGIN(bugprone-narrowing-conversions)
        double density_s = static_cast<double>(num_elec[s]) / partition_size;
        // NOLINTEND(bugprone-narrowing-conversions)
        for (std::size_t i = 0; i < partition_size; ++i) {
            const auto occ = std::max(0.0, std::min(1.0, avg_occupancies[s][i]));
            probs_table[s][0][i] = _p_flip_0_to_1(density_s, occ);
            probs_table[s][1][i] = _p_flip_1_to_0(density_s, occ);
        }
    }
    return probs_table;
}

// Count the flips that `_bitstring_correcting` would choose uniformly rather than
// by weight.  This mirrors that function exactly: the quantities involved are
// fixed by (bitstring, probs_table, num_elec), so the count is a prediction rather
// than an estimate.  The bitstring's length must already have been checked.
template <std::size_t NumSpecies, typename BitstringType>
std::uint64_t _num_uniform_flips(
    const BitstringType &bitstring,
    const std::array<std::array<std::vector<double>, 2>, NumSpecies> &probs_table,
    const std::array<std::uint64_t, NumSpecies> &num_elec
)
{
    const auto partition_size = probs_table[0][0].size();
    std::array<std::uint64_t, NumSpecies> hamming_weight;
    if constexpr (NumSpecies == 1) {
        hamming_weight[0] = bitstring.count();
    } else {
        const auto n_right_bits = mask_lower_n_bits(bitstring, partition_size).count();
        hamming_weight[0] = n_right_bits;
        hamming_weight[1] = bitstring.count() - n_right_bits;
    }
    std::uint64_t total = 0;
    std::uint64_t offset = 0;
    for (std::size_t s = 0; s < NumSpecies; ++s) {
        if (hamming_weight[s] != num_elec[s]) {
            const bool flip = bool(hamming_weight[s] > num_elec[s]);
            const std::uint64_t num_flip = flip ? hamming_weight[s] - num_elec[s]
                                                : num_elec[s] - hamming_weight[s];
            std::uint64_t num_weighted = 0;
            for (std::size_t j = 0; j < partition_size; ++j) {
                if (bitstring[j + offset] == flip && probs_table[s][flip][j] > 0) {
                    ++num_weighted;
                }
            }
            if (num_flip > num_weighted) {
                total += num_flip - num_weighted;
            }
        }
        offset += partition_size;
    }
    return total;
}

template <std::size_t NumSpecies, typename BitstringVectorType>
[[nodiscard]] std::vector<std::uint64_t> _num_uniform_flips_all(
    const BitstringVectorType &bitstrings,
    const std::array<std::vector<double>, NumSpecies> &avg_occupancies,
    const std::array<std::uint64_t, NumSpecies> &num_elec
)
{
    const auto probs_table = _flip_probabilities_table(avg_occupancies, num_elec);
    const auto partition_size = probs_table[0][0].size();
    std::vector<std::uint64_t> counts;
    counts.reserve(bitstrings.size());
    for (const auto &bitstring : bitstrings) {
        if (bitstring.size() != NumSpecies * partition_size) {
            if constexpr (NumSpecies == 1) {
                QISKIT_SQD_THROW_INVALID_ARGUMENT_(
                    "Bitstring length must equal the number of orbitals."
                );
            } else {
                QISKIT_SQD_THROW_INVALID_ARGUMENT_(
                    "Bitstring length must be twice the number of orbitals."
                );
            }
        }
        counts.push_back(
            _num_uniform_flips<NumSpecies>(bitstring, probs_table, num_elec)
        );
    }
    return counts;
}

template <
    std::size_t NumSpecies, typename BitstringVectorType, typename WeightVectorType,
    QISKIT_SQD_CONCEPT_RNG_(RNGType)
>
[[nodiscard]] std::pair<BitstringVectorType, WeightVectorType> _recover_configurations(
    const BitstringVectorType &bitstrings, const WeightVectorType &probabilities,
    const std::array<std::vector<double>, NumSpecies> &avg_occupancies,
    const std::array<std::uint64_t, NumSpecies> &num_elec, RNGType &rng
)
{
    if (bitstrings.size() != probabilities.size()) {
        QISKIT_SQD_THROW_INVALID_ARGUMENT_(
            "Probabilities vector must have length that matches the bitstrings vector."
        );
    }

    const auto probs_table =
        internal::_flip_probabilities_table(avg_occupancies, num_elec);
    const auto partition_size = probs_table[0][0].size();

    using BitstringType = typename BitstringVectorType::value_type;

    // Validate every input up front, so the correction loop below (which may run
    // in parallel) needs no exception-throwing control flow.  This is a
    // correctness requirement and not merely tidiness: throwing out of an OpenMP
    // structured block is undefined, and libgomp terminates the process -- so a
    // condition detected inside the loop would abort rather than raise.
    //
    // Once the target Hamming weight is known to fit in a partition, correction
    // cannot fail: flips that cannot be chosen by weight are chosen uniformly
    // (see `num_uniform_flips()`).  So the only per-bitstring check is length.
    for (const auto &bitstring : bitstrings) {
        if (bitstring.size() != NumSpecies * partition_size) {
            if constexpr (NumSpecies == 1) {
                QISKIT_SQD_THROW_INVALID_ARGUMENT_(
                    "Bitstring length must equal the number of orbitals."
                );
            } else {
                QISKIT_SQD_THROW_INVALID_ARGUMENT_(
                    "Bitstring length must be twice the number of orbitals."
                );
            }
        }
    }

    // A counter-based engine keys each work item by its index, and that index must
    // fit in one of the engine's counter words -- `set_counter` reduces each word
    // mod 2^word_size, so beyond that two items would name the same substream and
    // draw identical randomness.  Reject such a workload here rather than inside
    // the loop: an assert would vanish under NDEBUG, and the loop may be parallel,
    // where throwing is not available.  `max_substreams` returns 0 when no index
    // can overflow the engine's word, which is the usual case.
    if constexpr (internal::is_counter_based_rng_v<RNGType>) {
        constexpr std::size_t substream_capacity = internal::max_substreams<RNGType>();
        if (substream_capacity != 0 && bitstrings.size() > substream_capacity) {
            QISKIT_SQD_THROW_INVALID_ARGUMENT_(
                "Too many bitstrings to key distinct random substreams for this "
                "generator; its counter word is too narrow."
            );
        }
    }

    // Correct every bitstring into a position-indexed array.  Duplicate removal
    // is done afterwards, on a single thread, in input order -- so the result is
    // independent of how the correction loop was scheduled.
    std::vector<BitstringType> corrected(bitstrings.size());

#ifdef _OPENMP
    // Parallel correction.  Each iteration touches only its own slot and its own
    // thread-local scratch and generator, so there is no contention.  With a
    // counter-based RNG the per-item stream is keyed by index, making the result
    // bit-for-bit independent of the thread count; with an ordinary RNG each
    // thread gets an independently-seeded copy (valid, but thread-count
    // dependent).  See internal/parallel-rng.hpp.
    static_assert(
        internal::is_counter_based_rng_v<RNGType> ||
            internal::is_seedable_rng_v<RNGType>,
        "Under OpenMP, recover_configurations requires an RNG that is either "
        "counter-based (set_counter accepts its counter type, e.g. "
        "std::philox_engine) or seedable "
        "(has seed()); a concept-only uniform_random_bit_generator is supported "
        "only in the serial (non-OpenMP) build."
    );
    // Derive a 64-bit base seed from the caller's generator.  Two draws XORed
    // (the second shifted into the high half) so the seed has full 64-bit
    // entropy even when the engine's result_type is only 32 bits wide.
    const std::uint64_t base_seed =
        static_cast<std::uint64_t>(rng()) ^ (static_cast<std::uint64_t>(rng()) << 32);
#pragma omp parallel
    {
        std::pair<std::vector<std::size_t>, std::vector<double>> scratch;
        // Per-thread generator.  The counter-based branch re-seeds and re-keys
        // this below (so its initial copied state is discarded); the ordinary
        // branch keeps the copy and just re-seeds it once per thread here.
        RNGType thread_rng = rng;
        if constexpr (!internal::is_counter_based_rng_v<RNGType>) {
            // Give each thread a well-separated seed.  See `thread_seed`, which
            // owns the expression so a test can assert on the same one.
            thread_rng.seed(
                static_cast<typename RNGType::result_type>(internal::thread_seed(
                    base_seed, static_cast<std::uint64_t>(omp_get_thread_num())
                ))
            );
        }
#pragma omp for
        for (std::size_t i = 0; i < bitstrings.size(); ++i) {
            if constexpr (internal::is_counter_based_rng_v<RNGType>) {
                internal::key_counter_based_rng(thread_rng, base_seed, i);
            }
            BitstringType corrected_bitstring = bitstrings[i];
            internal::_bitstring_correcting(
                corrected_bitstring, probs_table, num_elec, scratch, thread_rng
            );
            corrected[i] = std::move(corrected_bitstring);
        }
    }
#else
    std::pair<std::vector<std::size_t>, std::vector<double>> scratch;
    // This mirrors the OpenMP path above step for step, so that a serial build
    // agrees with an OpenMP one: the base seed is drawn the same way, and the
    // generator is then keyed or re-seeded exactly as a single thread would be.
    // For a counter-based engine that gives agreement at any thread count, since
    // a work item's stream depends only on its index.  For an ordinary engine it
    // gives agreement at one thread -- the case worth having, because it is the
    // reference point for debugging a parallel run -- while two or more threads
    // still differ by construction, each drawing from its own seeded copy.
    //
    // No test covers this: the two paths are selected by `_OPENMP` at compile
    // time, so no single binary can compare them.  Two builds of the *same*
    // standard library are diffed in CI instead; see the `openmp-tests` job.
    // (The sampler now consumes exactly one variate per draw, rather than
    // std::discrete_distribution's implementation-defined number, so a golden
    // value is no longer out of reach -- but it would still be pinned to
    // uniform_real_distribution's unspecified algorithm, so the diff stands.)
    const std::uint64_t base_seed =
        static_cast<std::uint64_t>(rng()) ^ (static_cast<std::uint64_t>(rng()) << 32);
    if constexpr (
        !internal::is_counter_based_rng_v<RNGType> &&
        internal::is_seedable_rng_v<RNGType>
    ) {
        // The thread id an OpenMP build would see here is 0, so this is the
        // `omp_get_thread_num() + 1` seed of that path with the id fixed at 0.
        // Seedability is required because a generator that has no `seed()` is
        // accepted only in a serial build, so there is no OpenMP output for it
        // to agree with in the first place.
        rng.seed(
            static_cast<typename RNGType::result_type>(
                base_seed + 0x9e3779b97f4a7c15ULL
            )
        );
    }
    for (std::size_t i = 0; i < bitstrings.size(); ++i) {
        if constexpr (internal::is_counter_based_rng_v<RNGType>) {
            // Keying is effectively free even though nothing here is parallel:
            // `set_counter` invalidates the engine's output buffer, and a loop
            // that draws continuously regenerates a block on its next draw
            // regardless, so the cost is moved rather than added (measured at
            // 0.05% on 100,000 bitstrings).
            internal::key_counter_based_rng(rng, base_seed, i);
        }
        BitstringType corrected_bitstring = bitstrings[i];
        internal::_bitstring_correcting(
            corrected_bitstring, probs_table, num_elec, scratch, rng
        );
        corrected[i] = std::move(corrected_bitstring);
    }
#endif

    // Remove duplicates.  Accumulate frequencies keyed by corrected bitstring,
    // then emit each distinct bitstring once in first-seen (input) order.  A
    // flat hash map (see internal/dense_map.hpp) is considerably faster than
    // std::unordered_map here, especially when duplicates are rare -- the common
    // case, since correction seldom maps distinct inputs to the same output.
    // Reserve up front: the number of distinct bitstrings is at most the number
    // of inputs, and close to it when collisions are rare.
    internal::dense_map<BitstringType, double> corrected_dict;
    corrected_dict.reserve(corrected.size());
    for (std::size_t i = 0; i < corrected.size(); ++i) {
        corrected_dict[corrected[i]] += probabilities[i];
    }

    BitstringVectorType bitstrings_out;
    WeightVectorType freqs_out;
    bitstrings_out.reserve(corrected_dict.size());
    freqs_out.reserve(corrected_dict.size());
    for (std::size_t i = 0; i < corrected.size(); ++i) {
        auto it = corrected_dict.find(corrected[i]);
        if (it != corrected_dict.end()) {
            bitstrings_out.emplace_back(it->first);
            freqs_out.push_back(it->second);
            corrected_dict.erase(it); // ensures each distinct bitstring emitted once
        }
    }

    // Normalize the frequencies
    internal::_normalize(freqs_out);

    return {bitstrings_out, freqs_out};
}

} // namespace internal

/// Count, for each bitstring, the bit flips that `recover_configurations()`
/// would have to choose uniformly at random rather than guided by the average
/// orbital occupancies.
///
/// `recover_configurations()` corrects each spin species of a bitstring by
/// flipping bits that hold the value to be flipped, choosing them by a weight
/// derived from `avg_occupancies`.  Some of those weights are exactly zero: that
/// of flipping a 0 in an orbital whose average occupancy is 0 (e.g., a qubit
/// that read 0 in every shot), and that of flipping a 1 in an orbital whose
/// average occupancy is 1.  A bit with weight zero is never chosen while an
/// eligible bit with positive weight remains.  If a spin species needs more
/// flips than it has eligible bits with positive weight, every such bit is
/// flipped and the remaining flips are chosen uniformly at random among the
/// zero-weight eligible bits.
///
/// This function returns the number of those uniformly chosen flips, summed
/// over both spin species, without sampling anything.  It takes the same
/// arguments as `recover_configurations()` (other than `probabilities` and
/// `rng`), so a caller can check whether, and how much, uniform filling will
/// occur before running configuration recovery:
///
/// @code
/// const auto counts = num_uniform_flips(bitstrings, avg_occupancies, num_elec);
/// if (std::any_of(counts.begin(), counts.end(), [](auto n) { return n != 0; })) {
///     // e.g., warn, or discard the affected bitstrings
/// }
/// @endcode
///
/// @param[in] bitstrings A container (e.g., `std::vector`) of bitstrings.
/// @param[in] avg_occupancies Size-2 `std::array` of `std::vector<double>`s holding the
///     mean occupancy of the spin-up and spin-down orbitals, respectively.  Each
///     vector's size must be half the size of a single bitstring.
/// @param[in] num_elec Size-2 `std::array` containing the number of spin-up and
///     spin-down electrons in the system, respectively.
///
/// @tparam BitstringVectorType Type of `bitstrings`, compatible with
///     `std::vector<boost::dynamic_bitset<>>`.
///
/// @return A `std::vector` parallel to `bitstrings`, holding the number of flips
///     that would be chosen uniformly for each.  Every entry is zero exactly
///     when configuration recovery is guided entirely by the occupancies.
template <typename BitstringVectorType>
[[nodiscard]] std::vector<std::uint64_t> num_uniform_flips(
    const BitstringVectorType &bitstrings,
    const std::array<std::vector<double>, 2> &avg_occupancies,
    std::array<std::uint64_t, 2> num_elec
)
{
    return internal::_num_uniform_flips_all<2>(bitstrings, avg_occupancies, num_elec);
}

/// Count, for each bitstring of a single species of particle (e.g., spinless
/// fermions), the bit flips that `recover_configurations()` would have to choose
/// uniformly at random rather than guided by the average orbital occupancies.
///
/// This is the counterpart of the overload above for the spinless overload of
/// `recover_configurations()`; see there for details.
///
/// @param[in] bitstrings A container (e.g., `std::vector`) of bitstrings.
/// @param[in] avg_occupancies The mean occupancy of each orbital.  Its size must
///     equal the size of a single bitstring.
/// @param[in] num_particles The number of particles in the system.
///
/// @tparam BitstringVectorType Type of `bitstrings`, compatible with
///     `std::vector<boost::dynamic_bitset<>>`.
///
/// @return A `std::vector` parallel to `bitstrings`, holding the number of flips
///     that would be chosen uniformly for each.
template <typename BitstringVectorType>
[[nodiscard]] std::vector<std::uint64_t> num_uniform_flips(
    const BitstringVectorType &bitstrings, const std::vector<double> &avg_occupancies,
    std::uint64_t num_particles
)
{
    return internal::_num_uniform_flips_all<1>(
        bitstrings, {avg_occupancies}, {num_particles}
    );
}

/// Refine bitstrings based on average orbital occupancy and a target
/// Hamming weight.
///
/// Each bitstring whose spin-up or spin-down Hamming weight differs from the
/// target is corrected by flipping bits, chosen by weights derived from
/// `avg_occupancies`.  Corrected bitstrings that coincide are merged, and their
/// probabilities summed.  If a spin species needs more flips than it has
/// eligible bits with a positive weight, the remaining flips are chosen
/// uniformly at random, so every output has the target Hamming weight.  Use
/// `num_uniform_flips()` to find out in advance whether this will happen.
///
/// When compiled with OpenMP enabled, the per-bitstring correction runs in
/// parallel.  In that case `rng` is used to seed independent per-work-item
/// random streams rather than being drawn from sequentially, so the numerical
/// output differs from a purely sequential run.  The degree of reproducibility
/// depends on the generator:
///
///   - A counter-based engine (one whose `set_counter` accepts its counter
///     type, such as the C++26 `std::philox_engine`) is keyed by bitstring
///     index, so the result -- including the order of the returned vectors --
///     is identical for any number of threads.
///   - Any other engine must be seedable (have `seed()`); each thread then uses
///     an independently seeded copy.  Results are valid but depend on the
///     thread count.  A generator that is neither counter-based nor seedable is
///     rejected at compile time under OpenMP (it remains usable in a serial
///     build).
///
/// `rng` is left in a substantially different state than a purely sequential
/// implementation would leave it, in *both* builds: this function draws from it
/// to derive a base seed and then re-seeds it (and, for a counter-based engine,
/// re-keys it per work item), so it is not merely advanced by the number of
/// values consumed.  Callers who continue to draw from the same generator
/// afterwards should not assume any particular number of values was consumed.
///
/// @param[in] bitstrings A container (e.g., `std::vector`) of bitstrings.
/// @param[in] probabilities A 1D array specifying a probability distribution over
///     the bitstrings.  Must contain the same number of elements as `bitstrings`.
/// @param[in] avg_occupancies Size-2 `std::array` of `std::vector<double>`s holding the
///     mean occupancy of the spin-up and spin-down orbitals, respectively.  Each
///     vector's size must be half the size of a single bitstring.
/// @param[in] num_elec Size-2 `std::array` containing the number of spin-up and
///     spin-down electrons in the system, respectively.
/// @param[in,out] rng Random number generator.
///
/// @tparam BitstringVectorType Type of `bitstrings`, compatible with
///     `std::vector<boost::dynamic_bitset<>>`.
/// @tparam WeightVectorType Type of `weights`, compatible with `std::vector<double>`.
/// @tparam RNGType Type of random number generator.
///
/// @return A refined `std::vector` of unique bitstrings and a parallel, updated
///     probability array.
template <
    typename BitstringVectorType, typename WeightVectorType,
    QISKIT_SQD_CONCEPT_RNG_(RNGType)
>
[[nodiscard]] std::pair<BitstringVectorType, WeightVectorType> recover_configurations(
    const BitstringVectorType &bitstrings, const WeightVectorType &probabilities,
    const std::array<std::vector<double>, 2> &avg_occupancies,
    std::array<std::uint64_t, 2> num_elec, RNGType &rng
)
{
    return internal::_recover_configurations<2, BitstringVectorType, WeightVectorType>(
        bitstrings, probabilities, avg_occupancies, num_elec, rng
    );
}

/// Refine bitstrings of a single species of particle (e.g., spinless fermions)
/// based on average orbital occupancy and a target Hamming weight.
///
/// Unlike the overload above, which conserves the number of spin-up and
/// spin-down electrons separately, this overload conserves only the total
/// number of particles.  Flips that cannot be chosen by weight are chosen
/// uniformly, as in the overload above (see `num_uniform_flips()`).  Its behavior
/// under OpenMP is the same as that of the overload above.
///
/// @param[in] bitstrings A container (e.g., `std::vector`) of bitstrings.
/// @param[in] probabilities A 1D array specifying a probability distribution over
///     the bitstrings.  Must contain the same number of elements as `bitstrings`.
/// @param[in] avg_occupancies The mean occupancy of each orbital.  Its size must
///     equal the size of a single bitstring.  `avg_occupancies[j]` is the
///     occupancy of the orbital stored in bit `j` of each bitstring, i.e.
///     `bitstring[j]`, where bit 0 is the least-significant bit (the rightmost
///     one when the bitstring is written out).
/// @param[in] num_particles The number of particles in the system.
/// @param[in,out] rng Random number generator.
///
/// @tparam BitstringVectorType Type of `bitstrings`, compatible with
///     `std::vector<boost::dynamic_bitset<>>`.
/// @tparam WeightVectorType Type of `weights`, compatible with `std::vector<double>`.
/// @tparam RNGType Type of random number generator.
///
/// @return A refined `std::vector` of unique bitstrings and a parallel, updated
///     probability array.
template <
    typename BitstringVectorType, typename WeightVectorType,
    QISKIT_SQD_CONCEPT_RNG_(RNGType)
>
[[nodiscard]] std::pair<BitstringVectorType, WeightVectorType> recover_configurations(
    const BitstringVectorType &bitstrings, const WeightVectorType &probabilities,
    const std::vector<double> &avg_occupancies, std::uint64_t num_particles,
    RNGType &rng
)
{
    return internal::_recover_configurations<1, BitstringVectorType, WeightVectorType>(
        bitstrings, probabilities, {avg_occupancies}, {num_particles}, rng
    );
}

} // namespace sqd

} // namespace Qiskit

#endif // QISKIT_SQD_CONFIGURATION_RECOVERY_HPP_
