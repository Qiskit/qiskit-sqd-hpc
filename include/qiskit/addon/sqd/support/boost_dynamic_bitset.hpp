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

#ifndef QISKIT_ADDON_SQD_SUPPORT_BOOST_DYNAMIC_BITSET_HPP_
#define QISKIT_ADDON_SQD_SUPPORT_BOOST_DYNAMIC_BITSET_HPP_

// #warning is standard only since C++23; MSVC uses #pragma message instead.
// clang-format off
#if defined(_MSC_VER) && !defined(__clang__)
#pragma message("warning: qiskit/addon/sqd/support/boost_dynamic_bitset.hpp is deprecated and will be removed no sooner than qiskit-sqd-hpc 0.2.0.  Include qiskit/sqd/support/boost_dynamic_bitset.hpp and use namespace Qiskit::sqd instead.")
#else
#warning "qiskit/addon/sqd/support/boost_dynamic_bitset.hpp is deprecated and will be removed no sooner than qiskit-sqd-hpc 0.2.0.  Include qiskit/sqd/support/boost_dynamic_bitset.hpp and use namespace Qiskit::sqd instead."
#endif
// clang-format on

#include "qiskit/sqd/support/boost_dynamic_bitset.hpp"

namespace Qiskit
{
namespace addon
{
namespace sqd = ::Qiskit::sqd;
} // namespace addon
} // namespace Qiskit

#endif // QISKIT_ADDON_SQD_SUPPORT_BOOST_DYNAMIC_BITSET_HPP_
