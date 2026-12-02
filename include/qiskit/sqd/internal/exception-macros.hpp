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

#ifndef QISKIT_SQD_INTERNAL_EXCEPTION_MACROS_HPP_
#define QISKIT_SQD_INTERNAL_EXCEPTION_MACROS_HPP_

#include <exception>
#include <iostream>
#include <stdexcept>

// QKA_SQD_DISABLE_EXCEPTIONS is the deprecated spelling, which is honored only
// when the new one is not defined.
#ifdef QKA_SQD_DISABLE_EXCEPTIONS
// #warning is standard only since C++23; MSVC uses #pragma message instead.
// clang-format off
#if defined(_MSC_VER) && !defined(__clang__)
#pragma message("warning: QKA_SQD_DISABLE_EXCEPTIONS is deprecated and will be removed no sooner than qiskit-sqd-hpc 0.2.0.  Define QISKIT_SQD_DISABLE_EXCEPTIONS instead.")
#else
#warning "QKA_SQD_DISABLE_EXCEPTIONS is deprecated and will be removed no sooner than qiskit-sqd-hpc 0.2.0.  Define QISKIT_SQD_DISABLE_EXCEPTIONS instead."
#endif
// clang-format on
#ifndef QISKIT_SQD_DISABLE_EXCEPTIONS
#define QISKIT_SQD_DISABLE_EXCEPTIONS QKA_SQD_DISABLE_EXCEPTIONS
#endif
#endif

#define QISKIT_SQD_NO_EXCEPTION_PREFIX_ "[qiskit-sqd-hpc] "
#define QISKIT_SQD_NO_EXCEPTION_SUFFIX_ "\nCalling std::terminate()."

#if QISKIT_SQD_DISABLE_EXCEPTIONS
#define QISKIT_SQD_THROW_INVALID_ARGUMENT_(message)                                    \
    do {                                                                               \
        std::cerr << QISKIT_SQD_NO_EXCEPTION_PREFIX_                                   \
                  << "Invalid argument: " << (message)                                 \
                  << QISKIT_SQD_NO_EXCEPTION_SUFFIX_ << std::endl;                     \
        std::terminate();                                                              \
    } while (0)
#define QISKIT_SQD_THROW_RUNTIME_ERROR_(message)                                       \
    do {                                                                               \
        std::cerr << QISKIT_SQD_NO_EXCEPTION_PREFIX_                                   \
                  << "Runtime error : " << (message)                                   \
                  << QISKIT_SQD_NO_EXCEPTION_SUFFIX_ << std::endl;                     \
        std::terminate();                                                              \
    } while (0)
#else
#define QISKIT_SQD_THROW_INVALID_ARGUMENT_(message) throw std::invalid_argument(message)
#define QISKIT_SQD_THROW_RUNTIME_ERROR_(message) throw std::runtime_error(message)
#endif // QISKIT_SQD_DISABLE_EXCEPTIONS

#endif // QISKIT_SQD_INTERNAL_EXCEPTION_MACROS_HPP_
