======================
Configuration recovery
======================

Functions
=========

This library provides a public function for performing configuration recovery, with one overload for systems of spin-up and spin-down electrons and another for systems of a single species of particle (e.g., spinless fermions):

.. doxygenfunction:: Qiskit::sqd::recover_configurations(const BitstringVectorType &, const WeightVectorType &, const std::array<std::vector<double>, 2> &, std::array<std::uint64_t, 2>, RNGType &)
.. doxygenfunction:: Qiskit::sqd::recover_configurations(const BitstringVectorType &, const WeightVectorType &, const std::vector<double> &, std::uint64_t, RNGType &)

A bit whose flip weight is zero is chosen only when too few bits with a positive weight are eligible, in which case the remaining flips are chosen uniformly.  Whether, and how often, that will happen can be checked before calling ``recover_configurations``:

.. doxygenfunction:: Qiskit::sqd::num_uniform_flips(const BitstringVectorType &, const std::array<std::vector<double>, 2> &, std::array<std::uint64_t, 2>)
.. doxygenfunction:: Qiskit::sqd::num_uniform_flips(const BitstringVectorType &, const std::vector<double> &, std::uint64_t)
