======================
Configuration recovery
======================

Functions
=========

This library provides public functions for performing configuration recovery, for systems of spin-up and spin-down electrons and for systems of a single species of particle (e.g., spinless fermions).  By default, the bits to flip are chosen according to the average orbital occupancies:

.. doxygenfunction:: Qiskit::sqd::recover_configurations(const BitstringVectorType &, const WeightVectorType &, const std::array<std::vector<double>, 2> &, std::array<std::uint64_t, 2>, RNGType &)
.. doxygenfunction:: Qiskit::sqd::recover_configurations(const BitstringVectorType &, const WeightVectorType &, const std::vector<double> &, std::uint64_t, RNGType &)

For systems of spin-up and spin-down electrons, the weights for flipping each bit can alternatively be specified directly with a :cpp:class:`Qiskit::sqd::FlipProbabilityTable`:

.. doxygenfunction:: Qiskit::sqd::recover_configurations(const BitstringVectorType &, const WeightVectorType &, const FlipProbabilityTable &, std::array<std::uint64_t, 2>, RNGType &)

The default table can be obtained, for inspection or modification, with:

.. doxygenfunction:: Qiskit::sqd::flip_probabilities_from_occupancies

Classes
=======

.. doxygenclass:: Qiskit::sqd::FlipProbabilityTable
   :members:
