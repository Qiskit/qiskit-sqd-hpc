======================
Configuration recovery
======================

Functions
=========

This library provides a public function for performing configuration recovery:

.. doxygenfunction:: Qiskit::sqd::recover_configurations

A bit whose flip weight is zero is chosen only when too few bits with a positive weight are eligible, in which case the remaining flips are chosen uniformly.  Whether, and how often, that will happen can be checked before calling ``recover_configurations``:

.. doxygenfunction:: Qiskit::sqd::num_uniform_flips
