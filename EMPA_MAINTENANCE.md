# EMPA compatibility line

The app submits the interactive `siesta.recovery` workflow. It allows five
walltime resubmissions across the whole run. Scientific error handlers keep
their own iteration budget. A scheduler walltime or SIESTA's explicit
`OUT_OF_TIME` message takes precedence over incomplete XML and incidental
convergence warnings. An unhandled failure or excepted child pauses immediately.
An explicitly killed child terminates the workflow.

A walltime restart starts the optimizer from the complete retrieved XV cell
and coordinates, preserving site order, kinds, periodicity and constraints.
The optimizer starts a new trajectory segment. The DM supplies an electronic
initial guess and the SCF convergence criteria still apply. If the current DM
is absent, the workflow searches earlier direct CalcJobs in reverse order.
It requires the same electronic inputs, computer, prefix, kind and site order,
periodicity and cell (within 1e-6 Å). It checks the binary DM header, sparsity
record and expected file size with Python 3 on the calculation computer.
When no compatible file is available it runs a fresh SCF at the latest XV.
The new CalcJob links to the XV structure and the donor RemoteData separately.

At the walltime limit, each explicit `verdi process play` permits one further
submission. A missing or invalid XV requires a new run with a selected
structure. A present but unreadable or malformed current DM pauses for
inspection and is checked again on play.

This fork starts at upstream `develop` commit
`76d04250504638d8edc88a2f915690af9ff3796b`. It preserves the upstream licence,
authorship, citation guidance, Python module paths and AiiDA entry points.
The maintained target chosen on December 8, 2026 is Python 3.12 and AiiDA
2.9.4. The original immutable upstream releases retain their original scope.
The new minimum versions express that support decision, not a demonstrated
failure of every earlier interpreter or AiiDA release.

The focused changes provide isolated SQLite test fixtures, adapt the sisl zeta
property while preserving the historical `Z` metadata key, and allow each
submission to supply its own protocol registry. The latter is optional: the
original file/environment-based API remains available. Supplying an explicit
registry copies its data and does not write installed YAML or global environment
variables. No convergence defaults, spin settings or relaxation algorithms are
changed by that API.

Tests compare quantum labels, occupation and sampled radial functions against
the source ION reader. Native checks use fixed silicon PSF and PSML fixtures,
compare one and two MPI ranks, and run the actual `SiestaBaseWorkChain` in
independent SQLite storage. They do not access a user's live AiiDA profile.

The adapter retains the spherical orbital returned by the ION reader. With
sisl 0.20, reconstructing it from samples changed the first Si 3s cutoff from
3.156554 to 3.090100 Å. The regression checks all 98 orbitals in six distinct
ION fixtures, including exact cutoff, radial grid and radial values.

Upstream's pending
[restart-input PR](https://github.com/siesta-project/aiida_siesta_plugin/pull/131)
and [parser-exit-code PR](https://github.com/siesta-project/aiida_siesta_plugin/pull/132)
are separate contributions. This compatibility line does not duplicate or
implicitly adopt those changes. Once qualified in the EMPA application stack,
the focused changes can be proposed to the upstream maintainers with their tests.
