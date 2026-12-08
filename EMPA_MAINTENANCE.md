# EMPA compatibility line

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

The radial-cutoff conversion is still under scientific review. With sisl 0.20,
the original reconstruction can shrink the cutoff even though the zeta property
is read correctly. The identity regression and three historical PAO tests expose
this difference. The proposed follow-up preserves the original spherical orbital
instead of reconstructing it; it is not part of the applied compatibility change
until that scientific decision is approved. This development line is not ready
for release while those checks fail.

Upstream's pending
[restart-input PR](https://github.com/siesta-project/aiida_siesta_plugin/pull/131)
and [parser-exit-code PR](https://github.com/siesta-project/aiida_siesta_plugin/pull/132)
are separate contributions. This compatibility line does not duplicate or
implicitly adopt those changes. Once qualified in the EMPA application stack,
the focused changes can be proposed to the upstream maintainers with their tests.
