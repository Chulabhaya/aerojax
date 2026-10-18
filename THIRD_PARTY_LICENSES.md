# Third-party attribution

AeroJAX derives from Mathias Lechner's Gigastep under the MIT license retained in
`LICENSE`. The restored environment and scenario implementation comes from the
MARS submission and the repository's `v1.0.0` paper tag.

The original scripted controller calculations in `aerojax/policies/heuristic.py`
were extracted from `Mava/mava/wrappers/aerojax.py` in the MARS submission.
That source carries Copyright 2022 InstaDeep Ltd. and the Apache License 2.0.
The original notice is retained, and the complete license is included in
`LICENSES/Apache-2.0.txt`.

The frozen wrapper source under `tests/reference` retains the same notice and
license. Those fixtures are regression references and are not installed as runtime
modules. Other frozen reference sources retain AeroJAX's MIT license.
