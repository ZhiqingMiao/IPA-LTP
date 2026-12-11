# Third-party notices

`ipa_ltp/network/` contains the frozen InforMTP architecture used by IPA-LTP. It derives from InforMTP (https://github.com/poem-flower/InforMTP) and Informer2020 (https://github.com/zhouhaoyi/Informer2020). Informer is licensed under Apache-2.0; its full license is retained at `ipa_ltp/network/LICENSE`. Adaptations include the joint filtering/prediction sequence output and the paper-specific forward interface. These files are not represented as exclusively original MIT code. Upstream authors retain their rights.

Our IPA-LTP interface, data-preparation additions and documentation are distributed under the root MIT license. Frozen checkpoints are provided for reproducing IPA-LTP; the network's upstream notices remain applicable.

NASA Northern California TRACON raw archives are obtained by users from the upstream source. We distribute record-selection metadata and preprocessing code, not raw flight records. See `data/tracon/README.md`.
