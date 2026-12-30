# Changelog

## [Unreleased]

## [0.5.1] - 2026-12-30

Corrects several scientific results from v0.5.0.
If you compare results across versions, recompute the affected metrics and reconstructions.

### Scientific corrections

- Fixed an extra division by the sample count in MSE and corrected the FFT scaling of the noise-weighted inner product and SNR.
- Waveform match now maximises over both phase and sample lag. Inverse match also returns the correct lag when requested.
- SPAMS reconstruction now
    - uses the signal's sampling interval when computing overlap loss,
    - returns the best reconstruction found during optimisation, and
    - preserves signal length.
- Corrected pipeline axis handling and window normalisation in partial minibatches. LRSDL prediction now preserves the input data.

### Other fixes

- Fixed patch extraction at the right boundary and prevented infinite loops on all-zero windows.
- Fixed dictionary state restoration after loading and rejected SPAMS warm starts without a previous training run.
- Fixed DICTOL imports in fresh installations and updated the documentation and citation metadata.
