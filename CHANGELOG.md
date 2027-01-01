# Changelog

## [Unreleased]

### Breaking changes

- Pass `lambda1` and `n_iter` to every `DictionarySpams.train()` call.
  The constructor no longer accepts them as arguments.
- `same_population` replaces `warm_start`, and is required on every retraining
  call. Pass `True` to continue with the same population or `False` to adapt
  to a new one. Retraining always starts from the current atoms.
  By default, solver statistics are reused only when a saved model and
  training history are available, the population is the same and the learning
  settings match the latest record. If you supply a model at initialisation
  or load an older archive without history, pass `reuse_model=True` to reuse
  its statistics. Use `reuse_model=False` to force fresh statistics.
- `n_iter`, `n_train` and `t_train` report the latest successful call.
  Timed training now records actual elapsed seconds and completed iterations.

### Added

- SPAMS dictionaries save a `training_history` list in archive format 2.
  Each entry records the training set identifier, regularisation, solver settings,
  state reuse and measurements. Supply `train_set_id` to skip automatic
  hashing. Use `reset()` to restore the initial atoms and clear the history.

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
