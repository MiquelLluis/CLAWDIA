"""Generate the clean and noise-injected SPAMS waveform fixtures.

The waveform and injection recipe follows the original data-generation notebook.
https://github.com/MiquelLluis/CLAWDIA/blob/b6719f2f6e25803b181936ed09c32ae4ae471c50/tests/Data%20generation%20%28outdated%20API%20calls%29.ipynb

Command-line usage
------------------
python generate_training_data.py [--output-dir DIRECTORY]

--output-dir DIRECTORY
    Destination for both archives; defaults to this script's directory.
    Missing directories are created and existing archives are **OVERWRITTEN**.

Inputs
------
Relative input paths are resolved beside this script.

generate_training_data.json
    Settings for waveform synthesis, background noise, and injections,
    including the path to the noise PSD and the random seeds.
noise_psd.txt
    Default Einstein Telescope noise power spectral density (PSD). The two
    columns give frequency in Hz and the corresponding PSD.

Outputs
-------
strains_clean.npz
    Peak-normalised, right-padded waveforms grouped in configuration class
    order. ``wave_pos`` gives the first nonzero sample and the exclusive end
    of the nonzero region for each row.
strains_injected.npz
    Peak-normalised injections in waveform, SNR, and repetition order.
    ``lengths`` gives each injected waveform's length before right-padding
    to the longest injection.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy import interpolate, signal

CONFIG_PATH = Path(__file__).resolve().with_suffix(".json")
DATA_DIR = CONFIG_PATH.parent


def _normalise_rows(strains):
    """Scale each row to unit peak amplitude."""
    peaks = np.max(np.abs(strains), axis=1, keepdims=True)
    if not np.all(np.isfinite(peaks) & (peaks > 0)):
        raise ValueError("Strains must have finite, nonzero peak amplitudes.")
    return strains / peaks


def _background_noise(psd, fs, length, freq_cutoff, random_seed):
    """Generate coloured Gaussian noise using the original notebook's method."""
    # The original sampler draws the real and imaginary parts separately,
    # over the grid ending just below Nyquist. Including that bin would
    # shift the imaginary-part random draws as well as adding a component.
    n_bins = length // 2
    nyquist = fs // 2
    freqs = np.arange(n_bins) * (nyquist / n_bins)
    power = psd(freqs)
    power[freqs < freq_cutoff] = 0
    scale = np.sqrt(length * fs * power) / 2
    rng = np.random.default_rng(random_seed)
    spectrum = scale * rng.normal(size=n_bins) + 1j * scale * rng.normal(size=n_bins)
    return np.fft.irfft(spectrum, n=length)


def _injection_snr(strain, psd_freqs, psd_power, fs, window):
    """Use the original SNR bin selection and PSD interpolation."""
    at = 1 / fs
    window = signal.get_window(window, len(strain))
    spectrum = np.fft.rfft(strain * window)
    freqs = np.fft.rfftfreq(len(strain), d=at)
    # The original calculation uses the frequency bounds directly,
    # with an exclusive upper bound at Nyquist.
    lo, hi = np.searchsorted(freqs, psd_freqs[[0, -1]])
    power = interpolate.interp1d(psd_freqs, psd_power)(freqs[lo:hi])
    weighted_power = np.sum(np.abs(spectrum[lo:hi]) ** 2 / power)
    return np.sqrt(4 * at**2 * freqs[1] * weighted_power)


def _inject_noise(strains, lengths, fs, noise_cfg, cfg):
    """Pad and high-pass filter the clean waveforms before adding noise."""
    psd_data = np.loadtxt(DATA_DIR / noise_cfg["psd"], unpack=True)
    psd = interpolate.make_interp_spline(*psd_data, k=2)
    cutoff = noise_cfg["freq_cutoff"]
    noise = _background_noise(
        psd, fs, noise_cfg["length"], cutoff, noise_cfg["random_seed"],
    )
    psd_freqs = np.linspace(cutoff, fs // 2, 2 * fs)
    psd_power = psd(psd_freqs)
    sos = signal.butter(
        cfg["freq_butter_order"], cutoff, btype="highpass", fs=fs, output="sos",
    )
    window = tuple(cfg["snr_window"])
    rng = np.random.default_rng(cfg["random_seed"])
    snrs = np.atleast_1d(cfg["snr"])
    injections = []
    for strain, length in zip(strains, lengths):
        padded = np.pad(strain[:length], cfg["pad"])
        filtered = signal.sosfiltfilt(sos, padded)
        measured_snr = _injection_snr(filtered, psd_freqs, psd_power, fs, window)
        max_start = len(noise) - len(filtered)
        if max_start < 0 or (max_start == 0 and cfg["randomize_noise"]):
            raise ValueError("The noise realisation is too short for the padded waveforms.")
        for snr, _ in product(snrs, range(cfg["injections_per_snr"])):
            start = rng.integers(0, max_start) if cfg["randomize_noise"] else 0
            segment = noise[start:start + len(filtered)]
            injections.append(filtered * (snr / measured_snr) + segment)

    injected_lengths = np.array([len(strain) for strain in injections], dtype=np.int64)
    injected = np.zeros((len(injections), injected_lengths.max()))
    for row, strain in zip(injected, injections):
        row[:len(strain)] = strain
    return _normalise_rows(injected), injected_lengths


def generate_training_data(output_dir):
    """Build both waveform archives before writing either one."""
    from gwadama import SyntheticWaves

    with CONFIG_PATH.open(encoding="utf-8") as config:
        cfg = json.load(config)

    dataset = SyntheticWaves(**cfg["clean"])
    strains, lengths = dataset.get_strains_array(length=cfg["clean"]["max_length"])
    clean = _normalise_rows(strains)
    nonzero = clean != 0
    wave_pos = np.column_stack((
        nonzero.argmax(axis=1),
        clean.shape[1] - nonzero[:, ::-1].argmax(axis=1),
    )).astype(np.int64)

    injected, injected_lengths = _inject_noise(
        strains, lengths, cfg["clean"]["fs"], cfg["noise"], cfg["injections"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "strains_clean.npz", strains=clean, wave_pos=wave_pos)
    np.savez_compressed(
        output_dir / "strains_injected.npz", strains=injected, lengths=injected_lengths,
    )

    print(f"Generated clean and noise-injected training data in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DATA_DIR,
        help="Destination for both archives (default: this script's directory).",
    )
    generate_training_data(parser.parse_args().output_dir)
