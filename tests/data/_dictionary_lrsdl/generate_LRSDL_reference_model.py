"""Generate the LRSDL populations, model, and predictions for the reference tests.

The benchmark uses synthetic sine waves grouped into classes by frequency band.
The reference tests load the saved populations to check seeded training and
classification against the archived results.

Command-line usage
------------------
python generate_LRSDL_reference_model.py [--output-dir DIRECTORY]

--output-dir DIRECTORY
    Destination for the three reference files. Defaults to this script's
    directory. The script creates missing directories and overwrites existing
    reference files. Use a separate directory to generate candidates for review.
-h, --help
    Show this documentation and the available options, then exit.

Inputs
------
generate_LRSDL_reference_model.json
    Generation settings and reference filenames.

Outputs
-------
populations
    A NumPy archive with the training, validation, and test signal arrays
    and their shared labels in row order.
model
    The trained dictionary and its training state. The seeded training test
    compares the newly trained atoms with this model.
predictions
    Two columns containing the predicted class label and loss for each signal
    in the held-out test population, in input order.

Workflow
--------
Read the configuration and draw the training, validation, and test populations
in that order from one seeded random generator. Train the dictionary on the first
population, report accuracy on the second and third, and save the three
populations, the trained model, and the predictions and losses for the third
population.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from clawdia.dictionaries import DictionaryLRSDL

CONFIG_PATH = Path(__file__).resolve().with_suffix(".json")


def generate_populations(
    *, random_seed, samples_per_class, features_per_signal, time_range, frequency_bands
):
    """Reproduce the training, validation and test populations of the references."""
    rng = np.random.default_rng(random_seed)
    times = np.linspace(*time_range, num=features_per_signal)
    labels = np.repeat(np.arange(1, len(frequency_bands) + 1), samples_per_class)

    def draw_population():
        return np.array(
            [
                np.sin(rng.uniform(low, high) * 2 * np.pi * times)
                for low, high in frequency_bands
                for _ in range(samples_per_class)
            ]
        )

    # The archived test population is the third draw from the same RNG.
    training = draw_population()
    validation = draw_population()
    test = draw_population()
    return training, validation, test, labels


def generate_reference_model(output_dir=CONFIG_PATH.parent):
    """Save the populations, trained model, and held-out predictions and losses."""
    with CONFIG_PATH.open(encoding="utf-8") as config:
        cfg = json.load(config)

    training, validation, test, labels = generate_populations(**cfg["population"])

    model = DictionaryLRSDL(**cfg["initialisation"])
    model.train(training, y_true=labels, **cfg["training"])
    print(model)

    validation_predictions, _ = model.predict(validation, **cfg["prediction"])
    print(f"Accuracy VALIDATION: {np.mean(validation_predictions == labels):.3f}")

    predictions, losses = model.predict(test, **cfg["prediction"])
    print(f"Accuracy TEST:       {np.mean(predictions == labels):.3f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    populations_path = output_dir / cfg["files"]["populations"]
    model_path = output_dir / cfg["files"]["model"]
    results_path = output_dir / cfg["files"]["predictions"]
    np.savez_compressed(
        populations_path,
        training=training,
        validation=validation,
        test=test,
        labels=labels,
    )
    model.save(str(model_path))
    np.savetxt(results_path, np.column_stack((predictions, losses)))

    print(f"Populations saved to: {populations_path}")
    print(f"Model saved to: {model_path}")
    print(f"Test results saved to: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CONFIG_PATH.parent,
        help="Destination for reference files (default: this script's directory).",
    )
    generate_reference_model(parser.parse_args().output_dir)
