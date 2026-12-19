import numpy as np
import pytest

from clawdia import lib


def test_abs_normalise_in_place_by_axis():
    values = np.array([[0.0, -2.0, 1.0], [0.0, 0.0, 0.0]])
    result = lib.abs_normalise(values, axis=1)

    assert result is None
    np.testing.assert_array_equal(values, [[0.0, -1.0, 0.5], [0.0, 0.0, 0.0]])


def test_l2_normalise_in_place_by_axis():
    values = np.array([[3.0, 4.0], [0.0, 0.0]])
    lib.l2_normalise(values, axis=1)
    np.testing.assert_allclose(
        values, [[0.6, 0.8], [0.0, 0.0]], rtol=1e-12, atol=1e-12
    )


def test_confusion_percent_int_uses_largest_remainder_and_stable_ties():
    counts = np.array([[1, 1, 1], [1, 2, 3], [0, 0, 0]])
    expected = np.array([[34, 33, 33], [17, 33, 50], [0, 0, 0]])
    percentages = lib.confusion_percent_int(counts)

    np.testing.assert_array_equal(percentages, expected)
    np.testing.assert_array_equal(percentages.sum(axis=1), [100, 100, 0])


@pytest.mark.parametrize(
    "counts",
    [np.ones(3), np.array([[1, -1]])],
)
def test_confusion_percent_int_rejects_invalid_counts(counts):
    with pytest.raises(ValueError):
        lib.confusion_percent_int(counts)


@pytest.mark.parametrize("nonzero_on_left", [True, False], ids=["left", "right"])
def test_semibool_bisect_finds_known_boundary(nonzero_on_left):
    """Approach an off-midpoint boundary from its nonzero side."""
    boundary = 1.3
    xtol = 1e-10
    rtol = 1e-12

    def step_function(x):
        return float(x <= boundary if nonzero_on_left else x >= boundary)

    result = lib.semibool_bisect(step_function, 0.0, 4.0, xtol=xtol, rtol=rtol)

    assert result["converged"]
    assert result["x"] == pytest.approx(boundary, rel=0, abs=xtol + rtol * abs(boundary))
    assert step_function(result["x"]) == result["f"] == 1.0


def test_semibool_bisect_reports_nonconvergence_and_bad_boundary():
    result = lib.semibool_bisect(
        lambda x: 1.0 if x <= 2.0 else 0.0, 0.0, 4.0, maxiter=1
    )
    assert not result["converged"]
    assert result["niters"] == 1

    with pytest.raises(lib.BoundaryError):
        lib.semibool_bisect(lambda x: x + 1, 0.0, 4.0)


@pytest.mark.parametrize("maxiter", [0, -1])
def test_semibool_bisect_rejects_nonpositive_iteration_limit(maxiter):
    with pytest.raises(ValueError, match="maxiter"):
        lib.semibool_bisect(lambda x: float(x <= 2.0), 0.0, 4.0, maxiter=maxiter)


class TestExtractPatches:
    """
    `extract_patches` combines consecutive and random extraction with limits,
    overlap requirements, padding, and zero-window filtering. Errors in these
    interactions can silently omit or select incorrect training data. The
    broader testing here targets distinct behaviours and known risks, rather
    than every parameter combination.
    """
    def test_consecutive_extracts_strided_windows_row_by_row(self):
        signals = np.arange(12, dtype=np.float64).reshape(2, 6)
        patches = lib.extract_patches(signals, patch_size=3, step=2)
        # fmt: off
        expected = np.array(
            [[0, 1, 2], [2, 3,  4],   # First signal
             [6, 7, 8], [8, 9, 10]],  # Second signal
            dtype=float
        )
        # fmt: on
        np.testing.assert_array_equal(patches, expected)
        assert patches.dtype == signals.dtype


    @pytest.mark.parametrize(
        "length, limits, patch_min, step, expected_starts",
        [
            # Since the signal length is fixed, it only needs to be specified
            # the expected start value of each extracted patch.
            pytest.param(7, [[2, 6]], 3, 1, [1, 2, 3], id="partial-overlap"),
            pytest.param(7, [[2, 6]], 4, 1, [2], id="full-overlap-single-window"),  # patch_min == patch_size
            pytest.param(7, [[0, 3]], 2, 1, [0, 1], id="left-signal-boundary"),
            pytest.param(7, [[4, 7]], 2, 1, [2, 3], id="right-signal-boundary"),
            pytest.param(7, [[0, 7]], 4, 1, [0, 1, 2, 3], id="full-signal-limits"),
            pytest.param(4, [[0, 4]], 4, 1, [0], id="patch-equals-signal"),
            pytest.param(7, [[3, 4]], 1, 1, [0, 1, 2, 3], id="one-sample-overlap"),
            pytest.param(7, [[2, 6]], 3, 2, [1, 3], id="last-start-on-stride-grid"),
            pytest.param(7, [[2, 6]], 3, 3, [1], id="last-start-off-stride-grid"),
        ],
    )
    def test_consecutive_limits_select_windows_with_required_overlap(
            self, length, limits, patch_min, step, expected_starts
        ):
        """Extract all eligible windows consecutively at the requested step."""
        signal = np.arange(length, dtype=float)[None, :]
        patches = lib.extract_patches(
            signal,
            patch_size=4,
            limits=limits,
            patch_min=patch_min,
            step=step,
        )
        expected = np.array(
            [np.arange(start, start + 4, dtype=float) for start in expected_starts]
        )
        np.testing.assert_array_equal(patches, expected)


    @pytest.mark.parametrize("n_patches", [None, 7], ids=["automatic", "explicit"])
    def test_consecutive_limits_count_all_windows_across_signals(
        self, n_patches,
    ):
        """Return all seven eligible windows consecutively across two signals.

        Check `n_patches` with both None and a request to the maximum select
        consecutive extraction.
        
        Also verify the rejection of requests above it.
        """
        signals = np.vstack([np.arange(7), 100 + np.arange(7)]).astype(float)
        limits = np.array([[2, 6], [0, 7]])
        expected = np.array(
            [
                [1, 2, 3, 4],
                [2, 3, 4, 5],
                [3, 4, 5, 6],
                [100, 101, 102, 103],
                [101, 102, 103, 104],
                [102, 103, 104, 105],
                [103, 104, 105, 106],
            ],
            dtype=float,
        )
        patches = lib.extract_patches(
            signals, patch_size=4, limits=limits, patch_min=3, n_patches=n_patches
        )
        np.testing.assert_array_equal(patches, expected)

        with pytest.raises(ValueError, match="maximum number of patches"):
            lib.extract_patches(
                signals, patch_size=4, limits=limits, patch_min=3, n_patches=8
            )


    @pytest.mark.parametrize("limits", [None, [[0, 7]]], ids=["without-limits", "full-signal-limits"])
    @pytest.mark.parametrize("n_patches", [None, 4], ids=["automatic", "explicit"])
    def test_consecutive_limits_keep_last_nonzero_window(self, limits, n_patches):
        """Warn about discarded patches and retain the only nonzero window."""
        signal = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        with pytest.warns(RuntimeWarning, match="Returning 1 of 4 patches.*all-zero"):
            patches = lib.extract_patches(
                signal,
                patch_size=4,
                n_patches=n_patches,
                limits=limits,
                patch_min=4,
                allow_allzeros=False,
            )
        np.testing.assert_array_equal(patches, [[0.0, 0.0, 0.0, 1.0]])


    @pytest.mark.parametrize(
        "signal, patch_min, step, expected",
        [
            # Signal shorter than `patch_size`:
            pytest.param(
                [2.0, 3.0], 2, 1, [[2, 3, 0, 0]], id="short-signal"
            ),
            # Uneven signal split (needs padding to complete the last patch):
            pytest.param(
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 3, 2,
                [[1, 2, 3, 4], [3, 4, 5, 6], [5, 6, 7, 0]],
                id="last-padded-window-meets-overlap",
            ),
            # Keep discarding patches with less original samples than `patch_min`:
            pytest.param(
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 4, 2, [[1, 2, 3, 4], [3, 4, 5, 6]],
                id="last-padded-window-has-insufficient-overlap",
            ),
        ],
    )
    def test_consecutive_limits_padding_requires_original_overlap(
            self, signal, patch_min, step, expected
        ):
        """Padding can complete a patch but cannot supply in-limit samples."""
        patches = lib.extract_patches(
            np.array(signal),
            patch_size=4,
            limits=np.array([[0, len(signal)]]),
            patch_min=patch_min,
            step=step,
            allow_padding=True,
        )
        np.testing.assert_array_equal(patches, expected)


    def test_random_limits_include_last_valid_window(
            self, monkeypatch,
        ):
        """A below-maximum random request can select the final eligible start.

        This test guards against an off-by-one error fixed in commit
        22739e28c2fb4b9ef04d51236e32bcdaabbbeb44.
        We verify that the final valid window can still be drawn for random
        extraction. To make this deterministic, we replace random selection
        with a forced choice of the last offered index.
        """
        class LastIndexGenerator:
            def integers(self, low, high):
                return high - 1

        monkeypatch.setattr(lib.np.random, "Generator", lambda _: LastIndexGenerator())

        patches = lib.extract_patches(
            np.arange(7, dtype=float),
            patch_size=4,
            limits=np.array([[2, 6]]),
            patch_min=3,
            n_patches=1,
        )
        np.testing.assert_array_equal(patches, [[3, 4, 5, 6]])


    def test_consecutive_truncates_with_warning(self):
        signal = np.arange(8, dtype=float)
        with pytest.warns(RuntimeWarning, match="last 1 bins"):
            patches = lib.extract_patches(signal, patch_size=3, step=2)
        np.testing.assert_array_equal(
            patches, [[0, 1, 2], [2, 3, 4], [4, 5, 6]]
        )


    def test_consecutive_padding_covers_last_sample_exactly(self):
        signal = np.arange(8, dtype=float)
        patches = lib.extract_patches(
            signal, patch_size=3, step=2, allow_padding=True
        )
        np.testing.assert_array_equal(
            patches, [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 0]]
        )


    def test_consecutive_padding_supports_short_signals(self):
        patches = lib.extract_patches(
            np.array([2.0, 3.0]), patch_size=4, allow_padding=True
        )
        np.testing.assert_array_equal(patches, [[2.0, 3.0, 0.0, 0.0]])


    def test_random_is_seeded(self):
        """Use the caller's seed to select reproducible, eligible windows."""
        signal = np.arange(20, dtype=float)
        patch_size, n_patches = 4, 5
        first, same_seed, different_seed = (
            lib.extract_patches(
                signal, patch_size=patch_size, n_patches=n_patches, random_state=seed
            )
            for seed in (42, 42, 17)
        )
        allowed = {
            tuple(signal[start:start + patch_size])
            for start in range(len(signal) - patch_size + 1)
        }

        for patches in (first, different_seed):
            assert patches.shape == (n_patches, patch_size)
            assert all(tuple(patch) in allowed for patch in patches)
        np.testing.assert_array_equal(first, same_seed)
        assert not np.array_equal(first, different_seed)


    def test_consecutive_normalisation_is_reversible(self):
        patches, norms = lib.extract_patches(
            np.arange(6, dtype=float),
            patch_size=3,
            l2_normed=True,
            return_norm_coefs=True,
        )
        expected_raw = np.array(
            [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
        )
        expected_norms = np.sqrt([5, 14, 29, 50])

        assert np.issubdtype(patches.dtype, np.floating)
        np.testing.assert_allclose(
            np.linalg.norm(patches, axis=1), np.ones(4), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(norms, expected_norms, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            patches * norms[:, None], expected_raw, rtol=1e-12, atol=1e-12
        )


    def test_consecutive_normalisation_preserves_zero_patches(self):
        patches, norms = lib.extract_patches(
            np.zeros(6),
            patch_size=3,
            l2_normed=True,
            return_norm_coefs=True,
        )
        np.testing.assert_array_equal(patches, np.zeros((4, 3)), strict=True)
        np.testing.assert_array_equal(norms, np.zeros(4), strict=True)


    @pytest.mark.parametrize("allow_allzeros", [True, False])
    def test_normalises_integer_patches(self, allow_allzeros):
        signal = np.array([3, 4, -8, 6], dtype=np.int16)
        patches, norms = lib.extract_patches(
            signal,
            patch_size=2,
            step=2,
            l2_normed=True,
            return_norm_coefs=True,
            allow_allzeros=allow_allzeros,
        )
        assert patches.dtype == np.float64
        np.testing.assert_allclose(patches, [[0.6, 0.8], [-0.8, 0.6]])
        np.testing.assert_array_equal(norms, [5.0, 10.0], strict=True)


    def test_unnormalised_patches_return_unit_coefficients(self):
        signal = np.array([3, 4, 0, 0], dtype=np.int16)
        patches, coefs = lib.extract_patches(
            signal, patch_size=2, step=2, return_norm_coefs=True
        )
        np.testing.assert_array_equal(patches, signal.reshape(2, 2), strict=True)
        np.testing.assert_array_equal(coefs, [1.0, 1.0])


    def test_random_excludes_all_zero_patches(self):
        """Skip ineligible rows and raise when no nonzero patch can be drawn."""
        with pytest.raises(ValueError, match="contains only zeros"):
            lib.extract_patches(
                np.zeros(6),
                patch_size=3,
                n_patches=1,
                allow_allzeros=False,
            )

        # Seed 1 would draw the all-zero row if both rows were eligible.
        mixed_signals = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        sampled = lib.extract_patches(
            mixed_signals,
            patch_size=2,
            n_patches=1,
            random_state=1,
            allow_allzeros=False,
        )
        np.testing.assert_array_equal(sampled, [[1.0, 1.0]])

        with pytest.raises(ValueError, match="no non-zero patches"):
            lib.extract_patches(
                [0.0, 0.0, 0.0, 1.0],
                patch_size=2,
                n_patches=1,
                limits=[[0, 3]],
                patch_min=2,
                allow_allzeros=False,
            )


    @pytest.mark.parametrize(
        "signal, kwargs, error",
        [
            (np.zeros((2, 2, 2)), {"patch_size": 2}, ValueError),
            (np.arange(4), {"patch_size": 0}, ValueError),
            (np.arange(4), {"patch_size": 5}, ValueError),
            (np.arange(4), {"patch_size": 2, "step": 0}, ValueError),
            (np.arange(4), {"patch_size": 2, "n_patches": -1}, ValueError),
            (
                np.arange(4),
                {"patch_size": 2, "limits": np.array([[0, 2], [2, 4]])},
                ValueError,
            ),
        ],
    )
    def test_rejects_invalid_geometry(self, signal, kwargs, error):
        with pytest.raises(error):
            lib.extract_patches(signal, **kwargs)


    def test_rejects_over_extraction(self):
        with pytest.raises(ValueError, match="maximum number of patches"):
            lib.extract_patches(
                np.arange(4, dtype=float), patch_size=2, n_patches=4
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reconstruct_from_patches_is_exact_overlap_add(dtype):
    # The two overlapping values at index 2 are 3 and 7, so their mean is 5.
    signal = np.array([[1, 2, 3], [7, 8, 9]], dtype=dtype)
    reconstructed = lib.merge_patches(signal, step=2)
    np.testing.assert_array_equal(reconstructed, [1, 2, 5, 8, 9])


@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
def test_merge_integer_patches_promotes_before_adding(dtype):
    # The overlapping sum exceeds uint8, and the mean has a fractional part.
    patches = np.array([[1, 200], [201, 4]], dtype=dtype)
    merged = lib.merge_patches(patches, step=1)
    np.testing.assert_array_equal(merged, [1.0, 200.5, 4.0], strict=True)


@pytest.mark.integration
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_extract_and_reconstruct_patches_round_trip(dtype):
    """Recover the original samples and dtype, including a three-way overlap."""
    signal = np.arange(9, dtype=dtype)
    if np.iscomplexobj(signal):
        signal += 1j * signal[::-1]
    patches = lib.extract_patches(signal, patch_size=5, step=2)
    reconstructed = lib.merge_patches(patches, step=2)
    np.testing.assert_allclose(reconstructed, signal, rtol=1e-12, atol=1e-12)
    assert reconstructed.dtype == dtype


@pytest.mark.parametrize(
    "patches, step",
    [(np.empty((0, 3)), 1), (np.ones((2, 3)), 0), (np.ones((2, 3)), 4)],
)
def test_reconstruct_from_patches_rejects_invalid_geometry(patches, step):
    with pytest.raises(ValueError):
        lib.merge_patches(patches, step=step)
