"""Tests for xpcsjax/io module: json_utils and nlsq_writers."""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from xpcsjax.io.json_utils import _JSON_ARRAY_SIZE_LIMIT, json_safe, json_serializer
from xpcsjax.io.nlsq_writers import save_nlsq_json_files, save_nlsq_npz_file

# ---------------------------------------------------------------------------
# json_safe
# ---------------------------------------------------------------------------


class TestJsonSafeFloatSanitization:
    def test_nan_becomes_none(self) -> None:
        assert json_safe(float("nan")) is None

    def test_pos_inf_becomes_none(self) -> None:
        assert json_safe(float("inf")) is None

    def test_neg_inf_becomes_none(self) -> None:
        assert json_safe(float("-inf")) is None

    def test_finite_float_unchanged(self) -> None:
        assert json_safe(3.14) == pytest.approx(3.14)

    def test_numpy_nan_float64_becomes_none(self) -> None:
        assert json_safe(np.float64("nan")) is None

    def test_numpy_inf_float64_becomes_none(self) -> None:
        assert json_safe(np.float64("inf")) is None


class TestJsonSafeNumpyTypes:
    def test_int_array(self) -> None:
        assert json_safe(np.array([1, 2, 3])) == [1, 2, 3]

    def test_float_array_with_nan(self) -> None:
        result = json_safe(np.array([1.0, float("nan"), 2.0]))
        assert result == [pytest.approx(1.0), None, pytest.approx(2.0)]

    def test_numpy_integer_scalar(self) -> None:
        assert json_safe(np.int64(42)) == 42

    def test_numpy_bool(self) -> None:
        assert json_safe(np.bool_(True)) is True
        assert json_safe(np.bool_(False)) is False


class TestJsonSafeContainers:
    def test_nested_dict(self) -> None:
        d = {"a": float("nan"), "b": {"c": float("inf")}}
        result = json_safe(d)
        assert result == {"a": None, "b": {"c": None}}

    def test_list_with_nan(self) -> None:
        result = json_safe([1.0, float("nan"), float("inf")])
        assert result == [pytest.approx(1.0), None, None]

    def test_tuple_converted_to_list(self) -> None:
        result = json_safe((1, 2, 3))
        assert result == [1, 2, 3]


class TestJsonSafeEdgeCases:
    def test_complex_number_splits_to_dict(self) -> None:
        result = json_safe(complex(1.5, -2.5))
        assert result == {"real": pytest.approx(1.5), "imag": pytest.approx(-2.5)}

    def test_complex_with_nan_imag(self) -> None:
        result = json_safe(complex(1.0, float("nan")))
        assert result["real"] == pytest.approx(1.0)
        assert result["imag"] is None

    def test_path_converts_to_str(self) -> None:
        p = Path("/tmp/xpcsjax/output")
        # Compare to str(p), not a hardcoded POSIX string: json_safe stringifies
        # via str(), which uses the platform separator (\\ on Windows).
        assert json_safe(p) == str(p)

    def test_plain_int_passes_through(self) -> None:
        assert json_safe(42) == 42

    def test_string_passes_through(self) -> None:
        assert json_safe("hello") == "hello"

    def test_large_array_raises(self) -> None:
        big = np.ones(_JSON_ARRAY_SIZE_LIMIT + 1)
        with pytest.raises(ValueError, match="too large to embed in JSON"):
            json_safe(big)

    def test_array_at_limit_is_accepted(self) -> None:
        ok = np.zeros(_JSON_ARRAY_SIZE_LIMIT)
        result = json_safe(ok)
        assert len(result) == _JSON_ARRAY_SIZE_LIMIT

    def test_non_ndarray_array_like_over_limit_raises(self) -> None:
        # Regression: the size guard was implemented only for np.ndarray, so a
        # duck-typed array-like (e.g. jax.Array) exposing .size/.tolist() fell
        # through to the generic tolist() branch with NO size check at all.
        class _ArrayLike:
            def __init__(self, n: int) -> None:
                self.size = n

            def tolist(self) -> list[float]:
                return [0.0] * self.size

        big = _ArrayLike(_JSON_ARRAY_SIZE_LIMIT + 1)
        with pytest.raises(ValueError, match="too large to embed in JSON"):
            json_safe(big)

    def test_non_ndarray_array_like_under_limit_passes(self) -> None:
        class _ArrayLike:
            def __init__(self, n: int) -> None:
                self.size = n

            def tolist(self) -> list[float]:
                return [1.0] * self.size

        result = json_safe(_ArrayLike(3))
        assert result == [1.0, 1.0, 1.0]


class TestJsonSafeRoundTrip:
    """Verify json_safe output is always valid JSON (no NaN/Inf tokens)."""

    def test_dict_with_nan_roundtrips(self) -> None:
        d = {"value": float("nan"), "arr": np.array([float("nan"), 1.0])}
        safe = json_safe(d)
        dumped = json.dumps(safe)
        loaded = json.loads(dumped)
        assert loaded["value"] is None
        assert loaded["arr"][0] is None
        assert loaded["arr"][1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# json_serializer
# ---------------------------------------------------------------------------


class TestJsonSerializer:
    def test_numpy_array(self) -> None:
        result = json_serializer(np.array([1, 2, 3]))
        assert result == [1, 2, 3]

    def test_numpy_integer(self) -> None:
        assert json_serializer(np.int64(5)) == 5
        assert isinstance(json_serializer(np.int64(5)), int)

    def test_numpy_floating_nan(self) -> None:
        assert json_serializer(np.float64("nan")) is None

    def test_numpy_bool(self) -> None:
        assert json_serializer(np.bool_(True)) is True

    def test_plain_int_returns_int_not_str(self) -> None:
        result = json_serializer(42)
        assert result == 42
        assert isinstance(result, int)

    def test_plain_float_nan(self) -> None:
        assert json_serializer(float("nan")) is None

    def test_complex_splits(self) -> None:
        result = json_serializer(complex(1, 2))
        assert result == {"real": 1.0, "imag": pytest.approx(2.0)}

    def test_unknown_type_falls_back_to_str(self) -> None:
        class MyObj:
            def __repr__(self) -> str:
                return "MyObj"

        result = json_serializer(MyObj())
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# save_nlsq_json_files — critical: plain float NaN must not produce NaN token
# ---------------------------------------------------------------------------


class TestSaveNlsqJsonFiles:
    def _make_dicts(self) -> tuple[dict, dict, dict]:
        param = {
            "gamma": {"value": float("nan"), "uncertainty": float("inf")},
            "D": {"value": 1.23, "uncertainty": 0.01},
        }
        analysis = {"reduced_chi_squared": float("nan"), "method": "nlsq"}
        convergence = {"status": "converged", "iterations": 42}
        return param, analysis, convergence

    def test_no_nan_token_in_output(self) -> None:
        param, analysis, convergence = self._make_dicts()
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_json_files(param, analysis, convergence, Path(tmp))
            for fname in ("parameters.json", "analysis_results_nlsq.json"):
                text = (Path(tmp) / fname).read_text()
                assert "NaN" not in text, f"Invalid JSON NaN token in {fname}"
                assert "Infinity" not in text, f"Non-finite float leaked as string in {fname}"

    def test_output_is_valid_json(self) -> None:
        param, analysis, convergence = self._make_dicts()
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_json_files(param, analysis, convergence, Path(tmp))
            for fname in (
                "parameters.json",
                "analysis_results_nlsq.json",
                "convergence_metrics.json",
            ):
                text = (Path(tmp) / fname).read_text()
                json.loads(text)  # raises if invalid

    def test_nan_in_param_becomes_null(self) -> None:
        param, analysis, convergence = self._make_dicts()
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_json_files(param, analysis, convergence, Path(tmp))
            loaded = json.loads((Path(tmp) / "parameters.json").read_text())
            assert loaded["gamma"]["value"] is None

    def test_creates_directory_if_missing(self) -> None:
        param, analysis, convergence = self._make_dicts()
        with tempfile.TemporaryDirectory() as tmp:
            subdir = Path(tmp) / "nested" / "output"
            save_nlsq_json_files(param, analysis, convergence, subdir)
            assert (subdir / "parameters.json").exists()

    def test_stat_failure_does_not_report_write_failure(self, monkeypatch) -> None:
        """A ``Path.stat()`` failure on the post-write size check (the
        best-effort ``total_size_kb`` log in ``save_nlsq_json_files``) must not
        be reported as a write failure -- the files are already complete on
        disk by that point.

        The stub is scoped to the 3 output filenames ONLY (not a blanket
        ``Path.stat`` patch): ``get_safe_output_dir`` also calls ``.stat()``
        indirectly via ``Path.exists()`` on the output directory itself,
        *before* any writing happens, and that earlier call is not what this
        test targets. A global patch made that earlier call raise too --
        `Path.exists()`'s OSError-suppression logic differs enough across
        Python versions that this was silently masked on 3.14 but a genuine
        uncaught crash on 3.12/3.13 (verified via CI failure logs).
        """
        param, analysis, convergence = self._make_dicts()
        target_names = {
            "parameters.json",
            "analysis_results_nlsq.json",
            "convergence_metrics.json",
        }
        real_stat = Path.stat

        def boom(self, *args: object, **kwargs: object):
            if self.name in target_names:
                raise OSError("stale file handle")
            return real_stat(self, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            monkeypatch.setattr(Path, "stat", boom)
            save_nlsq_json_files(param, analysis, convergence, Path(tmp))
            monkeypatch.undo()
            for fname in (
                "parameters.json",
                "analysis_results_nlsq.json",
                "convergence_metrics.json",
            ):
                json.loads((Path(tmp) / fname).read_text())

    def test_failed_write_leaves_no_partial_artifact(self, monkeypatch) -> None:
        """A write that dies mid-file must not leave a truncated artifact.

        The writes go through a sibling ``.tmp`` + ``os.replace``, so a failure
        before the rename leaves the real filename absent rather than present
        and half-parsed, and drops the temp file too.
        """
        param, analysis, convergence = self._make_dicts()
        real_dump = json.dump

        def boom(obj, fp, **kwargs: object):
            real_dump(obj, fp, **kwargs)  # partially fill the temp file first
            raise OSError("no space left on device")

        with tempfile.TemporaryDirectory() as tmp:
            monkeypatch.setattr(json, "dump", boom)
            with pytest.raises(OSError):
                save_nlsq_json_files(param, analysis, convergence, Path(tmp))
            monkeypatch.undo()
            assert list(Path(tmp).iterdir()) == []


# ---------------------------------------------------------------------------
# save_nlsq_npz_file
# ---------------------------------------------------------------------------


def _make_npz_arrays(n_angles: int = 3, n_t: int = 5) -> dict:
    """Build minimal valid arrays for save_nlsq_npz_file."""
    shape = (n_angles, n_t, n_t)
    rng = np.random.default_rng(0)
    return dict(
        phi_angles=rng.uniform(0, 360, n_angles),
        c2_exp=rng.uniform(0, 1, shape),
        c2_raw=rng.uniform(0, 1, shape),
        c2_scaled=rng.uniform(0, 1, shape),
        c2_solver=None,
        per_angle_scaling=rng.uniform(0, 1, (n_angles, 2)),
        per_angle_scaling_solver=rng.uniform(0, 1, (n_angles, 2)),
        residuals=rng.uniform(-0.1, 0.1, shape),
        residuals_norm=rng.uniform(-1, 1, shape),
        t1=np.linspace(1e-3, 1.0, n_t),
        t2=np.linspace(1e-3, 1.0, n_t),
        q=0.05,
    )


class TestSaveNlsqNpzFile:
    def test_basic_write_loads_back(self) -> None:
        arrays = _make_npz_arrays()
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_npz_file(**arrays, output_dir=Path(tmp))
            # ``with`` so the lazy NpzFile handle is closed before the temp dir
            # is removed — on Windows an open handle blocks deletion (WinError 32).
            with np.load(Path(tmp) / "fitted_data.npz", allow_pickle=False) as npz:
                assert "phi_angles" in npz
                assert "c2_exp" in npz
                assert "q" in npz

    def test_array_count_without_solver(self) -> None:
        arrays = _make_npz_arrays()
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_npz_file(**arrays, output_dir=Path(tmp))
            with np.load(Path(tmp) / "fitted_data.npz", allow_pickle=False) as npz:
                assert len(npz.files) == 11

    def test_array_count_with_solver(self) -> None:
        arrays = _make_npz_arrays()
        arrays["c2_solver"] = np.zeros((3, 5, 5))
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_npz_file(**arrays, output_dir=Path(tmp))
            with np.load(Path(tmp) / "fitted_data.npz", allow_pickle=False) as npz:
                assert len(npz.files) == 12

    def test_shape_mismatch_raises(self) -> None:
        arrays = _make_npz_arrays()
        arrays["c2_exp"] = np.zeros((4, 5, 5))  # wrong n_angles
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="c2_exp.shape"):
                save_nlsq_npz_file(**arrays, output_dir=Path(tmp))

    def test_jax_array_accepted(self) -> None:
        """JAX arrays must be coerced without error."""
        try:
            import jax.numpy as jnp
        except ImportError:
            pytest.skip("JAX not available")
        arrays = _make_npz_arrays()
        arrays["c2_exp"] = jnp.array(arrays["c2_exp"])
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_npz_file(**arrays, output_dir=Path(tmp))
            with np.load(Path(tmp) / "fitted_data.npz", allow_pickle=False) as npz:
                assert isinstance(npz["c2_exp"], np.ndarray)

    def test_creates_directory_if_missing(self) -> None:
        arrays = _make_npz_arrays()
        with tempfile.TemporaryDirectory() as tmp:
            subdir = Path(tmp) / "new" / "dir"
            save_nlsq_npz_file(**arrays, output_dir=subdir)
            assert (subdir / "fitted_data.npz").exists()

    def test_q_wrapped_as_array(self) -> None:
        arrays = _make_npz_arrays()
        with tempfile.TemporaryDirectory() as tmp:
            save_nlsq_npz_file(**arrays, output_dir=Path(tmp))
            with np.load(Path(tmp) / "fitted_data.npz", allow_pickle=False) as npz:
                assert npz["q"].shape == (1,)
                assert math.isclose(float(npz["q"][0]), arrays["q"])


# --- A44: extended-precision floats and every NumPy complex dtype ---------------------------------


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.longdouble])
def test_json_safe_all_float_dtypes_round_trip_through_json(dtype):
    import json

    scalar, array = dtype("1.25"), np.array([1.25, np.nan], dtype=dtype)
    assert json.loads(json.dumps(json_safe(scalar))) == 1.25
    assert json.loads(json.dumps(json_safe(array))) == [1.25, None]
    assert json.loads(json.dumps({"x": scalar, "a": array}, default=json_serializer)) == {
        "x": 1.25,
        "a": [1.25, None],
    }


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, np.clongdouble])
def test_json_safe_all_complex_dtypes_use_real_imag_pairs(dtype):
    import json

    pair = {"real": 1.0, "imag": 2.0}
    assert json.loads(json.dumps(json_safe(dtype(1 + 2j)))) == pair
    assert json.loads(json.dumps(json_safe(np.array([1 + 2j], dtype=dtype)))) == [pair]
    assert json.loads(json.dumps(dtype(1 + 2j), default=json_serializer)) == pair


def test_json_safe_complex_nonfinite_parts_become_null():
    out = json_safe(np.clongdouble(complex(np.inf, np.nan)))
    assert out == {"real": None, "imag": None}


def test_json_safe_array_size_limit_still_applies_to_new_dtypes():
    with pytest.raises(ValueError):
        json_safe(np.zeros(_JSON_ARRAY_SIZE_LIMIT + 1, dtype=np.longdouble))
