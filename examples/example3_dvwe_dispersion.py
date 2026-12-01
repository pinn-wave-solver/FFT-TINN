"""Example 4.2: DVWE with IC-FFT/PDE-derived temporal modes.

Separately saved variant of FFT_TINN.py. Spatial wavevectors come from the
prescribed initial field. Their squared norms enter the DVWE characteristic
equation s**2 + (gamma + eta*|k|**2)*s + xi**2*|k|**2 = 0.
Each distinct root pair supplies two real temporal features: exponentials
for distinct real roots, damped sine/cosine for conjugate roots, or the
generalized exponential pair for a repeated root. Remaining slots use the
existing preset Fourier frequencies, with duplicate scales skipped.
The KT slots still supply 2*KT features and retain the original parameter
count, gate initialization, fixed-frequency policy, and training settings.
Use DVWE_FREQ_MULTIPLIER=6 for the final six-cycle example.
"""

import os

os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_DEFAULT_DTYPE_BITS"] = "64"

import copy
import time

import jax
import jax.numpy as jnp
from jax import random, jvp
from flax import linen as nn
from flax.core import unfreeze
import numpy as np
import optax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


class CompactColorbarFormatter(ScalarFormatter):
    """Shared-exponent colorbar labels with a two-decimal mantissa."""

    def _set_order_of_magnitude(self):
        locations = np.asarray(self.locs, dtype=float)
        locations = locations[np.isfinite(locations)]
        maximum = float(np.max(np.abs(locations))) if locations.size else 0.0
        self.orderOfMagnitude = 0 if maximum == 0.0 else int(np.floor(np.log10(maximum)))

    def _set_format(self):
        self.format = "%.2f"


def apply_compact_colorbar_format(colorbar):
    formatter = CompactColorbarFormatter(useMathText=False)
    formatter.set_useOffset(False)
    colorbar.formatter = formatter
    colorbar.update_ticks()
    return colorbar


def make_result_figure():
    figure = plt.figure(figsize=(4.8, 4.0))
    axis = figure.add_axes([0.14, 0.14, 0.63, 0.756])
    return figure, axis


def add_result_colorbar(figure, mappable):
    colorbar_axis = figure.add_axes([0.80, 0.14, 0.045, 0.756])
    colorbar = figure.colorbar(mappable, cax=colorbar_axis)
    apply_compact_colorbar_format(colorbar)
    colorbar.ax.tick_params(labelsize=10, width=1.1, length=4)
    return colorbar


def style_result_axes(axis):
    axis.tick_params(labelsize=10, width=1.1, length=4)
    axis.xaxis.label.set_size(12)
    axis.yaxis.label.set_size(12)
    for spine in axis.spines.values():
        spine.set_linewidth(1.2)


jax.config.update("jax_enable_x64", True)


PROBLEM = os.environ.get("PROBLEM", "dvwe42").lower()
M = float(os.environ.get("M", "8"))
ADAM_EPOCH = int(os.environ.get("ADAM_EPOCH", "2000"))
LM_EPOCH = int(os.environ.get("LM_EPOCH", "1000"))
PRINT_INTERVAL = int(os.environ.get("PRINT_INTERVAL", "100"))
LR = float(os.environ.get("LR", "2e-3"))
KT = int(os.environ.get("KT", "8"))
KS = int(os.environ.get("KS", "8"))
LEG_DEGREE = int(os.environ.get("LEG_DEGREE", "5"))
TIME_MAX_FREQ = float(os.environ.get("TIME_MAX_FREQ", "100.0"))
SPACE_MAX_FREQ = float(os.environ.get("SPACE_MAX_FREQ", "50.0"))
GATE_L1 = float(os.environ.get("GATE_L1", "1e-7"))
USE_LM = int(os.environ.get("USE_LM", "1")) == 1
FFT_GATE_LOGIT = float(os.environ.get("FFT_GATE_LOGIT", "2.0"))
PRESET_GATE_LOGIT = float(os.environ.get("PRESET_GATE_LOGIT", "-1.5"))
BASE_GATE_LOGIT = float(os.environ.get("BASE_GATE_LOGIT", "-1.0"))
if "DATA_WEIGHT" in os.environ and float(os.environ["DATA_WEIGHT"]) != 0.0:
    raise ValueError("For fair comparison, DATA_WEIGHT must be 0. Exact-solution data supervision is disabled.")

DATA_WEIGHT = 0.0
ADAM_RES_WEIGHT = float(os.environ.get("ADAM_RES_WEIGHT", "1.0"))

ic_lambda = 20.0
bc_lambda = 20.0

if PROBLEM == "dvwe42":
    INPUT_DIM = 3
    SPACE_DIM = 2
    OUTPUT_DIM = 1
    X_MIN, X_MAX = 0.0, 1.0
    T_FINAL = 0.5
elif PROBLEM == "wave":
    INPUT_DIM = 2
    SPACE_DIM = 1
    OUTPUT_DIM = 1
    X_MIN, X_MAX = 0.0, 1.0
    T_FINAL = 1.0
elif PROBLEM == "wave2d":
    INPUT_DIM = 3
    SPACE_DIM = 2
    OUTPUT_DIM = 1
    X_MIN, X_MAX = 0.0, 2.0 * np.pi
    T_FINAL = 1.0
elif PROBLEM == "sch":
    INPUT_DIM = 3
    SPACE_DIM = 2
    OUTPUT_DIM = 2
    X_MIN, X_MAX = -1.0, 1.0
    T_FINAL = 1.0
elif PROBLEM == "kg":
    INPUT_DIM = 3
    SPACE_DIM = 2
    OUTPUT_DIM = 1
    X_MIN, X_MAX = -1.0, 1.0
    T_FINAL = 1.0
else:
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")

DVWE_GAMMA = 1.0
DVWE_ETA = 0.01
DVWE_XI = 0.1

# Number of full spatial cycles on [0,1]; original Example 4.2 uses n=1.
DVWE_FREQ_MULTIPLIER = int(os.environ.get("DVWE_FREQ_MULTIPLIER", "4"))
if not 1 <= DVWE_FREQ_MULTIPLIER <= 7:
    raise ValueError("Use integer multipliers 1..7 (2*pi*n < original FFT limit 50).")


WAVE2D_KX = int(os.environ.get("WAVE2D_KX", "12"))
WAVE2D_KY = int(os.environ.get("WAVE2D_KY", "14"))
WAVE2D_AMPLITUDE_Y = float(os.environ.get("WAVE2D_AMPLITUDE_Y", "0.5"))
if WAVE2D_KX <= 0 or WAVE2D_KY <= 0:
    raise ValueError("WAVE2D_KX and WAVE2D_KY must be positive integers")
if PROBLEM == "wave2d" and (
    max(WAVE2D_KX, WAVE2D_KY) >= SPACE_MAX_FREQ
    or 2.0 * max(WAVE2D_KX, WAVE2D_KY) >= TIME_MAX_FREQ
):
    raise ValueError("The configured maximum frequencies do not cover wave2d")


def _logit(x):
    x = np.clip(x, 1e-6, 1.0 - 1e-6)
    return np.log(x / (1.0 - x))


def _default_frequency_fractions(count):
    frac = np.array([0.08, 0.16, 0.25, 0.38, 0.50, 0.65, 0.75, 0.85], dtype=np.float64)
    if count != len(frac):
        frac = np.linspace(0.10, 0.85, count, dtype=np.float64)
    return frac


_FFT_IC_FREQ_CACHE = {}


def _canonicalize_wavevector(k_vec):
    """Choose one representative from the conjugate pair k and -k."""
    k_vec = np.asarray(k_vec, dtype=np.float64).copy()
    eps = 1e-12
    if k_vec[0] < -eps or (abs(k_vec[0]) <= eps and k_vec[1] < 0.0):
        k_vec = -k_vec
    return k_vec


def _joint_sinusoidal_fit_error(wavevectors, x_sample, y_sample, values_sample):
    """Least-squares error for a sum of 2D sine/cosine modes plus a constant."""
    columns = []
    for kx, ky in np.asarray(wavevectors, dtype=np.float64):
        phase = kx * x_sample + ky * y_sample
        columns.append(np.sin(phase))
        columns.append(np.cos(phase))
    columns.append(np.ones_like(values_sample))
    design = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(design, values_sample, rcond=None)
    residual = design @ coef - values_sample
    return float(np.mean(residual ** 2))


def _refine_2d_wavevectors(
    coarse_wavevectors,
    x_grid,
    y_grid,
    ic_values,
    delta_kx,
    delta_ky,
):
    """Refine coarse 2D FFT peaks by joint local sinusoidal least squares.

    All selected modes are fitted together. This prevents the x-mode from
    biasing the refinement of the y-mode (and vice versa) when the initial
    condition contains a sum of several spatial frequencies.
    """
    wavevectors = np.asarray(coarse_wavevectors, dtype=np.float64).copy()
    if wavevectors.size == 0:
        return wavevectors.reshape(0, 2)

    max_points = max(256, int(os.environ.get("FFT_REFINE_POINTS", "8192")))
    grid_steps = max(5, int(os.environ.get("FFT_REFINE_STEPS", "15")))
    if grid_steps % 2 == 0:
        grid_steps += 1
    levels = max(1, int(os.environ.get("FFT_REFINE_LEVELS", "4")))
    radius_bins = float(os.environ.get("FFT_REFINE_RADIUS_BINS", "2.0"))

    x_flat = np.asarray(x_grid, dtype=np.float64).reshape(-1)
    y_flat = np.asarray(y_grid, dtype=np.float64).reshape(-1)
    value_flat = np.asarray(ic_values, dtype=np.float64).reshape(-1)

    sample_count = min(max_points, value_flat.size)
    sample_indices = np.linspace(
        0, value_flat.size - 1, sample_count, dtype=np.int64
    )
    x_sample = x_flat[sample_indices]
    y_sample = y_flat[sample_indices]
    values_sample = value_flat[sample_indices]

    radii = np.tile(
        radius_bins * np.array([abs(delta_kx), abs(delta_ky)], dtype=np.float64),
        (wavevectors.shape[0], 1),
    )
    best_error = _joint_sinusoidal_fit_error(
        wavevectors, x_sample, y_sample, values_sample
    )

    # Coordinate refinement: optimize one wavevector at a time while jointly
    # re-fitting the amplitudes/phases of all modes.
    for _ in range(levels):
        for mode_id in range(wavevectors.shape[0]):
            center = wavevectors[mode_id].copy()
            best_vector = center.copy()
            local_best_error = best_error

            kx_candidates = np.linspace(
                center[0] - radii[mode_id, 0],
                center[0] + radii[mode_id, 0],
                grid_steps,
            )
            ky_candidates = np.linspace(
                center[1] - radii[mode_id, 1],
                center[1] + radii[mode_id, 1],
                grid_steps,
            )

            for kx in kx_candidates:
                for ky in ky_candidates:
                    if np.hypot(kx, ky) <= 1e-10:
                        continue
                    trial_vectors = wavevectors.copy()
                    trial_vectors[mode_id] = np.array([kx, ky])
                    trial_error = _joint_sinusoidal_fit_error(
                        trial_vectors, x_sample, y_sample, values_sample
                    )
                    if trial_error < local_best_error:
                        local_best_error = trial_error
                        best_vector = np.array([kx, ky], dtype=np.float64)

            wavevectors[mode_id] = _canonicalize_wavevector(best_vector)
            best_error = local_best_error

        radii /= 5.0

    # Remove numerical noise in components that are effectively zero.
    snap_tol = float(
        os.environ.get(
            "FFT_AXIS_SNAP_TOL",
            str(max(abs(delta_kx), abs(delta_ky)) / (5.0 ** levels)),
        )
    )
    wavevectors[np.abs(wavevectors) < snap_tol] = 0.0

    # Deterministic ordering, useful for reproducible parameter initialization.
    order = np.lexsort((wavevectors[:, 1], wavevectors[:, 0]))
    return wavevectors[order]


def _fft_ic_space_frequencies():
    """Extract spatial angular frequencies directly from the initial condition.

    One-dimensional cases use a windowed, zero-padded FFT followed by local
    sinusoidal least-squares refinement.

    The two-dimensional Schrodinger and wave cases, as well as Example 4.2,
    perform an actual 2D FFT
    of the prescribed initial field, select distinct dominant wavevectors
    (kx,ky), and jointly refine them by fitting sine/cosine modes to the
    initial-condition data. No exact frequency is inserted into the FFT
    result.
    """
    if PROBLEM not in ("dvwe42", "wave", "wave2d", "sch") or (
        PROBLEM == "wave" and SPACE_DIM != 1
    ):
        return np.array([], dtype=np.float64)

    # ============================================================
    # Actual 2D FFT for the two-dimensional equations.
    # ============================================================
    if PROBLEM in ("dvwe42", "wave2d", "sch") and SPACE_DIM == 2:
        n_grid = max(32, int(os.environ.get("FFT_IC_GRID_2D", "256")))
        n_modes = min(KS, int(os.environ.get("FFT_TOP_MODES", "2")))
        zero_pad_factor = max(
            1, int(os.environ.get("FFT_ZERO_PAD_FACTOR_2D", "4"))
        )
        cache_key = (
            PROBLEM,
            SPACE_DIM,
            M,
            WAVE2D_KX,
            WAVE2D_KY,
            WAVE2D_AMPLITUDE_Y,
            X_MIN,
            X_MAX,
            T_FINAL,
            n_grid,
            n_modes,
            zero_pad_factor,
            int(os.environ.get("FFT_REFINE_POINTS", "8192")),
            int(os.environ.get("FFT_REFINE_STEPS", "15")),
            int(os.environ.get("FFT_REFINE_LEVELS", "4")),
        )
        if cache_key in _FFT_IC_FREQ_CACHE:
            return _FFT_IC_FREQ_CACHE[cache_key]

        length_x = X_MAX - X_MIN
        length_y = X_MAX - X_MIN
        x = X_MIN + length_x * np.arange(n_grid, dtype=np.float64) / n_grid
        y = X_MIN + length_y * np.arange(n_grid, dtype=np.float64) / n_grid
        XX, YY = np.meshgrid(x, y, indexing="ij")
        TT = np.zeros_like(XX)

        # Only prescribed initial-condition values at t=0 are supplied to FFT.
        xt0 = jnp.asarray(
            np.column_stack(
                [XX.reshape(-1), YY.reshape(-1), TT.reshape(-1)]
            )
        )
        ic_raw = np.asarray(exact_solution(xt0))

        if PROBLEM == "sch":
            ic_raw = ic_raw.reshape(n_grid, n_grid, 2)
            # Use whichever real-valued component carries more IC energy.
            real_ic = ic_raw[..., 0]
            imag_ic = ic_raw[..., 1]
            if np.var(real_ic) >= np.var(imag_ic):
                ic_values = real_ic
                fft_component_name = "real"
            else:
                ic_values = imag_ic
                fft_component_name = "imag"
        else:
            ic_values = ic_raw.reshape(n_grid, n_grid)
            fft_component_name = "scalar"

        ic_values = np.asarray(ic_values, dtype=np.float64)
        ic_values = ic_values - np.mean(ic_values)

        dx = length_x / n_grid
        dy = length_y / n_grid
        window = np.outer(np.hanning(n_grid), np.hanning(n_grid))
        n_fft_x = zero_pad_factor * n_grid
        n_fft_y = zero_pad_factor * n_grid

        spectrum = np.fft.fftshift(
            np.fft.fft2(
                ic_values * window,
                s=(n_fft_x, n_fft_y),
            )
        )
        amplitude = np.abs(spectrum)

        kx_axis = 2.0 * np.pi * np.fft.fftshift(
            np.fft.fftfreq(n_fft_x, d=dx)
        )
        ky_axis = 2.0 * np.pi * np.fft.fftshift(
            np.fft.fftfreq(n_fft_y, d=dy)
        )
        KX, KY = np.meshgrid(kx_axis, ky_axis, indexing="ij")
        delta_kx = float(kx_axis[1] - kx_axis[0])
        delta_ky = float(ky_axis[1] - ky_axis[0])

        # For real initial data, +/-k are conjugate peaks representing the same
        # sine/cosine mode. Search only one canonical half-plane.
        half_tol = 0.25 * min(abs(delta_kx), abs(delta_ky))
        canonical_half = (KX > half_tol) | (
            (np.abs(KX) <= half_tol) & (KY > half_tol)
        )
        nonzero = np.hypot(KX, KY) > max(abs(delta_kx), abs(delta_ky))
        working_amplitude = np.where(
            canonical_half & nonzero,
            amplitude,
            -np.inf,
        )

        coarse_modes = []
        min_separation = max(
            4.0 * abs(delta_kx),
            4.0 * abs(delta_ky),
            1e-3,
        )
        # Treat a point exactly on the NMS radius as belonging to the same
        # leakage lobe. The tiny tolerance only removes floating-point
        # ambiguity at that boundary; it does not change the four-bin radius.
        separation_limit = min_separation + 1e-10 * max(1.0, min_separation)

        # Non-maximum suppression avoids selecting several bins from one broad
        # leakage lobe as separate physical modes.
        for _ in range(max(4 * n_modes, n_modes)):
            peak_index = np.unravel_index(
                np.argmax(working_amplitude),
                working_amplitude.shape,
            )
            peak_value = working_amplitude[peak_index]
            if not np.isfinite(peak_value):
                break

            candidate = _canonicalize_wavevector(
                np.array(
                    [
                        kx_axis[peak_index[0]],
                        ky_axis[peak_index[1]],
                    ],
                    dtype=np.float64,
                )
            )

            if all(
                np.linalg.norm(candidate - previous) > separation_limit
                for previous in coarse_modes
            ):
                coarse_modes.append(candidate)
                if len(coarse_modes) >= n_modes:
                    break

            distance = np.hypot(
                KX - candidate[0],
                KY - candidate[1],
            )
            working_amplitude[distance <= separation_limit] = -np.inf

        coarse_modes = np.asarray(coarse_modes, dtype=np.float64).reshape(-1, 2)
        refined_modes = _refine_2d_wavevectors(
            coarse_modes,
            XX,
            YY,
            ic_values,
            delta_kx,
            delta_ky,
        )

        print(
            f"2D IC-FFT component: {fft_component_name}, "
            f"grid={n_grid}x{n_grid}, zero_pad={zero_pad_factor}"
        )
        print(
            "2D IC-FFT coarse wavevectors:",
            [tuple(float(v) for v in row) for row in coarse_modes],
        )
        print(
            "2D IC-FFT refined wavevectors:",
            [tuple(float(v) for v in row) for row in refined_modes],
        )

        _FFT_IC_FREQ_CACHE[cache_key] = refined_modes
        return refined_modes

    # ============================================================
    # Original one-dimensional FFT and refinement.
    # ============================================================
    n_grid = int(os.environ.get("FFT_IC_GRID", "4096"))
    default_modes = "2" if PROBLEM == "wave" else "1"
    n_modes = min(KS, int(os.environ.get("FFT_TOP_MODES", default_modes)))
    zero_pad_factor = max(1, int(os.environ.get("FFT_ZERO_PAD_FACTOR", "16")))
    cache_key = (
        PROBLEM, M, X_MIN, X_MAX, T_FINAL,
        n_grid, n_modes, zero_pad_factor,
    )
    if cache_key in _FFT_IC_FREQ_CACHE:
        return _FFT_IC_FREQ_CACHE[cache_key]

    length = X_MAX - X_MIN
    x = X_MIN + length * np.arange(n_grid, dtype=np.float64) / n_grid
    t0 = np.zeros_like(x)
    xt0 = jnp.asarray(np.column_stack([x, t0]))

    # Only the prescribed initial condition at t=0 is sampled here.
    ic_raw = np.asarray(exact_solution(xt0))
    if PROBLEM == "sch":
        ic_values = ic_raw[:, 0].reshape(-1)
    else:
        ic_values = ic_raw.reshape(-1)
    ic_values = ic_values - np.mean(ic_values)

    dx = length / n_grid
    if PROBLEM == "wave":
        # Odd extension recovers sine frequencies k=n*pi/L on [0,L].
        fft_values = np.concatenate([ic_values, -ic_values[::-1]])
        x_fit = x
        y_fit = ic_values
    else:
        # Windowing suppresses endpoint leakage; zero padding densifies the FFT grid.
        fft_values = ic_values * np.hanning(n_grid)
        x_fit = x
        y_fit = ic_values

    n_fft = zero_pad_factor * fft_values.size
    spectrum = np.fft.rfft(fft_values, n=n_fft)
    angular_freqs = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=dx)
    amplitude = np.abs(spectrum)
    amplitude[0] = 0.0

    peak_indices = np.where(
        (amplitude[1:-1] > amplitude[:-2])
        & (amplitude[1:-1] >= amplitude[2:])
    )[0] + 1
    if peak_indices.size == 0:
        peak_indices = np.arange(1, amplitude.size)
    peak_indices = peak_indices[np.argsort(amplitude[peak_indices])[::-1]]

    modes = []
    bin_width = float(angular_freqs[1] - angular_freqs[0])
    min_separation = max(4.0 * bin_width, 1e-3)

    for idx in peak_indices:
        freq = float(angular_freqs[idx])
        if freq <= 1e-10:
            continue

        if PROBLEM == "sch":
            left = max(1e-10, freq - 2.0 * bin_width)
            right = freq + 2.0 * bin_width
            candidates = np.linspace(left, right, 801)
            best_freq = freq
            best_error = np.inf
            ones = np.ones_like(x_fit)
            for cand in candidates:
                design = np.column_stack([
                    np.sin(cand * x_fit),
                    np.cos(cand * x_fit),
                    ones,
                ])
                coef, *_ = np.linalg.lstsq(design, y_fit, rcond=None)
                err = np.mean((design @ coef - y_fit) ** 2)
                if err < best_error:
                    best_error = err
                    best_freq = float(cand)
            freq = best_freq

        if all(abs(freq - old) > min_separation for old in modes):
            modes.append(freq)
        if len(modes) >= n_modes:
            break

    modes = np.asarray(sorted(modes), dtype=np.float64)
    _FFT_IC_FREQ_CACHE[cache_key] = modes
    return modes


def _fill_frequency_fractions(physical_freqs, max_freq, count):
    frac_list = []
    for freq in physical_freqs:
        if np.isfinite(freq) and freq > 1e-10:
            frac_list.append(freq / max_freq)

    for frac in _default_frequency_fractions(count):
        if len(frac_list) >= count:
            break
        if all(abs(frac - old) > 1e-3 for old in frac_list):
            frac_list.append(float(frac))

    frac_arr = np.asarray(frac_list[:count], dtype=np.float64)
    return np.clip(frac_arr, 1e-6, 1.0 - 1e-6)


def _dvwe_time_modes():
    """Deduplicate temporal root pairs derived only from IC-FFT wavevectors.

    Substituting exp(s*t + i*k.r) into the homogeneous DVWE gives
    s**2 + (gamma + eta*|k|**2)*s + xi**2*|k|**2 = 0.
    Retain both roots: choosing one from the manufactured solution would
    introduce information beyond the PDE and the prescribed initial field.
    """
    wavevectors = np.asarray(
        _fft_ic_space_frequencies(), dtype=np.float64
    ).reshape(-1, SPACE_DIM)
    if wavevectors.shape[0] == 0:
        raise ValueError("DVWE temporal initialization requires IC-FFT modes")

    modes = []
    for wavevector in wavevectors:
        k_squared = float(np.dot(wavevector, wavevector))
        a = DVWE_GAMMA + DVWE_ETA * k_squared
        b = DVWE_XI ** 2 * k_squared
        discriminant = a * a - 4.0 * b
        roundoff = 64.0 * np.finfo(np.float64).eps * max(
            a * a, 4.0 * abs(b), np.finfo(np.float64).tiny
        )
        if abs(discriminant) <= roundoff:
            # Do not turn a repeated real root into a spurious oscillation
            # because of roundoff in the quadratic discriminant.
            roots = np.asarray([-0.5 * a, -0.5 * a], dtype=np.complex128)
        elif discriminant > 0.0:
            # Obtain the smaller root from the product to avoid cancellation.
            large_root = -0.5 * (
                a + np.copysign(np.sqrt(discriminant), a)
            )
            roots = np.asarray(
                [large_root, b / large_root], dtype=np.complex128
            )
        else:
            imaginary = 0.5 * np.sqrt(-discriminant)
            roots = np.asarray(
                [-0.5 * a + 1j * imaginary, -0.5 * a - 1j * imaginary],
                dtype=np.complex128,
            )
        roots = np.asarray(
            sorted(roots, key=lambda root: (-root.real, -root.imag)),
            dtype=np.complex128,
        )
        if all(
            not np.allclose(roots, old, rtol=1e-5, atol=1e-10)
            for old in modes
        ):
            modes.append(roots)
    return np.asarray(modes, dtype=np.complex128).reshape(-1, 2)


def _dvwe_time_mode_scale(roots):
    """One fixed positive scale per two-feature temporal mode slot.

    The normalized root pair stores its shape; time_raw_freq stores its
    scale, preserving the original KT scalar parameters. A zero double
    root represents the polynomial pair (1, t/T_FINAL), with unit scale.
    """
    scale = float(np.max(np.abs(roots)))
    return scale if scale > 1e-10 else 1.0


def _init_time_raw():
    if PROBLEM == "wave" and SPACE_DIM == 1:
        # For u_tt - 4*u_xx = 0, the dispersion relation is omega = 2*k.
        space_freqs = _fft_ic_space_frequencies()
        time_freqs = 2.0 * space_freqs
        frac = _fill_frequency_fractions(time_freqs, TIME_MAX_FREQ, KT)
    elif PROBLEM in ("wave2d", "sch"):
        space_freqs = np.asarray(
            _fft_ic_space_frequencies(),
            dtype=np.float64,
        )
        if PROBLEM == "wave2d":
            # For u_tt - 4*Delta(u) = 0, omega = 2*|k|.
            time_freqs = 2.0 * np.linalg.norm(space_freqs, axis=1)
        elif space_freqs.ndim == 2:
            # For i*psi_t + Delta(psi) = 0, omega = |k|^2.
            time_freqs = np.sum(space_freqs ** 2, axis=1)
        else:
            time_freqs = space_freqs ** 2

        # Different spatial directions may share the same temporal frequency.
        unique_time_freqs = []
        for value in np.asarray(time_freqs).reshape(-1):
            if value <= 1e-10:
                continue
            if all(
                abs(value - old) > 1e-5 * max(1.0, abs(value), abs(old))
                for old in unique_time_freqs
            ):
                unique_time_freqs.append(float(value))

        frac = _fill_frequency_fractions(
            np.asarray(unique_time_freqs, dtype=np.float64),
            TIME_MAX_FREQ,
            KT,
        )
    elif PROBLEM == "dvwe42":
        modes = _dvwe_time_modes()[:KT]
        time_scales = np.asarray([
            _dvwe_time_mode_scale(roots) for roots in modes
        ])
        # Silent clipping would change the PDE-derived roots. Keep them
        # inside the existing sigmoid parameterization's representable range.
        if np.any(time_scales < TIME_MAX_FREQ * 1e-6) or np.any(
            time_scales > TIME_MAX_FREQ * (1.0 - 1e-6)
        ):
            raise ValueError(
                "TIME_MAX_FREQ does not cover the IC-FFT-derived DVWE "
                f"temporal scales: {time_scales.tolist()}"
            )
        frac = _fill_frequency_fractions(time_scales, TIME_MAX_FREQ, KT)
    else:
        frac = _default_frequency_fractions(KT)
    return _logit(frac)


def time_frequency_features(t, time_freq):
    """Two real features per slot, including both DVWE characteristic roots.

    Positive root magnitudes are scales, not oscillation frequencies: real
    roots must produce exp(s*t), rather than sin(|s|*t)/cos(|s|*t).
    Preset slots and all other PDE branches retain their Fourier features.
    """
    modes = _dvwe_time_modes()[:KT] if PROBLEM == "dvwe42" else ()
    features = []
    for i, frequency in enumerate(time_freq):
        if i >= len(modes):
            features.extend([jnp.sin(frequency * t), jnp.cos(frequency * t)])
            continue

        roots = modes[i]
        scale = _dvwe_time_mode_scale(roots)
        normalized_roots = roots / scale
        tolerance = 1e-10 * max(1.0, scale)
        if np.max(np.abs(roots.imag)) > tolerance:
            decay = float(np.mean(normalized_roots.real)) * frequency
            omega = float(np.max(np.abs(normalized_roots.imag))) * frequency
            envelope = jnp.exp(decay * t)
            features.extend([
                envelope * jnp.sin(omega * t),
                envelope * jnp.cos(omega * t),
            ])
        elif abs(roots[0] - roots[1]) <= tolerance:
            rate = float(np.mean(normalized_roots.real)) * frequency
            envelope = jnp.exp(rate * t)
            features.extend([envelope, (t / T_FINAL) * envelope])
        else:
            features.extend([
                jnp.exp(float(normalized_roots[0].real) * frequency * t),
                jnp.exp(float(normalized_roots[1].real) * frequency * t),
            ])
    return features


def _init_space_raw():
    if SPACE_DIM == 1:
        if PROBLEM in ("wave", "sch"):
            space_freqs = _fft_ic_space_frequencies()
            frac = _fill_frequency_fractions(space_freqs, SPACE_MAX_FREQ, KS)
        else:
            frac = _default_frequency_fractions(KS)
        return _logit(frac).reshape(KS, 1)

    frac = _default_frequency_fractions(KS)
    arr = np.full((KS, 2), _logit(1e-4), dtype=np.float64)

    if PROBLEM in ("dvwe42", "wave2d", "sch"):
        # Initialize the 2D Fourier vectors with the actual FFT-refined
        # wavevectors extracted from the initial field, without inserting
        # the frequencies from the exact solution. FFT vectors occupy the
        # first rows. Remaining rows scan the entire preset table from its
        # beginning and skip vectors that duplicate an accepted row.
        wavevectors = np.asarray(
            _fft_ic_space_frequencies(),
            dtype=np.float64,
        ).reshape(-1, 2)
        used = min(KS, wavevectors.shape[0])
        accepted_fractions = []

        for i in range(used):
            # Raw Fourier parameters store positive component magnitudes.
            # Example 4.2 applies FFT-derived signs in the spatial phase.
            physical_fraction = np.clip(
                np.abs(wavevectors[i]) / SPACE_MAX_FREQ,
                0.0,
                1.0 - 1e-6,
            )
            accepted_fractions.append(physical_fraction)
            encoded_fraction = np.clip(
                physical_fraction,
                1e-6,
                1.0 - 1e-6,
            )
            arr[i, :] = _logit(encoded_fraction)

        next_row = used
        for preset_fraction in frac:
            if next_row >= KS:
                break

            axis = next_row % 2
            candidate = np.zeros(2, dtype=np.float64)
            candidate[axis] = float(preset_fraction)
            if all(
                np.linalg.norm(candidate - old) > 1e-3
                for old in accepted_fractions
            ):
                arr[next_row, axis] = _logit(preset_fraction)
                accepted_fractions.append(candidate)
                next_row += 1

        if next_row != KS:
            raise ValueError(
                "The preset frequency table cannot fill all 2D spatial slots "
                "after duplicate removal"
            )
        return arr

    for i in range(KS):
        axis = i % 2
        arr[i, axis] = _logit(frac[i])
    return arr


def _space_direction_signs():
    """Preserve signed 2D FFT directions for the diagonal modes of Example 4.2."""
    signs = np.ones((KS, SPACE_DIM), dtype=np.float64)
    if PROBLEM == "dvwe42":
        modes = np.asarray(_fft_ic_space_frequencies()).reshape(-1, SPACE_DIM)
        used = min(KS, modes.shape[0])
        signs[:used] = np.where(modes[:used] < 0.0, -1.0, 1.0)
    return signs


def _fft_time_mode_count():
    """Number of distinct time frequencies obtained from the IC-FFT modes."""
    if PROBLEM == "dvwe42":
        return min(KT, len(_dvwe_time_modes()))
    if PROBLEM == "wave" and SPACE_DIM == 1:
        return min(KT, np.asarray(_fft_ic_space_frequencies()).size)
    if PROBLEM not in ("wave2d", "sch"):
        return 0

    wavevectors = np.asarray(_fft_ic_space_frequencies(), dtype=np.float64)
    if wavevectors.ndim != 2:
        return min(KT, wavevectors.size)
    if PROBLEM == "wave2d":
        values = 2.0 * np.linalg.norm(wavevectors, axis=1)
    else:
        values = np.sum(wavevectors ** 2, axis=1)

    unique_values = []
    for value in values:
        if value > 1e-10 and all(
            abs(value - old) > 1e-5 * max(1.0, abs(value), abs(old))
            for old in unique_values
        ):
            unique_values.append(float(value))
    return min(KT, len(unique_values))


def _init_time_gate_logits(key, shape):
    """Start from the FFT prior without freezing the adaptive time gates.

    Zero logits give every channel an identical gate of 0.5.  In the present
    high-frequency example that lets the low-frequency preset table and the
    Legendre channels dominate the early optimization even though the first
    two frequencies came from the IC-FFT.  The values below encode source
    confidence only; they do not use the manufactured interior solution.
    """
    if PROBLEM not in ("wave", "wave2d", "sch"):
        return jnp.zeros(shape)
    logits = np.full(shape, PRESET_GATE_LOGIT, dtype=np.float64)
    n_base = LEG_DEGREE + 1
    logits[:n_base] = BASE_GATE_LOGIT
    # Keep the constant channel neutral; suppress only competing variations.
    logits[0] = 0.0
    n_fft = _fft_time_mode_count()
    logits[n_base:n_base + 2 * n_fft] = FFT_GATE_LOGIT
    return jnp.asarray(logits)


def _init_space_gate_logits(key, shape):
    """Give IC-FFT spatial modes priority over polynomial/preset channels."""
    if PROBLEM not in ("dvwe42", "wave", "wave2d", "sch"):
        return jnp.zeros(shape)
    logits = np.full(shape, PRESET_GATE_LOGIT, dtype=np.float64)
    n_base = 1 + max(0, LEG_DEGREE - 1) if SPACE_DIM == 1 else 5
    logits[:n_base] = BASE_GATE_LOGIT
    n_fft = min(
        KS,
        np.asarray(_fft_ic_space_frequencies())
        .reshape(-1, SPACE_DIM)
        .shape[0],
    )
    logits[n_base:n_base + 2 * n_fft] = FFT_GATE_LOGIT
    return jnp.asarray(logits)


def legendre_features(z, degree):
    z = jnp.asarray(z)
    feats = [jnp.ones_like(z)]
    if degree >= 1:
        L_nm1 = jnp.ones_like(z)
        L_n = z
        feats.append(L_n)
        for n in range(1, degree):
            L_np1 = ((2 * n + 1) * z * L_n - n * L_nm1) / (n + 1)
            feats.append(L_np1)
            L_nm1, L_n = L_n, L_np1
    return feats


def exact_dvwe42(xyt):
    """Frequency variant: e**(-t) sin(2*pi*n*x) sin(2*pi*n*y)."""
    x = xyt[..., 0]
    y = xyt[..., 1]
    t = xyt[..., 2]
    return jnp.exp(-t) * jnp.sin(2.0 * jnp.pi * DVWE_FREQ_MULTIPLIER * x) * jnp.sin(2.0 * jnp.pi * DVWE_FREQ_MULTIPLIER * y)


def dvwe42_source(xyt):
    """For any n, f=[1-gamma+8*pi**2*n**2*(xi**2-eta)]*u=0."""
    return jnp.zeros_like(xyt[..., 0])


def exact_wave(xt):
    x = xt[..., 0]
    t = xt[..., 1]
    # High-frequency wave example:
    # u(x,t) = sin(pi*x)*cos(2*pi*t) + 0.5*sin(12*pi*x)*cos(24*pi*t)
    # Corresponding IC: u(x,0)=sin(pi*x)+0.5*sin(12*pi*x), u_t(x,0)=0
    return jnp.sin(jnp.pi * x) * jnp.cos(2.0 * jnp.pi * t) + \
        0.5 * jnp.sin(12.0 * jnp.pi * x) * jnp.cos(24.0 * jnp.pi * t)


def exact_wave2d(xyt):
    """Exact solution of u_tt - 4*(u_xx + u_yy) = 0.

    Integer spatial angular frequencies make both modes periodic on [0, 2*pi]
    and place their initial-condition peaks at integer Fourier modes.
    """
    x = xyt[..., 0]
    y = xyt[..., 1]
    t = xyt[..., 2]
    x_mode = jnp.sin(WAVE2D_KX * x) * jnp.cos(2.0 * WAVE2D_KX * t)
    y_mode = WAVE2D_AMPLITUDE_Y * jnp.sin(WAVE2D_KY * y) * jnp.cos(
        2.0 * WAVE2D_KY * t
    )
    return x_mode + y_mode


def exact_kg(xt):
    x = xt[..., 0]
    y = xt[..., 1]
    t = xt[..., 2]
    return (jnp.sin(M * x) + jnp.sin(M * y)) * jnp.cos(M * t)


def kg_source(xt):
    u = exact_kg(xt)
    return u ** 2


def exact_sch(x, y, t):
    amp = jnp.sin(M * x) + jnp.sin(M * y)
    omega = M ** 2
    real = amp * jnp.cos(omega * t)
    imag = -amp * jnp.sin(omega * t)
    return jnp.stack([real, imag], axis=-1)


def exact_solution(xt):
    if PROBLEM == "dvwe42":
        return exact_dvwe42(xt)
    if PROBLEM == "wave":
        return exact_wave(xt)
    if PROBLEM == "wave2d":
        return exact_wave2d(xt)
    if PROBLEM == "kg":
        return exact_kg(xt)
    return exact_sch(xt[..., 0], xt[..., 1], xt[..., 2])


def exact_initial_time_derivative(xt):
    if PROBLEM == "dvwe42":
        return -exact_dvwe42(xt)
    if PROBLEM in ("wave", "wave2d"):
        x = xt[..., 0]
        return jnp.zeros_like(x)
    if PROBLEM == "kg":
        x = xt[..., 0]
        return jnp.zeros_like(x)
    raise ValueError("Schrodinger does not use a scalar u_t IC.")


class ContinuousAFLTINN(nn.Module):
    t_layers: list
    layers: list

    @nn.compact
    def __call__(self, xt):
        xt = jnp.asarray(xt)
        is_scalar = xt.ndim == 1
        if is_scalar:
            xt = xt.reshape(1, INPUT_DIM)

        spatial = xt[:, :SPACE_DIM]
        t = xt[:, SPACE_DIM:SPACE_DIM + 1]
        t_id = t / T_FINAL
        time_dim = self.t_layers[-1]

        tau = 2.0 * t_id - 1.0
        t_feats = legendre_features(tau, LEG_DEGREE)

        time_raw_freq = self.param(
            "time_raw_freq",
            lambda key, shape: jnp.asarray(_init_time_raw()).reshape(shape),
            (KT,),
        )
        time_freq = TIME_MAX_FREQ * nn.sigmoid(time_raw_freq)
        t_feats.extend(time_frequency_features(t, time_freq))
        F_t = jnp.hstack(t_feats)
        time_gate_logits = self.param(
            "time_gate_logits", _init_time_gate_logits, (F_t.shape[-1],)
        )
        time_gates = nn.sigmoid(time_gate_logits)
        F_t = F_t * time_gates.reshape(1, -1)
        W_t = self.param("W_t", nn.initializers.xavier_uniform(), (F_t.shape[-1], time_dim))
        b_t = self.param("b_t", nn.initializers.zeros, (time_dim,))
        c_hat = jnp.matmul(F_t, W_t) + b_t
        t_alpha = self.param("t_alpha", nn.initializers.ones, (1, time_dim))
        temp_t = (1.0 - t_alpha) * t_id + t_alpha * c_hat

        if SPACE_DIM == 1:
            x_norm = 2.0 * (spatial[:, 0:1] - X_MIN) / (X_MAX - X_MIN) - 1.0
            s_feats = [x_norm]
            s_feats.extend(legendre_features(x_norm, LEG_DEGREE)[2:])
        else:
            x_norm = spatial
            s_feats = [x_norm[:, 0:1], x_norm[:, 1:2], x_norm[:, 0:1] * x_norm[:, 1:2]]
            s_feats.append(x_norm[:, 0:1] ** 2)
            s_feats.append(x_norm[:, 1:2] ** 2)

        space_raw_k = self.param(
            "space_raw_k",
            lambda key, shape: jnp.asarray(_init_space_raw()).reshape(shape),
            (KS, SPACE_DIM),
        )
        space_k = SPACE_MAX_FREQ * nn.sigmoid(space_raw_k)
        if PROBLEM == "dvwe42":
            # Keep FFT wavevector directions without changing parameter count.
            space_k = space_k * jnp.asarray(_space_direction_signs())
        for k_vec in space_k:
            phase = jnp.sum(spatial * k_vec.reshape(1, -1), axis=1, keepdims=True)
            s_feats.append(jnp.sin(phase))
            s_feats.append(jnp.cos(phase))
        z = jnp.hstack(s_feats)
        space_gate_logits = self.param(
            "space_gate_logits", _init_space_gate_logits, (z.shape[-1],)
        )
        space_gates = nn.sigmoid(space_gate_logits)
        z = z * space_gates.reshape(1, -1)

        for i in range(len(self.layers) - 2):
            in_dim = self.layers[i]
            out_dim = self.layers[i + 1]
            aW = self.param(f"aW{i}", nn.initializers.zeros, (in_dim, out_dim))
            ab = self.param(f"ab{i}", nn.initializers.xavier_uniform(), (1, out_dim))
            bW = self.param(f"bW{i}", nn.initializers.xavier_uniform(), (in_dim, out_dim))
            bb = self.param(f"bb{i}", nn.initializers.zeros, (out_dim,))
            coef_w = temp_t[..., 2 * i:2 * i + 1]
            coef_b = temp_t[..., 2 * i + 1:2 * i + 2]
            z = jnp.tanh(jnp.matmul(z, aW) * coef_w + ab * coef_b + jnp.matmul(z, bW) + bb)

        aW_out = self.param("aWout", nn.initializers.zeros, (self.layers[-2], self.layers[-1]))
        bW_out = self.param("bWout", nn.initializers.xavier_uniform(), (self.layers[-2], self.layers[-1]))
        coef_out = temp_t[..., -1:]
        y = jnp.matmul(z, aW_out) * coef_out + jnp.matmul(z, bW_out)
        if OUTPUT_DIM == 1:
            y = jnp.squeeze(y, axis=-1)
            if is_scalar:
                return y[0]
            return y
        if is_scalar:
            return y[0]
        return y


def sample_collocation(rng, n):
    if PROBLEM == "wave":
        k1, k2 = random.split(rng)
        x = random.uniform(k1, (n, 1), minval=X_MIN, maxval=X_MAX)
        t = random.uniform(k2, (n, 1), minval=0.0, maxval=T_FINAL)
        return jnp.hstack([x, t])
    k1, k2, k3 = random.split(rng, 3)
    x = random.uniform(k1, (n, 1), minval=X_MIN, maxval=X_MAX)
    y = random.uniform(k2, (n, 1), minval=X_MIN, maxval=X_MAX)
    t = random.uniform(k3, (n, 1), minval=0.0, maxval=T_FINAL)
    return jnp.hstack([x, y, t])


def sample_ic(rng, n):
    if PROBLEM == "wave":
        x = random.uniform(rng, (n, 1), minval=X_MIN, maxval=X_MAX)
        t = jnp.zeros_like(x)
        return jnp.hstack([x, t])
    k1, k2 = random.split(rng)
    x = random.uniform(k1, (n, 1), minval=X_MIN, maxval=X_MAX)
    y = random.uniform(k2, (n, 1), minval=X_MIN, maxval=X_MAX)
    t = jnp.zeros_like(x)
    return jnp.hstack([x, y, t])


def sample_bc(rng, n):
    if PROBLEM == "wave":
        k1 = rng
        n_left = n // 2
        n_right = n - n_left
        t = random.uniform(k1, (n, 1), minval=0.0, maxval=T_FINAL)
        x = jnp.vstack([X_MIN * jnp.ones((n_left, 1)), X_MAX * jnp.ones((n_right, 1))])
        return jnp.hstack([x, t])
    k1, k2, k3 = random.split(rng, 3)
    n_side = n // 4
    rest = n - 3 * n_side
    t = random.uniform(k1, (n, 1), minval=0.0, maxval=T_FINAL)
    a = random.uniform(k2, (n, 1), minval=X_MIN, maxval=X_MAX)
    b = random.uniform(k3, (n, 1), minval=X_MIN, maxval=X_MAX)
    pts = [
        jnp.hstack([X_MIN * jnp.ones((n_side, 1)), a[:n_side], t[:n_side]]),
        jnp.hstack([X_MAX * jnp.ones((n_side, 1)), a[n_side:2 * n_side], t[n_side:2 * n_side]]),
        jnp.hstack([b[2 * n_side:3 * n_side], X_MIN * jnp.ones((n_side, 1)), t[2 * n_side:3 * n_side]]),
        jnp.hstack([b[3 * n_side:], X_MAX * jnp.ones((rest, 1)), t[3 * n_side:]]),
    ]
    return jnp.vstack(pts)


def make_test_grid():
    if PROBLEM == "wave":
        x = jnp.linspace(X_MIN, X_MAX, 256)
        t = jnp.linspace(0.0, T_FINAL, 201)
        TT, XX = jnp.meshgrid(t, x, indexing="ij")
        xt = jnp.hstack([XX.reshape(-1, 1), TT.reshape(-1, 1)])
        exact = exact_solution(xt).reshape(TT.shape)
        return (XX, TT), xt, exact
    if PROBLEM == "sch":
        x = jnp.linspace(X_MIN, X_MAX, 51)
        y = jnp.linspace(X_MIN, X_MAX, 51)
        t = jnp.linspace(0.0, T_FINAL, 51)
        XX, YY, TT = jnp.meshgrid(x, y, t, indexing="ij")
        xt = jnp.hstack([XX.reshape(-1, 1), YY.reshape(-1, 1), TT.reshape(-1, 1)])
        exact = exact_solution(xt).reshape(XX.shape + (2,))
        return (XX, YY, TT), xt, exact
    x = jnp.linspace(X_MIN, X_MAX, 51)
    y = jnp.linspace(X_MIN, X_MAX, 51)
    t = jnp.linspace(0.0, T_FINAL, 51)
    XX, YY, TT = jnp.meshgrid(x, y, t, indexing="ij")
    xt = jnp.hstack([XX.reshape(-1, 1), YY.reshape(-1, 1), TT.reshape(-1, 1)])
    exact = exact_solution(xt).reshape(XX.shape)
    return (XX, YY, TT), xt, exact


def make_kernels(model):
    def u_batch(params, xt_batch):
        return model.apply({"params": params}, xt_batch)

    @jax.jit
    def first_derivative(params, xt_batch, dim):
        v = jnp.zeros_like(xt_batch).at[:, dim].set(1.0)
        _, tangent = jvp(lambda xs: u_batch(params, xs), (xt_batch,), (v,))
        return tangent

    @jax.jit
    def second_derivative(params, xt_batch, dim):
        v = jnp.zeros_like(xt_batch).at[:, dim].set(1.0)

        def first_tangent(xs):
            _, tangent = jvp(lambda x_in: u_batch(params, x_in), (xs,), (v,))
            return tangent

        _, second = jvp(first_tangent, (xt_batch,), (v,))
        return second

    return jax.jit(u_batch), first_derivative, second_derivative


def build_loss_and_steps(model):
    u_batch, first_derivative, second_derivative = make_kernels(model)

    @jax.jit
    def laplacian_time_derivative(params, xyt_batch):
        vt = jnp.zeros_like(xyt_batch).at[:, 2].set(1.0)

        def spatial_second(xs, axis):
            v = jnp.zeros_like(xs).at[:, axis].set(1.0)

            def spatial_first(zs):
                return jvp(lambda ws: u_batch(params, ws), (zs,), (v,))[1]

            return jvp(spatial_first, (xs,), (v,))[1]

        def laplacian(xs):
            return spatial_second(xs, 0) + spatial_second(xs, 1)

        return jvp(laplacian, (xyt_batch,), (vt,))[1]

    def residual_blocks(params, coll_xt, ic_xt, bc_xt):
        if PROBLEM == "dvwe42":
            u_lap = (
                second_derivative(params, coll_xt, 0)
                + second_derivative(params, coll_xt, 1)
            )
            u_t = first_derivative(params, coll_xt, 2)
            u_tt = second_derivative(params, coll_xt, 2)
            lap_u_t = laplacian_time_derivative(params, coll_xt)
            res_pde = (
                u_tt + DVWE_GAMMA * u_t - DVWE_ETA * lap_u_t
                - DVWE_XI ** 2 * u_lap - dvwe42_source(coll_xt)
            )
            res_ic = ic_lambda * (u_batch(params, ic_xt) - exact_solution(ic_xt))
            res_diff = first_derivative(params, ic_xt, 2) - exact_initial_time_derivative(ic_xt)
            res_bc = bc_lambda * (u_batch(params, bc_xt) - exact_solution(bc_xt))
            return res_pde.reshape(-1, 1), res_ic.reshape(-1, 1), res_diff.reshape(-1, 1), res_bc.reshape(-1, 1)

        if PROBLEM == "wave":
            u_xx = second_derivative(params, coll_xt, 0)
            u_tt = second_derivative(params, coll_xt, 1)
            res_pde = u_tt - 4.0 * u_xx
            pred_ic = u_batch(params, ic_xt)
            res_ic = ic_lambda * (pred_ic - exact_solution(ic_xt))
            res_diff = first_derivative(params, ic_xt, 1) - exact_initial_time_derivative(ic_xt)
            res_bc = bc_lambda * (u_batch(params, bc_xt) - exact_solution(bc_xt))
            return res_pde.reshape(-1, 1), res_ic.reshape(-1, 1), res_diff.reshape(-1, 1), res_bc.reshape(-1, 1)

        if PROBLEM == "wave2d":
            u_xx = second_derivative(params, coll_xt, 0)
            u_yy = second_derivative(params, coll_xt, 1)
            u_tt = second_derivative(params, coll_xt, 2)
            res_pde = u_tt - 4.0 * (u_xx + u_yy)
            pred_ic = u_batch(params, ic_xt)
            res_ic = ic_lambda * (pred_ic - exact_solution(ic_xt))
            res_diff = first_derivative(params, ic_xt, 2) - exact_initial_time_derivative(ic_xt)
            res_bc = bc_lambda * (u_batch(params, bc_xt) - exact_solution(bc_xt))
            return res_pde.reshape(-1, 1), res_ic.reshape(-1, 1), res_diff.reshape(-1, 1), res_bc.reshape(-1, 1)

        if PROBLEM == "kg":
            u = u_batch(params, coll_xt)
            u_xx = second_derivative(params, coll_xt, 0)
            u_yy = second_derivative(params, coll_xt, 1)
            u_tt = second_derivative(params, coll_xt, 2)
            res_pde = u_tt - u_xx - u_yy + u ** 2 - kg_source(coll_xt)
            pred_ic = u_batch(params, ic_xt)
            res_ic = ic_lambda * (pred_ic - exact_solution(ic_xt))
            res_diff = first_derivative(params, ic_xt, 2) - exact_initial_time_derivative(ic_xt)
            res_bc = bc_lambda * (u_batch(params, bc_xt) - exact_solution(bc_xt))
            return res_pde.reshape(-1, 1), res_ic.reshape(-1, 1), res_diff.reshape(-1, 1), res_bc.reshape(-1, 1)

        psi = u_batch(params, coll_xt)
        psi_t = first_derivative(params, coll_xt, 2)
        psi_xx = second_derivative(params, coll_xt, 0)
        psi_yy = second_derivative(params, coll_xt, 1)
        u = psi[:, 0]
        v = psi[:, 1]
        u_t = psi_t[:, 0]
        v_t = psi_t[:, 1]
        u_lap = psi_xx[:, 0] + psi_yy[:, 0]
        v_lap = psi_xx[:, 1] + psi_yy[:, 1]
        res_real = -v_t + u_lap
        res_imag = u_t + v_lap
        res_pde = jnp.stack([res_real, res_imag], axis=-1)
        res_ic = ic_lambda * (u_batch(params, ic_xt) - exact_solution(ic_xt))
        res_bc = bc_lambda * (u_batch(params, bc_xt) - exact_solution(bc_xt))
        return res_pde.reshape(-1, 2), res_ic.reshape(-1, 2), res_bc.reshape(-1, 2)

    def data_loss(params, coll_xt, ic_xt, bc_xt):
        blocks = residual_blocks(params, coll_xt, ic_xt, bc_xt)
        losses = [jnp.mean(b ** 2) for b in blocks]
        return sum(losses), losses

    def gated_loss(params, coll_xt, ic_xt, bc_xt, data_xt):
        total, losses = data_loss(params, coll_xt, ic_xt, bc_xt)
        data_pred = u_batch(params, data_xt)
        data_exact = exact_solution(data_xt)
        data_loss_value = jnp.mean((data_pred.reshape(data_exact.shape) - data_exact) ** 2)
        reg = GATE_L1 * (
            jnp.mean(nn.sigmoid(params["time_gate_logits"]))
            + jnp.mean(nn.sigmoid(params["space_gate_logits"]))
        )
        return ADAM_RES_WEIGHT * total + DATA_WEIGHT * data_loss_value + reg, losses + [data_loss_value]

    @jax.jit
    def adam_loss(params, coll_xt, ic_xt, bc_xt, data_xt):
        return gated_loss(params, coll_xt, ic_xt, bc_xt, data_xt)

    if PROBLEM == "sch":
        pde_single = lambda p, xt: residual_blocks(p, xt[None, :], ic_dummy, bc_dummy)[0][0]
        ic_single = lambda p, xt: residual_blocks(p, coll_dummy, xt[None, :], bc_dummy)[1][0]
        bc_single = lambda p, xt: residual_blocks(p, coll_dummy, ic_dummy, xt[None, :])[2][0]
        jac_fns = [
            jax.jacrev(pde_single, argnums=0),
            jax.jacrev(ic_single, argnums=0),
            jax.jacrev(bc_single, argnums=0),
        ]
    else:
        pde_single = lambda p, xt: residual_blocks(p, xt[None, :], ic_dummy, bc_dummy)[0][0]
        ic_single = lambda p, xt: residual_blocks(p, coll_dummy, xt[None, :], bc_dummy)[1][0]
        diff_single = lambda p, xt: residual_blocks(p, coll_dummy, xt[None, :], bc_dummy)[2][0]
        bc_single = lambda p, xt: residual_blocks(p, coll_dummy, ic_dummy, xt[None, :])[3][0]
        jac_fns = [
            jax.jacrev(pde_single, argnums=0),
            jax.jacrev(ic_single, argnums=0),
            jax.jacrev(diff_single, argnums=0),
            jax.jacrev(bc_single, argnums=0),
        ]

    def vmap_jac(jac_single, xt_batch, params, chunk=8000):
        outs = []
        for i in range(0, xt_batch.shape[0], chunk):
            outs.append(jax.vmap(lambda xt: jac_single(params, xt))(xt_batch[i:i + chunk]))
        return jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *outs)

    def train_step_lm(params, coll_xt, ic_xt, bc_xt):
        blocks = residual_blocks(params, coll_xt, ic_xt, bc_xt)
        jacs = []
        batches = [coll_xt, ic_xt]
        if PROBLEM != "sch":
            batches.append(ic_xt)
        batches.append(bc_xt)
        for jac_fn, batch in zip(jac_fns, batches):
            jacs.append(vmap_jac(jac_fn, batch, params))
        return blocks, jacs

    return adam_loss, data_loss, train_step_lm


def flatten_jac(grad_params, update_keys, params):
    first_key = update_keys[0]
    n_rows = jnp.size(grad_params[first_key]) // jnp.size(params[first_key])
    mats = []
    for key in update_keys:
        mats.append(grad_params[key].reshape(n_rows, jnp.size(params[key])))
    return jnp.hstack(mats)


def add_dp(params, dp, update_keys, step_scale=1.0):
    new_params = copy.deepcopy(params)
    pos = 0
    for key in update_keys:
        num = jnp.size(params[key])
        new_params[key] = params[key] + step_scale * dp[pos:pos + num].reshape(params[key].shape)
        pos += num
    return new_params


def rel_l2(model, params, xt_test, exact):
    pred = model.apply({"params": params}, xt_test)
    err = np.asarray(exact) - np.asarray(pred).reshape(np.asarray(exact).shape)
    denom = np.sqrt(np.mean(np.asarray(exact).reshape(-1) ** 2))
    return float(np.sqrt(np.mean(err.reshape(-1) ** 2)) / denom)


def report_frequencies(params):
    tf = np.asarray(TIME_MAX_FREQ * jax.nn.sigmoid(params["time_raw_freq"]))
    tg = np.asarray(jax.nn.sigmoid(params["time_gate_logits"]))
    sk = np.asarray(SPACE_MAX_FREQ * jax.nn.sigmoid(params["space_raw_k"]))
    if PROBLEM == "dvwe42":
        sk = sk * _space_direction_signs()
    sg = np.asarray(jax.nn.sigmoid(params["space_gate_logits"]))
    if PROBLEM == "dvwe42":
        print("fixed temporal mode scales / preset frequencies:", ", ".join(f"{v:.6g}" for v in tf))
        for i, roots in enumerate(_dvwe_time_modes()[:KT]):
            actual_roots = roots * tf[i] / _dvwe_time_mode_scale(roots)
            print(f"  IC-FFT/PDE temporal roots, slot {i}: {actual_roots.tolist()}")
    else:
        print("learned time frequencies:", ", ".join(f"{v:.6g}" for v in tf))
    print("time gates top:")
    names = [f"L{n}" for n in range(LEG_DEGREE + 1)]
    for i in range(KT):
        if PROBLEM == "dvwe42" and i < _fft_time_mode_count():
            names.extend([f"DVWE mode {i}, feature 1", f"DVWE mode {i}, feature 2"])
        else:
            names.extend([f"sin(w{i}t={tf[i]:.4g})", f"cos(w{i}t={tf[i]:.4g})"])
    for name, value in sorted(zip(names, tg), key=lambda x: -x[1])[:10]:
        print(f"  {name}: {value:.6f}")
    print("learned space frequencies/vectors:")
    for i, row in enumerate(sk):
        print(f"  k{i}: " + ", ".join(f"{v:.6g}" for v in row))
    print("space gates top:")
    if SPACE_DIM == 1:
        snames = ["x_norm"] + [f"Lx{n}" for n in range(2, LEG_DEGREE + 1)]
    else:
        snames = ["x", "y", "xy", "x2", "y2"]
    for i in range(KS):
        if SPACE_DIM == 1:
            snames.extend([f"sin(k{i}x={sk[i,0]:.4g})", f"cos(k{i}x={sk[i,0]:.4g})"])
        else:
            snames.extend([f"sin(k{i}.r)", f"cos(k{i}.r)"])
    for name, value in sorted(zip(snames, sg), key=lambda x: -x[1])[:10]:
        print(f"  {name}: {value:.6f}")


def save_plot(model, params, grids, xt_test, exact, rel):
    pred = np.asarray(model.apply({"params": params}, xt_test)).reshape(np.asarray(exact).shape)

    if PROBLEM == "sch":
        XX, YY, TT = grids
        tidx = TT.shape[-1] // 2

        exact_abs = np.sqrt(np.sum(np.asarray(exact) ** 2, axis=-1))
        pred_abs = np.sqrt(np.sum(pred ** 2, axis=-1))
        error_abs = np.sqrt(np.sum((np.asarray(exact) - pred) ** 2, axis=-1))

        coord_1 = np.asarray(XX)[:, :, tidx]
        coord_2 = np.asarray(YY)[:, :, tidx]
        exact_field = exact_abs[:, :, tidx]
        pred_field = pred_abs[:, :, tidx]
        error_field = error_abs[:, :, tidx]
        xlabel = "x"
        ylabel = "y"
        equal_aspect = True

    elif PROBLEM in ("dvwe42", "wave2d", "kg"):
        XX, YY, TT = grids
        tidx = TT.shape[-1] // 2

        coord_1 = np.asarray(XX)[:, :, tidx]
        coord_2 = np.asarray(YY)[:, :, tidx]
        exact_field = np.asarray(exact)[:, :, tidx]
        pred_field = pred[:, :, tidx]
        error_field = np.abs(exact_field - pred_field)
        xlabel = "x"
        ylabel = "y"
        equal_aspect = True

    else:
        XX, TT = grids

        coord_1 = np.asarray(TT)
        coord_2 = np.asarray(XX)
        exact_field = np.asarray(exact)
        pred_field = pred
        error_field = np.abs(exact_field - pred_field)
        xlabel = "t"
        ylabel = "x"
        equal_aspect = False

    if PROBLEM == "dvwe42":
        filename_prefix = "Unified_Continuous_AFL_TINN_dvwe42_dispersion"
    elif PROBLEM == "wave2d":
        filename_prefix = (
            "Unified_Continuous_AFL_TINN_wave2d_"
            f"kx{WAVE2D_KX}_ky{WAVE2D_KY}"
        )
    else:
        filename_prefix = f"Unified_Continuous_AFL_TINN_{PROBLEM}_m{int(M)}"

    def plot_single_field(field, save_name, cmap="rainbow"):
        fig, ax = make_result_figure()
        contour = ax.contourf(
            coord_1,
            coord_2,
            field,
            levels=50,
            cmap=cmap,
        )
        add_result_colorbar(fig, contour)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if equal_aspect:
            ax.set_aspect("equal", adjustable="box")
        style_result_axes(ax)

        # 保持第一篇图幅、色条和坐标轴格式；仅在保存时防止标签被裁剪。
        fig.savefig(
            save_name,
            dpi=1000,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)

    plot_single_field(
        pred_field,
        f"{filename_prefix}_prediction.png",
        cmap="rainbow",
    )
    plot_single_field(
        exact_field,
        f"{filename_prefix}_exact.png",
        cmap="rainbow",
    )
    plot_single_field(
        error_field,
        f"{filename_prefix}_error.png",
        cmap="coolwarm",
    )


print("Unified Continuous Adaptive-Fourier-Legendre TINN")
if PROBLEM == "wave2d":
    print(
        f"problem={PROBLEM}, kx={WAVE2D_KX}, ky={WAVE2D_KY}, "
        f"amplitude_y={WAVE2D_AMPLITUDE_Y:g}, "
        f"input_dim={INPUT_DIM}, output_dim={OUTPUT_DIM}"
    )
elif PROBLEM == "dvwe42":
    print(f"problem={PROBLEM}, input_dim={INPUT_DIM}, output_dim={OUTPUT_DIM}")
else:
    print(f"problem={PROBLEM}, m={M:g}, input_dim={INPUT_DIM}, output_dim={OUTPUT_DIM}")
print(f"Adam epochs={ADAM_EPOCH}, LM epochs={LM_EPOCH}, lr={LR}, KT={KT}, KS={KS}")
print(f"time max freq={TIME_MAX_FREQ:g}, space max freq={SPACE_MAX_FREQ:g}, gate_l1={GATE_L1:g}, data_weight={DATA_WEIGHT:g}, adam_res_weight={ADAM_RES_WEIGHT:g}")
print(
    "FFT-prior gate logits: "
    f"fft={FFT_GATE_LOGIT:g}, preset={PRESET_GATE_LOGIT:g}, base={BASE_GATE_LOGIT:g}"
)

total_start = time.time()
TRAIN_SEED = int(os.environ.get("TRAIN_SEED", "4"))
key = random.PRNGKey(TRAIN_SEED)
print(f"frequency multiplier={DVWE_FREQ_MULTIPLIER}, spatial angular frequency={2*np.pi*DVWE_FREQ_MULTIPLIER:.12g}, seed={TRAIN_SEED}")
# Dummy globals used by the per-point jacobian closures.
coll_dummy = jnp.zeros((1, INPUT_DIM))
ic_dummy = jnp.zeros((1, INPUT_DIM))
bc_dummy = jnp.zeros((1, INPUT_DIM))

if SPACE_DIM == 1:
    space_input_dim = 1 + max(0, LEG_DEGREE - 1) + 2 * KS
else:
    space_input_dim = 5 + 2 * KS
model = ContinuousAFLTINN([1, 10, 10, 5], [space_input_dim, 20, 20, OUTPUT_DIM])
params = unfreeze(model.init(key, jnp.zeros((1, INPUT_DIM)))["params"])
param_keys = list(params.keys())
print("param keys:", param_keys)
print("total parameter:", sum(int(np.size(np.asarray(params[k]))) for k in param_keys))
print("frozen in LM:", ["time_raw_freq", "space_raw_k"])

grids, xt_test, exact_test = make_test_grid()
adam_loss, data_loss, train_step_lm = build_loss_and_steps(model)

N_COLL = int(os.environ.get("N_COLL", "5000" if PROBLEM != "kg" else "7000"))
N_IC = int(os.environ.get("N_IC", "600" if PROBLEM != "kg" else "1200"))
N_BC = int(os.environ.get("N_BC", "400" if PROBLEM != "kg" else "800"))
N_DATA = int(os.environ.get("N_DATA", "2000" if PROBLEM != "kg" else "3000"))

# Use exactly the same PRNG split as the original TINN baseline so that
# kc, ki and kb generate the same PDE, IC and BC training points.
key, kc, ki, kb = random.split(key, 4)
batch_coll_xt = sample_collocation(kc, N_COLL)
batch_ic_xt = sample_ic(ki, N_IC)
batch_bc_xt = sample_bc(kb, N_BC)

# DATA_WEIGHT is fixed at 0, so these points are used only to report the
# diagnostic exact-solution data error and do not participate in training.
# Generate them from an independent key to avoid changing kc, ki or kb.
kd = random.PRNGKey(4004)
batch_data_xt = sample_collocation(kd, N_DATA)

_ = adam_loss(params, batch_coll_xt[:8], batch_ic_xt[:4], batch_bc_xt[:4], batch_data_xt[:8])
if LM_EPOCH > 0 and USE_LM:
    _ = train_step_lm(params, batch_coll_xt[:4], batch_ic_xt[:3], batch_bc_xt[:3])

start = time.time()
opt = optax.adam(LR)
opt_state = opt.init(params)


@jax.jit
def adam_step(params, opt_state, coll, ic, bc, data):
    (loss_value, parts), grads = jax.value_and_grad(adam_loss, has_aux=True)(params, coll, ic, bc, data)
    # Frequencies are initialized from IC-FFT + the corresponding PDE dispersion relation and kept fixed.
    # Gate parameters and network weights are still trained by Adam.
    grads = {
        k: (jnp.zeros_like(v) if k in ("time_raw_freq", "space_raw_k") else v)
        for k, v in grads.items()
    }
    updates, opt_state = opt.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss_value, parts


for step in range(ADAM_EPOCH):
    params, opt_state, loss_value, parts = adam_step(params, opt_state, batch_coll_xt, batch_ic_xt, batch_bc_xt, batch_data_xt)
    if step % PRINT_INTERVAL == 0 or step == ADAM_EPOCH - 1:
        r = rel_l2(model, params, xt_test, exact_test)
        p = [float(x) for x in parts]
        print(f"ADAM {step + 1:5d} | rel-L2={r:.3e} | loss={float(loss_value):.3e} | parts={[f'{v:.3e}' for v in p]} | time={time.time()-start:.1f}s")

if USE_LM and LM_EPOCH > 0:
    update_keys = [k for k in param_keys if k not in ("time_raw_freq", "space_raw_k")]
    mu = 1e-2
    div_factor = 1.3
    mul_factor = 1.7
    min_mu = 1e-10
    max_mu = 1e8
    for step in range(LM_EPOCH):
        blocks, jacs = train_step_lm(params, batch_coll_xt, batch_ic_xt, batch_bc_xt)
        mats = []
        vecs = []
        for block, jac in zip(blocks, jacs):
            b = block.reshape(-1)
            mats.append(flatten_jac(jac, update_keys, params) / jnp.sqrt(b.size))
            vecs.append(b / jnp.sqrt(b.size))
        J_mat = jnp.concatenate(mats, axis=0)
        L_vec = jnp.concatenate(vecs, axis=0)
        loss_now = sum(jnp.mean(b ** 2) for b in blocks)
        I = jnp.eye(J_mat.shape[1])
        lhs = J_mat.T @ J_mat
        rhs = -J_mat.T @ L_vec
        accepted = False
        local_mu = mu
        for _ in range(8):
            dp = jnp.linalg.solve(lhs + local_mu * I, rhs)
            params_trial = add_dp(params, dp, update_keys)
            trial_loss, _ = data_loss(params_trial, batch_coll_xt, batch_ic_xt, batch_bc_xt)
            if jnp.isfinite(trial_loss) and trial_loss < loss_now:
                params = params_trial
                mu = max(local_mu / div_factor, min_mu)
                accepted = True
                break
            local_mu = min(local_mu * mul_factor, max_mu)
        if not accepted:
            mu = local_mu

        if step % PRINT_INTERVAL == 0 or step == LM_EPOCH - 1:
            r = rel_l2(model, params, xt_test, exact_test)
            print(f"LM   {step + 1:5d} | rel-L2={r:.3e} | loss={float(loss_now):.3e} | mu={mu:.3e} | accepted={int(accepted)} | time={time.time()-start:.1f}s")

final_rel = rel_l2(model, params, xt_test, exact_test)
final_loss, final_parts = data_loss(params, batch_coll_xt, batch_ic_xt, batch_bc_xt)
print("the final Loss: %.5e" % float(final_loss))
print("final loss parts:", [float(x) for x in final_parts])
print("total time:", time.time() - total_start)
print("Final rel-L2-Error: %.5e" % final_rel)
report_frequencies(params)
save_plot(model, params, grids, xt_test, exact_test, final_rel)



# Diagnostics only: no changes to training, losses, sampling, or optimizers.
import json

final_prediction = np.asarray(model.apply({"params": params}, xt_test)).reshape(np.asarray(exact_test).shape)
final_abs_linf = float(np.max(np.abs(np.asarray(exact_test) - final_prediction)))
final_rel_linf = final_abs_linf / float(np.max(np.abs(np.asarray(exact_test))))
print("Final absolute L-infinity-Error: %.12e" % final_abs_linf)
print("Final relative L-infinity-Error: %.12e" % final_rel_linf)
np.savez("trained_params_dispersion.npz", **{k: np.asarray(v) for k, v in params.items()})

# Off-grid validation guards against aliasing in the original 51x51x51 grid.
validation_rng = np.random.default_rng(20261006)
validation_xt = validation_rng.random((65536, INPUT_DIM))
validation_xt[:, :SPACE_DIM] = X_MIN + (X_MAX - X_MIN) * validation_xt[:, :SPACE_DIM]
validation_xt[:, SPACE_DIM] *= T_FINAL
validation_prediction = np.concatenate([
    np.asarray(model.apply({"params": params}, jnp.asarray(validation_xt[i:i+4096]))).reshape(-1)
    for i in range(0, len(validation_xt), 4096)
])
validation_exact = np.asarray(exact_solution(jnp.asarray(validation_xt))).reshape(-1)
validation_error = validation_prediction - validation_exact
validation_rel_l2 = float(np.linalg.norm(validation_error) / np.linalg.norm(validation_exact))
validation_linf = float(np.max(np.abs(validation_error)))
print("Off-grid relative L2 error: %.12e" % validation_rel_l2)
print("Off-grid absolute L-infinity error: %.12e" % validation_linf)
metrics = {
    "method": "fft_tinn_dvwe_dispersion", "frequency_multiplier": DVWE_FREQ_MULTIPLIER,
    "angular_frequency": float(2*np.pi*DVWE_FREQ_MULTIPLIER), "seed": TRAIN_SEED,
    "adam_epochs": ADAM_EPOCH, "lm_epochs": LM_EPOCH,
    "n_coll": N_COLL, "n_ic": N_IC, "n_bc": N_BC, "data_weight": DATA_WEIGHT,
    "trainable_parameters": sum(int(np.size(np.asarray(params[k]))) for k in update_keys),
    "final_loss": float(final_loss), "relative_l2": float(final_rel),
    "absolute_linf": final_abs_linf, "relative_linf": final_rel_linf,
    "validation_points": len(validation_xt), "validation_relative_l2": validation_rel_l2,
    "validation_absolute_linf": validation_linf,
    "elapsed_seconds_including_diagnostics": time.time() - total_start,
}
with open("metrics_dispersion.json", "w", encoding="utf-8") as metrics_file:
    json.dump(metrics, metrics_file, indent=2)
