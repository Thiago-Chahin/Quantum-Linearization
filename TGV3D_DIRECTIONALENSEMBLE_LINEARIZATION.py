#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TGV 3D (8x8x8) with Directional Ensemble Linearization (DEL)
Hybrid classical-quantum reduced-order solver using IBM Quantum hardware.

DEL IDEA
--------
The velocity field is projected onto an ensemble of directions n_k:
    q_k = (3/K) * (n_k · u)

Each scalar channel evolves through a linear directional advection-diffusion equation:
    dq_k/dt = - c_k * (n_k · ∇) q_k + nu * Δ q_k

Then the velocity field is reconstructed from the ensemble:
    u ≈ sum_k q_k * n_k_x
    v ≈ sum_k q_k * n_k_y
    w ≈ sum_k q_k * n_k_z

This follows the uploaded classical DEL prototype and the dissertation/slides.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd

# =========================
# USER CONFIGURATION
# =========================
IBM_API_KEY = os.environ.get("IBM_QUANTUM_API_KEY", "WRITE YOUR QUANTUM API KEY HERE").strip()
IBM_CHANNEL_CANDIDATES = [
    "ibm_quantum_platform",
    "ibm_quantum",
]
PREFERRED_BACKENDS = [
    "ibm_marrakesh",
]
SAVE_ACCOUNT_LOCALLY = False
USE_HARDWARE = True
SHOTS = 2048
MAX_QUBITS_FOR_QUANTUM = 3

# Physical / numerical parameters
NX = NY = NZ = 8
DOMAIN_LENGTH = 2.0 * np.pi
NU = 0.01
DT = 0.01
NSTEPS = 1

# DEL parameter
DEL_K = 8  # cube-like / sparse ensemble; richer ensembles improve accuracy

# TGV parameters
A_TGV = 1.0
B_TGV = -1.0
C_TGV = 0.0
A_WN = B_WN = C_WN = 1.0

SEED = 42
EPS = 1e-12
PLOT_FILENAME = "spectral_coverage_classical_vs_quantum_DEL.png"

# =========================
# OPTIONAL QISKIT IMPORTS
# =========================
QISKIT_AVAILABLE = True
QISKIT_IMPORT_ERROR = None
try:
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import UnitaryGate
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
except Exception as exc:
    QISKIT_AVAILABLE = False
    QISKIT_IMPORT_ERROR = exc


# =========================
# DATA STRUCTURES
# =========================
@dataclass
class IBMConnectionResult:
    service: object | None
    backend: object | None
    backend_name: str | None
    channel_used: str | None
    connected: bool
    message: str


# =========================
# UTILS
# =========================
def banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def fmt_complex(z: complex) -> str:
    return f"{z.real:+.6e}{z.imag:+.6e}j"


def safe_relative_l2(a: np.ndarray, b: np.ndarray) -> float:
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(b)
    return float(num / (den + EPS))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.mean(np.abs(diff) ** 2))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def max_norm_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def periodic_wavenumbers(n: int, length: float) -> np.ndarray:
    dx = length / n
    return 2.0 * np.pi * np.fft.fftfreq(n, d=dx)


# =========================
# IBM CONNECTION
# =========================
def connect_ibm_quantum() -> IBMConnectionResult:
    banner("1) IBM QUANTUM CONNECTION")

    if not QISKIT_AVAILABLE:
        msg = (
            "Qiskit / qiskit-ibm-runtime is not installed in this environment. "
            f"Import error: {QISKIT_IMPORT_ERROR}"
        )
        print(msg)
        return IBMConnectionResult(None, None, None, None, False, msg)

    if not USE_HARDWARE:
        msg = "USE_HARDWARE=False. Skipping IBM hardware connection by user configuration."
        print(msg)
        return IBMConnectionResult(None, None, None, None, False, msg)

    if not IBM_API_KEY:
        msg = (
            "IBM_API_KEY is empty. Set environment variable IBM_QUANTUM_API_KEY "
            "or paste your key locally."
        )
        print(msg)
        return IBMConnectionResult(None, None, None, None, False, msg)

    last_error = None
    for channel in IBM_CHANNEL_CANDIDATES:
        try:
            print(f"Trying channel='{channel}' ...")

            if SAVE_ACCOUNT_LOCALLY:
                try:
                    QiskitRuntimeService.save_account(
                        channel=channel,
                        token=IBM_API_KEY,
                        overwrite=True,
                    )
                    print("Credentials saved locally.")
                except Exception as save_exc:
                    print(f"Warning: could not save account locally: {save_exc}")

            service = QiskitRuntimeService(channel=channel, token=IBM_API_KEY)

            try:
                available_backends = [b.name for b in service.backends(simulator=False, operational=True)]
                print(f"Operational hardware backends visible to the account: {available_backends}")
            except Exception as list_exc:
                print(f"Warning while listing backends: {list_exc}")

            for backend_name in PREFERRED_BACKENDS:
                try:
                    backend = service.backend(backend_name)
                    print(f"Selected preferred backend: {backend_name}")
                    return IBMConnectionResult(service, backend, backend_name, channel, True, "Connected.")
                except Exception:
                    pass

            try:
                backend = service.least_busy(simulator=False, operational=True)
                backend_name = getattr(backend, "name", None)
                if callable(backend_name):
                    backend_name = backend_name()
                print(f"Preferred backends unavailable. Using least_busy backend: {backend_name}")
                return IBMConnectionResult(service, backend, backend_name, channel, True, "Connected.")
            except Exception as lb_exc:
                last_error = lb_exc
                print(f"Could not fetch least_busy backend on channel '{channel}': {lb_exc}")

        except Exception as exc:
            last_error = exc
            print(f"Connection failed on channel '{channel}': {exc}")

    msg = f"IBM connection failed on all channel attempts. Last error: {last_error}"
    print(msg)
    return IBMConnectionResult(None, None, None, None, False, msg)


# =========================
# GRID + ANALYTICAL TGV
# =========================
def make_grid(nx: int, ny: int, nz: int, length: float):
    x = np.linspace(0.0, length, nx, endpoint=False)
    y = np.linspace(0.0, length, ny, endpoint=False)
    z = np.linspace(0.0, length, nz, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return x, y, z, X, Y, Z


def analytical_tgv_3d(X, Y, Z, t, nu, A, B, C, a, b, c):
    decay = np.exp(-nu * (a * a + b * b + c * c) * t)
    u = A * np.cos(a * X) * np.sin(b * Y) * np.sin(c * Z) * decay
    v = B * np.sin(a * X) * np.cos(b * Y) * np.sin(c * Z) * decay
    w = C * np.sin(a * X) * np.sin(b * Y) * np.cos(c * Z) * decay
    return u.astype(np.complex128), v.astype(np.complex128), w.astype(np.complex128)


# =========================
# DIFFERENTIAL OPERATORS
# =========================
def ddx(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2.0 * dx)


def ddy(f: np.ndarray, dy: float) -> np.ndarray:
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * dy)


def ddz(f: np.ndarray, dz: float) -> np.ndarray:
    return (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2)) / (2.0 * dz)


def laplacian_fft(f: np.ndarray, kx: np.ndarray, ky: np.ndarray, kz: np.ndarray) -> np.ndarray:
    F = np.fft.fftn(f)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2
    return np.fft.ifftn(-k2 * F)


def curl(u: np.ndarray, v: np.ndarray, w: np.ndarray, dx: float, dy: float, dz: float):
    wx = ddy(w, dy) - ddz(v, dz)
    wy = ddz(u, dz) - ddx(w, dx)
    wz = ddx(v, dx) - ddy(u, dy)
    return wx, wy, wz


def enstrophy(u: np.ndarray, v: np.ndarray, w: np.ndarray, dx: float, dy: float, dz: float) -> float:
    wx, wy, wz = curl(u, v, w, dx, dy, dz)
    vol = dx * dy * dz
    return float(0.5 * np.sum((np.abs(wx) ** 2 + np.abs(wy) ** 2 + np.abs(wz) ** 2)) * vol)


# =========================
# DEL CORE
# =========================
def generate_directions(K: int):
    # Same spirit as the uploaded code: Fibonacci-like points on the sphere.
    # The classical DEL script uses a golden-angle spherical distribution.
    points = []
    if K == 1:
        return [np.array([1.0, 0.0, 0.0], dtype=float)]

    phi = (np.sqrt(5.0) + 1.0) / 2.0
    for i in range(K):
        y_val = 1.0 - (i / float(K - 1)) * 2.0
        radius = np.sqrt(max(0.0, 1.0 - y_val * y_val))
        theta = phi * i
        x_val = np.cos(theta) * radius
        z_val = np.sin(theta) * radius
        n = np.array([x_val, y_val, z_val], dtype=float)
        nrm = np.linalg.norm(n)
        if nrm < EPS:
            n = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            n = n / nrm
        points.append(n)
    return points


def directional_gradient(q: np.ndarray, n: np.ndarray, dx: float, dy: float, dz: float):
    grad_x = ddx(q, dx)
    grad_y = ddy(q, dy)
    grad_z = ddz(q, dz)
    return n[0] * grad_x + n[1] * grad_y + n[2] * grad_z


def velocity_to_del_channels(u: np.ndarray, v: np.ndarray, w: np.ndarray, n_list):
    # Classical prototype uses factor = 3/K in 3D.
    K = len(n_list)
    factor = 3.0 / K
    q_list = []
    for n in n_list:
        q = factor * (n[0] * u + n[1] * v + n[2] * w)
        q_list.append(q.astype(np.complex128))
    return q_list


def del_channels_to_velocity(q_list, n_list):
    u = np.zeros_like(q_list[0], dtype=np.complex128)
    v = np.zeros_like(q_list[0], dtype=np.complex128)
    w = np.zeros_like(q_list[0], dtype=np.complex128)
    for q, n in zip(q_list, n_list):
        u += q * n[0]
        v += q * n[1]
        w += q * n[2]
    return u, v, w


def del_channel_speed_from_base_field(u0: np.ndarray, v0: np.ndarray, w0: np.ndarray, n: np.ndarray):
    # Scalar transport speed c_k from projection of base velocity on direction n.
    # We use the spatial mean for a hardware-feasible linear channel model.
    c_field = n[0] * u0 + n[1] * v0 + n[2] * w0
    return float(np.real(np.mean(c_field)))


def rhs_del_channel(q: np.ndarray, c: float, n: np.ndarray, nu: float, dx: float, dy: float, dz: float, kx, ky, kz):
    dir_grad = directional_gradient(q, n, dx, dy, dz)
    lap = laplacian_fft(q, kx, ky, kz)
    return -c * dir_grad + nu * lap


def del_linearized_step(u: np.ndarray, v: np.ndarray, w: np.ndarray, u0: np.ndarray, v0: np.ndarray, w0: np.ndarray,
                        nu: float, dx: float, dy: float, dz: float, kx, ky, kz, n_list):
    q_list = velocity_to_del_channels(u, v, w, n_list)
    q_new_list = []

    for q, n in zip(q_list, n_list):
        c = del_channel_speed_from_base_field(u0, v0, w0, n)
        rq = rhs_del_channel(q, c, n, nu, dx, dy, dz, kx, ky, kz)
        q_new = q + DT * rq
        q_new_list.append(q_new)

    u_new, v_new, w_new = del_channels_to_velocity(q_new_list, n_list)
    return u_new, v_new, w_new


def rhs_del_velocity(u: np.ndarray, v: np.ndarray, w: np.ndarray, u0: np.ndarray, v0: np.ndarray, w0: np.ndarray,
                     nu: float, dx: float, dy: float, dz: float, kx, ky, kz, n_list):
    u_next, v_next, w_next = del_linearized_step(u, v, w, u0, v0, w0, nu, dx, dy, dz, kx, ky, kz, n_list)
    return (u_next - u) / DT, (v_next - v) / DT, (w_next - w) / DT


# =========================
# REDUCED SPECTRAL MODEL
# =========================
def fft3_components(u: np.ndarray, v: np.ndarray, w: np.ndarray):
    return np.fft.fftn(u), np.fft.fftn(v), np.fft.fftn(w)


def mode_energy(uh, vh, wh) -> np.ndarray:
    return np.abs(uh) ** 2 + np.abs(vh) ** 2 + np.abs(wh) ** 2


def pick_top_modes(uh, vh, wh, n_modes: int) -> list[tuple[int, int, int]]:
    e = mode_energy(uh, vh, wh).copy()
    flat_idx = np.argsort(e.ravel())[::-1]
    modes = []
    seen = set()
    for idx in flat_idx:
        trip = np.unravel_index(idx, e.shape)
        if trip not in seen:
            modes.append(trip)
            seen.add(trip)
        if len(modes) >= n_modes:
            break
    return modes


def project_vector_field_to_modes(u, v, w, modes):
    uh, vh, wh = fft3_components(u, v, w)
    coeff = []
    for m in modes:
        coeff.append(np.array([uh[m], vh[m], wh[m]], dtype=np.complex128))
    return np.concatenate(coeff)


def reconstruct_from_modes(coeff: np.ndarray, modes, shape):
    uh = np.zeros(shape, dtype=np.complex128)
    vh = np.zeros(shape, dtype=np.complex128)
    wh = np.zeros(shape, dtype=np.complex128)
    for i, m in enumerate(modes):
        uh[m] = coeff[3 * i + 0]
        vh[m] = coeff[3 * i + 1]
        wh[m] = coeff[3 * i + 2]
    return np.fft.ifftn(uh), np.fft.ifftn(vh), np.fft.ifftn(wh)


def compress_mode_vector(raw_coeff: np.ndarray, n_qubits: int) -> np.ndarray:
    target_dim = 2 ** n_qubits
    out = np.zeros(target_dim, dtype=np.complex128)
    chunk = int(math.ceil(len(raw_coeff) / target_dim))
    for i in range(target_dim):
        s = i * chunk
        e = min((i + 1) * chunk, len(raw_coeff))
        if s < len(raw_coeff):
            out[i] = np.sum(raw_coeff[s:e])
    return out


def expand_mode_vector(compact_coeff: np.ndarray, original_dim: int) -> np.ndarray:
    out = np.zeros(original_dim, dtype=np.complex128)
    chunk = int(math.ceil(original_dim / len(compact_coeff)))
    for i, val in enumerate(compact_coeff):
        s = i * chunk
        e = min((i + 1) * chunk, original_dim)
        if s < original_dim:
            out[s:e] = val / max(e - s, 1)
    return out


def build_reduced_generator_del(
    u_ref, v_ref, w_ref,
    dt, nu,
    dx, dy, dz,
    kx, ky, kz,
    modes,
    n_qubits,
    n_list,
):
    raw0 = project_vector_field_to_modes(u_ref, v_ref, w_ref, modes)
    compact0 = compress_mode_vector(raw0, n_qubits)
    dim = len(compact0)

    G = np.zeros((dim, dim), dtype=np.complex128)

    for j in range(dim):
        e_compact = np.zeros(dim, dtype=np.complex128)
        e_compact[j] = 1.0
        e_raw = expand_mode_vector(e_compact, len(raw0))
        ub, vb, wb = reconstruct_from_modes(e_raw, modes, u_ref.shape)

        ru, rv, rw = rhs_del_velocity(
            ub, vb, wb, u_ref, v_ref, w_ref, nu, dx, dy, dz, kx, ky, kz, n_list
        )
        step_u = ub + dt * ru
        step_v = vb + dt * rv
        step_w = wb + dt * rw
        out_raw = project_vector_field_to_modes(step_u, step_v, step_w, modes)
        out_compact = compress_mode_vector(out_raw, n_qubits)
        G[:, j] = out_compact

    U_svd, _, Vh_svd = svd(G)
    U_nearest = U_svd @ Vh_svd

    damp = np.array([np.linalg.norm(G[:, j]) for j in range(dim)], dtype=float)
    damp = np.clip(damp, 1e-8, None)

    classical_next = G @ compact0
    return compact0, classical_next, G, U_nearest, damp


# =========================
# QUANTUM EXECUTION + TOMOGRAPHY
# =========================
def normalize_state(vec: np.ndarray) -> tuple[np.ndarray, float]:
    nrm = np.linalg.norm(vec)
    if nrm < EPS:
        return vec.copy(), 1.0
    return vec / nrm, nrm


def apply_basis_rotation(qc: QuantumCircuit, basis_string: str) -> None:
    for q, b in enumerate(basis_string):
        if b == "X":
            qc.h(q)
        elif b == "Y":
            qc.sdg(q)
            qc.h(q)
        elif b == "Z":
            pass
        else:
            raise ValueError(f"Invalid basis character: {b}")


def all_pauli_basis_strings(n_qubits: int) -> list[str]:
    return ["".join(p) for p in itertools.product("XYZ", repeat=n_qubits)]


def all_pauli_strings(n_qubits: int) -> list[str]:
    return ["".join(p) for p in itertools.product("IXYZ", repeat=n_qubits)]


def bit_parity_for_pauli_outcome(bitstring: str, pauli_string: str, measurement_basis: str) -> int:
    sign = 1
    rev = bitstring[::-1]
    for q, p in enumerate(pauli_string):
        if p == "I":
            continue
        if p != measurement_basis[q]:
            return 0
        if rev[q] == "1":
            sign *= -1
    return sign


def estimate_pauli_expectations_from_counts(counts_by_basis: dict[str, dict[str, int]], n_qubits: int) -> dict[str, float]:
    expectations: dict[str, float] = {}
    for pauli in all_pauli_strings(n_qubits):
        if pauli == "I" * n_qubits:
            expectations[pauli] = 1.0
            continue

        chosen_basis = None
        for basis in counts_by_basis:
            valid = True
            for q, p in enumerate(pauli):
                if p != "I" and basis[q] != p:
                    valid = False
                    break
            if valid:
                chosen_basis = basis
                break

        if chosen_basis is None:
            expectations[pauli] = 0.0
            continue

        counts = counts_by_basis[chosen_basis]
        total = sum(counts.values())
        if total == 0:
            expectations[pauli] = 0.0
            continue

        acc = 0.0
        for bitstring, c in counts.items():
            sign = bit_parity_for_pauli_outcome(bitstring, pauli, chosen_basis)
            acc += sign * c
        expectations[pauli] = acc / total

    return expectations


def pauli_matrix(ch: str) -> np.ndarray:
    if ch == "I":
        return np.array([[1, 0], [0, 1]], dtype=np.complex128)
    if ch == "X":
        return np.array([[0, 1], [1, 0]], dtype=np.complex128)
    if ch == "Y":
        return np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    if ch == "Z":
        return np.array([[1, 0], [0, -1]], dtype=np.complex128)
    raise ValueError(ch)


def reconstruct_density_matrix(expectations: dict[str, float], n_qubits: int) -> np.ndarray:
    dim = 2 ** n_qubits
    rho = np.zeros((dim, dim), dtype=np.complex128)
    for p in all_pauli_strings(n_qubits):
        mat = np.array([[1]], dtype=np.complex128)
        for ch in p:
            mat = np.kron(mat, pauli_matrix(ch))
        rho += expectations.get(p, 0.0) * mat
    rho /= (2 ** n_qubits)
    rho = 0.5 * (rho + rho.conj().T)
    tr = np.trace(rho)
    if abs(tr) > EPS:
        rho = rho / tr
    return rho


def dominant_pure_state_from_density(rho: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(rho)
    idx = int(np.argmax(np.real(evals)))
    psi = evecs[:, idx]
    for amp in psi:
        if abs(amp) > 1e-10:
            psi = psi * np.exp(-1j * np.angle(amp))
            break
    return psi


def run_quantum_reduced_evolution(ibm: IBMConnectionResult, initial_state: np.ndarray, unitary: np.ndarray) -> np.ndarray | None:
    banner("4) QUANTUM REDUCED EVOLUTION ON IBM HARDWARE")

    if not ibm.connected:
        print("IBM hardware is not connected. Quantum step will be skipped.")
        return None

    n_qubits = int(round(np.log2(len(initial_state))))
    if 2 ** n_qubits != len(initial_state):
        raise ValueError("Initial reduced state dimension is not a power of 2.")

    init_normed, init_scale = normalize_state(initial_state)
    print(f"Reduced quantum state dimension = {len(initial_state)} (n_qubits = {n_qubits})")
    print(f"Initial reduced-state norm before normalization = {init_scale:.6e}")

    gate = UnitaryGate(unitary, label="U_red")
    basis_settings = all_pauli_basis_strings(n_qubits)

    circuits = []
    for basis in basis_settings:
        qc = QuantumCircuit(n_qubits, n_qubits)
        qc.initialize(init_normed, list(range(n_qubits)))
        qc.append(gate, list(range(n_qubits)))
        apply_basis_rotation(qc, basis)
        qc.measure(list(range(n_qubits)), list(range(n_qubits)))
        circuits.append(qc)

    print(f"Built {len(circuits)} tomography circuits.")
    print(f"Transpiling for backend: {ibm.backend_name}")
    tqc = transpile(circuits, backend=ibm.backend, optimization_level=1)

    print(f"Submitting {len(tqc)} circuits with {SHOTS} shots each...")
    sampler = Sampler(mode=ibm.backend)
    t0 = time.time()
    job = sampler.run(tqc, shots=SHOTS)
    result = job.result()
    elapsed = time.time() - t0
    print(f"IBM job finished in {elapsed:.2f} s")

    counts_by_basis = {}
    for basis, pub_res in zip(basis_settings, result):
        counts = None
        try:
            counts = pub_res.data.c.get_counts()
        except Exception:
            pass
        if counts is None:
            try:
                counts = pub_res.join_data().get_counts()
            except Exception:
                pass
        if counts is None:
            raise RuntimeError(f"Could not extract counts for basis {basis}.")
        counts_by_basis[basis] = counts

    expectations = estimate_pauli_expectations_from_counts(counts_by_basis, n_qubits)
    rho = reconstruct_density_matrix(expectations, n_qubits)
    psi_out = dominant_pure_state_from_density(rho)

    print("Dominant reconstructed reduced quantum state:")
    for i, amp in enumerate(psi_out):
        print(f"  basis |{i:0{n_qubits}b}> : {fmt_complex(amp)}")

    return psi_out * init_scale


# =========================
# METRICS + SPECTRA
# =========================
def spectral_shell_coverage(u: np.ndarray, v: np.ndarray, w: np.ndarray, length: float):
    nx, ny, nz = u.shape
    uh, vh, wh = fft3_components(u, v, w)
    kx = periodic_wavenumbers(nx, length)
    ky = periodic_wavenumbers(ny, length)
    kz = periodic_wavenumbers(nz, length)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    E = np.abs(uh)**2 + np.abs(vh)**2 + np.abs(wh)**2

    kmax = int(np.ceil(np.max(kmag)))
    shell_k = np.arange(kmax + 1)
    shell_E = np.zeros_like(shell_k, dtype=float)
    for i in range(kmax + 1):
        mask = (kmag >= i) & (kmag < i + 1)
        shell_E[i] = float(np.sum(E[mask]))
    return shell_k, shell_E


def vorticity_error_metrics(uq, vq, wq, uc, vc, wc, dx, dy, dz):
    wx_q, wy_q, wz_q = curl(uq, vq, wq, dx, dy, dz)
    wx_c, wy_c, wz_c = curl(uc, vc, wc, dx, dy, dz)
    vq_vec = np.stack([wx_q, wy_q, wz_q], axis=0)
    vc_vec = np.stack([wx_c, wy_c, wz_c], axis=0)
    return {
        "vorticity_mse": mse(vq_vec, vc_vec),
        "vorticity_mae": mae(vq_vec, vc_vec),
        "vorticity_rel_l2": safe_relative_l2(vq_vec, vc_vec),
        "vorticity_linf": max_norm_error(vq_vec, vc_vec),
    }


# =========================
# MAIN
# =========================
def main() -> None:
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=UserWarning)

    t_global0 = time.time()

    banner("0) RUN CONFIGURATION")
    print(f"Grid = {NX} x {NY} x {NZ}")
    print(f"Domain length = {DOMAIN_LENGTH:.6f}")
    print(f"nu = {NU}")
    print(f"dt = {DT}")
    print(f"nsteps = {NSTEPS}")
    print(f"Method = Directional Ensemble Linearization (DEL)")
    print(f"Number of directions K = {DEL_K}")
    print(f"Max reduced qubits = {MAX_QUBITS_FOR_QUANTUM}")
    print(f"Requested hardware mode = {USE_HARDWARE}")

    ibm = connect_ibm_quantum()

    banner("2) CLASSICAL FULL-GRID TGV 3D + DEL LINEARIZATION")
    x, y, z, X, Y, Z = make_grid(NX, NY, NZ, DOMAIN_LENGTH)
    dx = DOMAIN_LENGTH / NX
    dy = DOMAIN_LENGTH / NY
    dz = DOMAIN_LENGTH / NZ
    kx = periodic_wavenumbers(NX, DOMAIN_LENGTH)
    ky = periodic_wavenumbers(NY, DOMAIN_LENGTH)
    kz = periodic_wavenumbers(NZ, DOMAIN_LENGTH)

    n_list = generate_directions(DEL_K)
    print(f"Generated {len(n_list)} ensemble directions.")

    u0, v0, w0 = analytical_tgv_3d(
        X, Y, Z, 0.0, NU, A_TGV, B_TGV, C_TGV, A_WN, B_WN, C_WN
    )
    print("Initial incompressible TGV field generated.")

    uc, vc, wc = u0.copy(), v0.copy(), w0.copy()
    for step in range(NSTEPS):
        ru, rv, rw = rhs_del_velocity(
            uc, vc, wc, u0, v0, w0, NU, dx, dy, dz, kx, ky, kz, n_list
        )
        uc = uc + DT * ru
        vc = vc + DT * rv
        wc = wc + DT * rw
        print(f"Completed classical DEL step {step + 1}/{NSTEPS}")

    ua, va, wa = analytical_tgv_3d(
        X, Y, Z, DT * NSTEPS, NU, A_TGV, B_TGV, C_TGV, A_WN, B_WN, C_WN
    )

    banner("3) REDUCED SPECTRAL MODEL FOR QUANTUM EXECUTION")
    uh0, vh0, wh0 = fft3_components(u0, v0, w0)
    n_reduced_modes = min(2 ** MAX_QUBITS_FOR_QUANTUM, NX * NY * NZ)
    modes = pick_top_modes(uh0, vh0, wh0, n_reduced_modes)
    basis_labels = [f"k={m}" for m in modes]
    print(f"Selected {len(modes)} dominant spectral locations for reduction:")
    for lbl in basis_labels:
        print(f"  {lbl}")

    coeff0, coeff_classical_next, G_red, U_red, damping = build_reduced_generator_del(
        u0, v0, w0,
        DT, NU,
        dx, dy, dz,
        kx, ky, kz,
        modes,
        MAX_QUBITS_FOR_QUANTUM,
        n_list,
    )

    print(f"Reduced compact state dimension = {len(coeff0)}")
    print("Reduced generator / propagator matrix G_red:")
    with np.printoptions(precision=4, suppress=True):
        print(G_red)
    print("Nearest unitary U_red used on hardware:")
    with np.printoptions(precision=4, suppress=True):
        print(U_red)

    coeff_quantum_next = run_quantum_reduced_evolution(ibm, coeff0, U_red)
    if coeff_quantum_next is None:
        print("Falling back to ideal reduced unitary statevector result.")
        coeff_quantum_next = U_red @ normalize_state(coeff0)[0] * np.linalg.norm(coeff0)

    coeff_quantum_next = damping * coeff_quantum_next

    raw_dim = 3 * len(modes)
    raw_classical_next = expand_mode_vector(coeff_classical_next, raw_dim)
    raw_quantum_next = expand_mode_vector(coeff_quantum_next, raw_dim)

    u_red_class, v_red_class, w_red_class = reconstruct_from_modes(raw_classical_next, modes, u0.shape)
    uq, vq, wq = reconstruct_from_modes(raw_quantum_next, modes, u0.shape)

    banner("5) ERROR METRICS")
    full_classical = np.stack([uc, vc, wc], axis=0)
    quantum_field = np.stack([uq, vq, wq], axis=0)
    analytical_field = np.stack([ua, va, wa], axis=0)

    mse_total = mse(quantum_field, full_classical)
    ae_total = mae(quantum_field, full_classical)
    rel_l2 = safe_relative_l2(quantum_field, full_classical)
    linf = max_norm_error(quantum_field, full_classical)

    ens_q = enstrophy(uq, vq, wq, dx, dy, dz)
    ens_c = enstrophy(uc, vc, wc, dx, dy, dz)
    enstrophy_err_abs = abs(ens_q - ens_c)
    enstrophy_err_rel = enstrophy_err_abs / (abs(ens_c) + EPS)

    vort_metrics = vorticity_error_metrics(uq, vq, wq, uc, vc, wc, dx, dy, dz)

    print("Against the classical full-grid DEL reference:")
    print(f"Absolute Error (mean absolute error)   = {ae_total:.12e}")
    print(f"Mean Squared Error                     = {mse_total:.12e}")
    print(f"Relative L2 Error                      = {rel_l2:.12e}")
    print(f"Maximum Norm Error (L_inf)             = {linf:.12e}")
    print(f"Enstrophy Error (absolute)             = {enstrophy_err_abs:.12e}")
    print(f"Enstrophy Error (relative)             = {enstrophy_err_rel:.12e}")
    print(f"Vorticity Error - MSE                  = {vort_metrics['vorticity_mse']:.12e}")
    print(f"Vorticity Error - MAE                  = {vort_metrics['vorticity_mae']:.12e}")
    print(f"Vorticity Error - Relative L2          = {vort_metrics['vorticity_rel_l2']:.12e}")
    print(f"Vorticity Error - L_inf                = {vort_metrics['vorticity_linf']:.12e}")

    print("\nExtra reference against the analytical TGV field (same final time):")
    print(f"Classical-vs-Analytical MSE            = {mse(full_classical, analytical_field):.12e}")
    print(f"Quantum-vs-Analytical MSE              = {mse(quantum_field, analytical_field):.12e}")

    banner("6) SPECTRAL COVERAGE")
    k_quant, E_quant = spectral_shell_coverage(uq, vq, wq, DOMAIN_LENGTH)
    k_ana, E_ana = spectral_shell_coverage(ua, va, wa, DOMAIN_LENGTH)

    nmin = min(len(E_quant), len(E_ana))
    k_plot = k_quant[:nmin].astype(float)
    E_quant = E_quant[:nmin]
    E_ana = E_ana[:nmin]

    coverage_quant_vs_ana = np.sum(np.minimum(E_quant, E_ana)) / (np.sum(E_ana) + EPS)
    print(f"Spectral coverage overlap ratio (quantum vs analytical) = {coverage_quant_vs_ana:.12e}")

    k_dense = np.linspace(k_plot.min(), k_plot.max(), 400)
    logE_quant = np.log10(E_quant + EPS)
    logE_ana = np.log10(E_ana + EPS)
    logE_quant_smooth = np.interp(k_dense, k_plot, logE_quant)
    logE_ana_smooth = np.interp(k_dense, k_plot, logE_ana)
    E_quant_smooth = 10 ** logE_quant_smooth
    E_ana_smooth = 10 ** logE_ana_smooth

    plt.figure(figsize=(11, 6.5))
    plt.semilogy(k_dense, E_quant_smooth + EPS, linewidth=2.5, label="Quantum reduced reconstruction")
    plt.semilogy(k_dense, E_ana_smooth + EPS, linewidth=2.5, label="Analytical")
    plt.semilogy(k_plot, E_quant + EPS, "o", markersize=7)
    plt.semilogy(k_plot, E_ana + EPS, "^", markersize=7)
    plt.fill_between(k_dense, E_quant_smooth + EPS, EPS, alpha=0.15)
    plt.fill_between(k_dense, E_ana_smooth + EPS, EPS, alpha=0.10)
    plt.xlabel("Spectral shell |k|")
    plt.ylabel("Energy spectrum")
    plt.title("Energy spectrum: quantum vs analytical (DEL)")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(PLOT_FILENAME, dpi=250)
    plt.show()

    banner("7) FINAL STATUS")
    print(f"IBM connected              : {ibm.connected}")
    print(f"IBM channel used           : {ibm.channel_used}")
    print(f"IBM backend used           : {ibm.backend_name}")
    print(f"Only plot saved            : {PLOT_FILENAME}")
    print(f"Total execution time (s)   : {time.time() - t_global0:.2f}")

    print("\nDONE.")
    print(
        "This script delivered a hardware-feasible hybrid benchmark: "
        "DEL linearization on the full 8x8x8 TGV grid, reduced spectral quantum evolution, "
        "and printed comparison metrics for later cross-method ranking."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        banner("FATAL ERROR")
        print(f"{type(exc).__name__}: {exc}")
        raise