import os
import numpy as np
import scipy as sp
import cupy as cp
from pyquda.field import (  # noqa: F401
    Ns,
    Nc,
    Nd,
    X,
    Y,
    Z,
    T,
    LatticeInfo,
    LatticeInt,
    LatticeReal,
    LatticeComplex,
    LatticeLink,
    LatticeGauge,
    LatticeMom,
    LatticeFermion,
    MultiLatticeFermion,
    LatticeStaggeredFermion,
    MultiLatticeStaggeredFermion,
    LatticePropagator,
    LatticeStaggeredPropagator,
    lexico,
    evenodd,
)
from pyquda_utils.core import LatticeInfo
from pyquda.dirac.abstract import Multigrid, FermionDirac, StaggeredFermionDirac

# define a function to add addtional factors to the gauge
# add a pure phase for momentum smearing
# add a constant real scaling factor for anisotropic smearing
# the most efficient way is to multiply both scale and phase to one direction, default to be z (TZYX)
def gauge_for_flex_smear(latt_info: LatticeInfo, gauge: LatticeGauge, dir: int = 2, scale: float = 1.0, phase: float = 0.0, dtype = None):
    gauge_data=gauge.data.copy()
    gauge_data[dir]*=np.exp(1j*phase)*scale
    return LatticeGauge(latt_info, gauge_data)


def invertLCPropagator(
    dirac: FermionDirac,
    source_propag: LatticePropagator,
    restart: int = 0,
    dir: int = 0  # 0 for (1,4) components and 1 for (2,3) components in the spinor
):
    latt_info = dirac.latt_info

    s = 0

    propag = LatticePropagator(latt_info)
    while s < Ns * Nc:
        if dir * Nc <= s < (1 + dir) * Nc or (Ns - dir - 1) * Nc <= s < (Ns - dir) * Nc:
            b = MultiLatticeFermion(latt_info, min(Nc, Ns * Nc - s))
            for i in range(b.L5):
                b[i] = source_propag.getFermion((s + i) // Nc, (s + i) % Nc)
            x = dirac.invertMultiSrcRestart(b, restart)
            for i in range(b.L5):
                propag.setFermion(x[i], (s + i) // Nc, (s + i) % Nc)
        s += Nc

    return propag
    

def gaussianSmearLC(
    x: LatticePropagator,
    gauge: LatticeGauge,
    rho: float,
    n_steps: int,
    dir: int = 0  # 0 for (1,4) components and 1 for (2,3) components in the spinor
):
    alpha = 1 / (4 * n_steps / rho**2 - 6)
    gauge.gauge_dirac.loadGauge(gauge)
    b = LatticePropagator(x.latt_info)
    for spin in range(Ns):
        if dir <= spin < (1 + dir) or (Ns - dir - 1) <= spin < (Ns - dir):
            for color in range(Nc):
                b.setFermion(gauge.gauge_dirac.wuppertalSmear(x.getFermion(spin, color), n_steps, alpha), spin, color)
    gauge.gauge_dirac.loadGauge(gauge)
    return b





# from math import prod
# from typing import Any, List, Literal, Union, Optional
# import numpy as np
# from numpy.typing import NDArray
# from scipy.signal import fftconvolve

# def smear_cg(data: NDArray, axes: List[int], radius: List[int], phase: Optional[List[float]] = None, dtype = None):
#     assert len(axes) == len(radius)
#     assert len(axes) <= data.ndim

#     if phase is None:
#         phase = np.zeros_like(radius, dtype=float)

    # grids = np.meshgrid(*[
    #     np.arange(-int(3*s), int(3*s)+1) for s in radius
    # ], indexing='ij')

#     kernel = sum(((1j*theta*g)-g**2/(2*s**2)) for theta,g,s in zip(phase,grids,radius) )
#     kernel = np.exp(kernel)
#     kernel /= np.sum(kernel) 
    

#     expanded_shape = [1] * data.ndim
#     for axis, size in zip(axes, kernel.shape):
#         expanded_shape[axis] = size
    
#     # Reshape kernel
#     kernel_expanded = kernel.reshape(expanded_shape)

    
#     pad_width = [(0, 0)] * data.ndim
#     for axis, size in zip(axes, kernel.shape):
#         half = size // 2
#         pad_width[axis] = (half, half)
#     data_padded = np.pad(data, pad_width, mode='wrap')

#     # Convolve
#     result = fftconvolve(data_padded, kernel_expanded, mode='valid')

#     if dtype is not None:
#         result = result.astype(dtype)

#     return result

#--------------------------------------------------------------


# import cupy as cp
# from cupy.typing import NDArray
# from typing import List, Optional
# import cupyx.scipy.fft as cpx_fft

# def smear_cg_cupy(
#     data: NDArray,
#     axes: List[int],
#     radius: List[int],
#     phase: Optional[List[float]] = None,
#     dtype=cp.complex64  # default to minimal memory
# ) -> NDArray:
#     assert len(axes) == len(radius)
#     assert len(axes) <= data.ndim

#     # Step 1: Cast to complex64
#     data = cp.asarray(data, dtype=dtype)

#     if phase is None:
#         phase = cp.zeros(len(radius), dtype=cp.float32)
#     else:
#         phase = cp.asarray(phase, dtype=cp.float32)

#     # Step 2: Build kernel
#     grids = cp.meshgrid(*[
#         cp.arange(-int(3*s), int(3*s)+1, dtype=cp.float32) for s in radius
#     ], indexing='ij')

#     kernel = sum((1j * theta * g - g**2 / (2 * s**2)) for theta, g, s in zip(phase, grids, radius))
#     kernel = cp.exp(kernel).astype(dtype)
#     kernel /= cp.sum(kernel)

#     # Step 3: Reshape kernel
#     expanded_shape = [1] * data.ndim
#     for axis, size in zip(axes, kernel.shape):
#         expanded_shape[axis] = size
#     kernel_expanded = kernel.reshape(expanded_shape)

#     # Step 4: Pad data
#     pad_width = [(0, 0)] * data.ndim
#     for axis, size in zip(axes, kernel.shape):
#         half = size // 2
#         pad_width[axis] = (half, half)
#     data_padded = cp.pad(data, pad_width, mode='wrap')

#     del data  # free input

#     # Step 5: FFT
#     fft_shape = data_padded.shape
#     data_fft = cpx_fft.fftn(data_padded, s=fft_shape)
#     del data_padded
#     cp._default_memory_pool.free_all_blocks()

#     kernel_fft = cpx_fft.fftn(kernel_expanded, s=fft_shape)
#     del kernel_expanded
#     cp._default_memory_pool.free_all_blocks()

#     result_fft = data_fft * kernel_fft
#     del data_fft, kernel_fft
#     cp._default_memory_pool.free_all_blocks()

#     result = cpx_fft.ifftn(result_fft)
#     del result_fft
#     cp._default_memory_pool.free_all_blocks()

#     # Step 6: Crop to valid region
#     slices = []
#     for i in range(result.ndim):
#         if i in axes:
#             ksize = kernel.shape[axes.index(i)]
#             half = ksize // 2
#             slices.append(slice(half, -half))
#         else:
#             slices.append(slice(None))

#     result = result[tuple(slices)]

#     return result.astype(dtype)


#--------------------------------------------------------------


# from typing import List, Optional
# import cupy as cp
# from cupyx.scipy.ndimage import convolve

# def smear_cg_cupy(
#     data: cp.ndarray,
#     axes: List[int],
#     radius: List[float],
#     phase: Optional[List[float]] = None,
#     dtype = cp.complex64,
# ) -> cp.ndarray:
#     assert len(axes) == len(radius)

#     data = cp.asarray(data, dtype=dtype)
#     if phase is None:
#         phase = cp.zeros(len(radius), dtype=cp.float32)
#     else:
#         phase = cp.asarray(phase, dtype=cp.float32)

#     # Build kernel: dynamic shape based on radius
#     grids = cp.meshgrid(*[
#         cp.arange(-int(3*s), int(3*s)+1, dtype=cp.float32) for s in radius
#     ], indexing='ij')

#     kernel = sum((1j * theta * g - g**2 / (2 * s**2)) for theta, g, s in zip(phase, grids, radius))
#     kernel = cp.exp(kernel).astype(dtype)
#     kernel /= cp.sum(kernel)

#     # Expand kernel shape to full ndim
#     expanded_shape = [1] * data.ndim
#     for axis, size in zip(axes, kernel.shape):
#         expanded_shape[axis] = size
#     kernel = kernel.reshape(expanded_shape)

#     # Apply convolution with periodic boundary
#     result = convolve(data, kernel, mode='wrap')

#     return result
