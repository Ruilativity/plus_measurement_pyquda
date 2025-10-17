import os
import time
import numpy as np
import scipy as sp
import gvar as gv
import cupy as cp
from tqdm import tqdm
from pyquda import init
from typing import List
# from pyquda_utils import core, io, source
import opt_einsum as oe
from pyquda.field import LatticeInfo, LatticeGauge, LatticePropagator, evenodd
from pyquda_utils import core, io, gamma, source
from pyquda_utils.core import X, Y, Z, T
from pyquda_utils.smear import gauge_for_flex_smear
from datetime import datetime
from pyquda_utils.phase import MomentumPhase
import subprocess
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-cfg", type=int, required=True, help="Configuration number")
args = parser.parse_args()

def log_memory(mes):
    output = subprocess.check_output(["nvidia-smi"], encoding="utf-8")
    print(f"\n==== GPU memory usage after {mes} ====\n{output}")


def log_time(mes,start_time):
    end_time = time.time()
    print(f"[{mes}] Elapsed time: {end_time - start_time :.6f} seconds")
    return end_time

def partial_wall(latt_info:LatticeInfo,x_src: List[int],phase=None):
    partial_wall_source=source.propagator(latt_info, "point", x_src)
    
    Lx, Ly, Lz, Lt = latt_info.size
    gx, gy, gz, gt = latt_info.grid_coord
    x, y, z, t = x_src
    for z in range(Lz):
        if (
            gx * Lx <= x < (gx + 1) * Lx
            and gy * Ly <= y < (gy + 1) * Ly
            and gz * Lz <= z < (gz + 1) * Lz
            and gt * Lt <= t < (gt + 1) * Lt
        ):
            eo = ((x - gx * Lx) + (y - gy * Ly) + (z - gz * Lz) + (t - gt * Lt)) % 2
            for spin in range(4):
                for color in range(3):
                    partial_wall_source.data[eo, t - gt * Lt, z - gz * Lz, y - gy * Ly, (x - gx * Lx) // 2, spin, spin, color, color]= (
                        phase[z]
                    )
    return partial_wall_source


# import gpt as g
# from pyquda_utils.gpt import LatticePropagatorGPT

# mpi_geometry = g.default.get_single("--mpi_geometry", "1.1.1.4").split(".")
# mpi_geometry = [int(x) for x in mpi_geometry]
mpi_geometry = [1, 1, 1, 2]

total_time_start = time.time()

if not os.path.exists(".cache"):
    os.makedirs(".cache", exist_ok=True)
    print("Created .cache directory for PyQUDA resources")



start_time = time.time()

Ls = 32
Lt = 48
init(mpi_geometry, [Ls, Ls, Ls, Lt], resource_path=".cache")
start_time=log_time("Initialization",start_time)

conf_path = "nersc/"
# cfg_list = range(300,1800,50)
# cfg_list = [300]
# N_conf = len(cfg_list)
# cfg_idx=0
# cfg=300

# Lattice parameters
xi_0, nu = 1.0, 1.0
kappa = 0.12575  # 0.12575 for pion mass ~175 MeV 
mass = 1 / (2 * kappa) - 4
# k_smear = 6.0 # k = 0.73 * Pz
pz = 8
kz = pz/2
inv_precision = 1e-10  # todo

phases=np.exp(-1j*np.arange(Ls)*pz*np.pi/Ls)

# smearing parameters
radius = 3
nsteps = 35
zdir = 2
scale_z = 0


csw_r = 1
csw_t = 1

multigrid = [[4,4,4,4],[2,2,2,3]]
# multigrid = [[4,4,4,4]]
# multigrid = None

latt_info = core.LatticeInfo([Ls, Ls, Ls, Lt], -1, xi_0 / nu)
dirac = core.getClover(
    latt_info, mass, inv_precision, 1000, xi_0, csw_r, csw_t, multigrid
)


# * gamma.gamma(n) is the same as QLUA setting
C = gamma.gamma(2) @ gamma.gamma(8)
G0 = gamma.gamma(0)
G4 = gamma.gamma(8)
G5 = gamma.gamma(15)
G4G5 = gamma.gamma(7)
G5Z = gamma.gamma(11)
G5X = gamma.gamma(13)
all_gammas_l = [G4G5,G5]
all_gammas_r = [-G4G5,G5]
# all_gammas_l = [G5]
# all_gammas_r = [G5]


z_list = list(range(Ls))

# Choose 2 points in each direction using linspace or slicing
# src_grids=[4,4,2,2]
src_grids=[4,4,1,2]
x_vals = np.arange(0, Ls, Ls // src_grids[0], dtype=int)
y_vals = np.arange(0, Ls, Ls // src_grids[1], dtype=int)
z_vals = np.arange(0, Ls, Ls // src_grids[2], dtype=int)
t_vals = np.arange(0, Lt, Lt // src_grids[3], dtype=int)

# Create the sublattice grid
grid = np.stack(np.meshgrid(x_vals, y_vals, z_vals, t_vals, indexing='ij'), axis=-1)

# Flatten to a list of 4D coordinates
x_src_list = grid.reshape(-1, 4).tolist()


# pion_pdf = []
pion_DA = []


# for cfg_idx, cfg in tqdm(enumerate(cfg_list), desc="Processing configurations"):

    # Print current time and configuration number
current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"\nProcessing configuration {args.cfg} at {current_time}")


gauge = io.readNERSCGauge(
    f"{conf_path}/l3248f211b580m002426m06730m8447a.flow1.gf.{args.cfg}.nersc"
)
dirac.loadGauge(gauge)



if latt_info.mpi_rank == 0:
    # log_memory("gauge load")
    start_time=log_time("gauge load",start_time)


if latt_info.mpi_rank == 0:
    cp.cuda.runtime.deviceSynchronize()
    start_tloop = time.time()





# src_idx=0
# x_src=x_src_list[src_idx]
for src_idx, x_src in enumerate(x_src_list):


    phase_lat=MomentumPhase(latt_info).getPhase([0, 0, kz],x_src)
    phase_lat_conj=MomentumPhase(latt_info).getPhase([0, 0, -kz],x_src)

    pion_DA_tmp = cp.zeros((len(all_gammas_l), latt_info.Lt), "<c16")

    gauge_for_smear = gauge_for_flex_smear(latt_info, gauge, zdir, 0)
    
    # create quark source and compute propagator
    wall_source_quark = partial_wall(latt_info, x_src, phases)
    if latt_info.mpi_rank == 0:
        # log_memory("create source")
        start_time=log_time("create source",start_time)
        

    wall_source_smear_quark = source.gaussianSmear(wall_source_quark, gauge_for_smear, radius, nsteps)
    if latt_info.mpi_rank == 0:
        # log_memory("smear source")
        start_time=log_time("smear source",start_time)

    del wall_source_quark


    dirac.loadGauge(gauge,True)
    if latt_info.mpi_rank == 0:
        start_time=log_time("reload gauge",start_time)
    smear_wall_propag_quark = core.invertPropagator(dirac, wall_source_smear_quark)
    if latt_info.mpi_rank == 0:
        # log_memory("inversion quark")
        start_time=log_time("inversion",start_time)

    del wall_source_smear_quark


    smear_smear_quark = source.gaussianSmear(smear_wall_propag_quark, gauge_for_smear, radius, nsteps)

    if latt_info.mpi_rank == 0:
        start_time=log_time("smear sink",start_time)

    del smear_wall_propag_quark


    # create antiquark source and compute propagator 
    if kz == 0.0:
        smear_smear_antiquark=smear_smear_quark.copy()
        
        # if latt_info.mpi_rank == 0:
            # log_memory("get antiquark propagator")
    else:
        gauge_for_smear = gauge_for_flex_smear(latt_info,gauge, zdir, 0)
        wall_source_antiquark = partial_wall(latt_info, x_src, phases.conj())
        wall_source_smear_antiquark = source.gaussianSmear(wall_source_antiquark, gauge_for_smear, radius, nsteps)
        cp.cuda.runtime.deviceSynchronize()
        if latt_info.mpi_rank == 0:
            # log_memory("smear antiquark source")
            start_time=log_time("smear antiquark source",start_time)
        del wall_source_antiquark

        dirac.loadGauge(gauge,True)
        cp.cuda.runtime.deviceSynchronize()
        if latt_info.mpi_rank == 0:
            start_time=log_time("reload gauge",start_time)
        smear_wall_propag_antiquark = core.invertPropagator(dirac, wall_source_smear_antiquark)
        cp.cuda.runtime.deviceSynchronize()
        if latt_info.mpi_rank == 0:
            # log_memory("inverse antiquark")
            start_time=log_time("inversion",start_time)
        del wall_source_smear_antiquark


        smear_smear_antiquark = source.gaussianSmear(smear_wall_propag_antiquark, gauge_for_smear, radius, nsteps)
        cp.cuda.runtime.deviceSynchronize()
        if latt_info.mpi_rank == 0:
            # log_memory("get antiquark propagator")
            start_time=log_time("get antiquark propagator",start_time)
        del smear_wall_propag_antiquark


        # log_memory("get shifted propagator")

    smear_smear_quark_data = oe.contract(
            "wtzyxijba,wtzyx->wtyxijba",
            smear_smear_quark.data, phase_lat_conj, optimize='optimal'
        )

    smear_smear_antiquark_data = oe.contract(
            "wtzyxijba,wtzyx->wtyxjiba",
            smear_smear_antiquark.data.conj(), phase_lat, optimize='optimal'
        )
    
    for g_idx, gamma1 in enumerate(all_gammas_l):
        pion_DA_tmp[g_idx] = oe.contract(
            "wtyxijba, jk, wtyxklba,li->t",
            smear_smear_quark_data,
            gamma1 @ G5,
            smear_smear_antiquark_data, 
            G5 @ all_gammas_r[g_idx], optimize='optimal'
        )


    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        log_memory(" contraction")
        start_time=log_time(" contraction",start_time)
    cp.cuda.runtime.deviceSynchronize()
    start_contract = time.time()
    
    cp.cuda.runtime.deviceSynchronize()
    end_contract = time.time()
    print(f">>> Contraction time: {end_contract - start_contract:.3f} seconds")
    
    # Time the shift operation
    cp.cuda.runtime.deviceSynchronize()
    start_shift = time.time()
    
    
    cp.cuda.runtime.deviceSynchronize()
    end_shift = time.time()
    print(f">>> Shift time: {end_shift - start_shift:.3f} seconds")
    
    del smear_smear_quark_data
    del smear_smear_antiquark_data

    # Gather and average over spatial lattice
    pion_DA_tmp = core.gatherLattice(pion_DA_tmp.get(), [1, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis
    # log_memory("Full computation")

    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        end_tloop = time.time()
        print(f">>> Total T-loop time: {end_tloop - start_tloop:.3f} seconds")

    if latt_info.mpi_rank == 0:
        print("latt_info.Lt: ", latt_info.Lt)
        print("pion_DA_tmp shape: ", np.shape(pion_DA_tmp))
        
        
        pion_DA_tmp = np.roll(pion_DA_tmp, -x_src[3], 1)
        
        pion_DA.append(pion_DA_tmp)
        
        dump_dic = {}
        dump_dic[f"all-srcs"] = np.array(pion_DA)
        np.savez(f"data/pion_DA_k{kz}_conf{args.cfg}.npz", **dump_dic)
    # print(">>> Mean value of pion_DA: \n", np.mean(pion_DA, axis=0)[:, :20])
dirac.destroy()




if latt_info.mpi_rank == 0:
    total_time_end = time.time()
    print(f"\n Measurement done on configuration {args.cfg} with {len(x_src_list)} sources.\n Total time elapsed {total_time_end-total_time_start} secs.")
# %%
