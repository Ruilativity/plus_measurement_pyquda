import os
import time
import numpy as np
import scipy as sp
import gvar as gv
import cupy as cp
from tqdm import tqdm
from pyquda import init
# from pyquda_utils import core, io, source
import opt_einsum as oe
from pyquda.field import LatticeGauge, LatticePropagator, evenodd
from pyquda_utils import core, io, gamma, source
from pyquda_utils.core import X, Y, Z, T
from pyquda_utils.smear import gauge_for_flex_smear, invertLCPropagator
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

# import gpt as g
# from pyquda_utils.gpt import LatticePropagatorGPT

# mpi_geometry = g.default.get_single("--mpi_geometry", "1.1.1.4").split(".")
# mpi_geometry = [int(x) for x in mpi_geometry]
mpi_geometry = [1, 2, 1, 2]

total_time_start = time.time()



start_time = time.time()

Ls = 48
Lt = 96
init(mpi_geometry, [Ls, Ls, Ls, Lt], resource_path="/home/lqcd/rzhang93/quda_resources")
start_time=log_time("Initialization",start_time)

conf_path = "/work/lqcd/d20b/ensembles/isoClover/cl21_48_96_b6p3_m0p2416_m0p2050-1000/cfgs/"

# Lattice parameters
xi_0, nu = 1.0, 1.0
# kappa = 0.12575  
mass = −0.2416
# k_smear = 6.0 # k = 0.73 * Pz
k_smear = 7.0
pz = 10
mom_smear_phase = k_smear*2*np.pi/Ls
inv_precision = 1e-10  # todo

# smearing parameters
radius = 5
nsteps = 35
zdir = 2
scale_z = 1


csw_r = 1.20537
csw_t = 1.20537
gevp_shift_test = 4 # shift in z direction for GEVP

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
all_gammas_l = [G4G5,G4G5+1j*G5Z]
all_gammas_r = [-G4G5,-G4G5-1j*G5Z]
# all_gammas_l = [G5]
# all_gammas_r = [G5]



# Choose 2 points in each direction using linspace or slicing
# src_grids=[4,4,2,2]
src_grids=[4,4,4,4]
x_vals = np.arange(0, Ls, Ls // src_grids[0], dtype=int)
y_vals = np.arange(0, Ls, Ls // src_grids[1], dtype=int)
z_vals = np.arange(0, Ls, Ls // src_grids[2], dtype=int)
t_vals = np.arange(0, Lt, Lt // src_grids[3], dtype=int)

# Create the sublattice grid
grid = np.stack(np.meshgrid(x_vals, y_vals, z_vals, t_vals, indexing='ij'), axis=-1)

# Flatten to a list of 4D coordinates
x_src_list = grid.reshape(-1, 4).tolist()

# mom_list = [6, 8, 10]
# mom_list = [-1,0,1]
mom_list = list(range(pz-2, pz+3))

# pion_pdf = []
pion_DA = []


# for cfg_idx, cfg in tqdm(enumerate(cfg_list), desc="Processing configurations"):

    # Print current time and configuration number
current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"\nProcessing configuration {args.cfg} at {current_time}")


gauge = io.readQIOGauge(
    f"{conf_path}/cl21_48_96_b6p3_m0p2416_m0p2050-1000_cfg_{args.cfg}.lime"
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
    pion_2pt = cp.zeros((len(mom_list), latt_info.Lt), "<c16")
    ncl_2pt = cp.zeros((len(mom_list), latt_info.Lt), "<c16")

    mom_proj = MomentumPhase(latt_info).getPhases([[0, 0, mom] for mom in mom_list],x_src)
    gauge_for_smear = gauge_for_flex_smear(latt_info, gauge, zdir, scale_z, mom_smear_phase)

    # create quark source and compute propagator
    point_source_quark = source.propagator(latt_info, "point", x_src)
    if latt_info.mpi_rank == 0:
        # log_memory("create source")
        start_time=log_time("create source",start_time)
        

    point_source_smear_quark = source.gaussianSmear(point_source_quark, gauge_for_smear, radius, nsteps)
    if latt_info.mpi_rank == 0:
        # log_memory("smear source")
        start_time=log_time("smear source",start_time)


    dirac.loadGauge(gauge,True)
    if latt_info.mpi_rank == 0:
        start_time=log_time("reload gauge",start_time)
    smear_point_propag_quark = invertLCPropagator(dirac, point_source_smear_quark, dir = 1)
    if latt_info.mpi_rank == 0:
        # log_memory("inversion quark")
        start_time=log_time("inversion",start_time)

    del point_source_smear_quark


    smear_smear_propag_quark = source.gaussianSmear(smear_point_propag_quark, gauge_for_smear, radius, nsteps)

    if latt_info.mpi_rank == 0:
        start_time=log_time("smear sink",start_time)

    del smear_point_propag_quark


    # create antiquark source and compute propagator 
    gauge_for_smear=gauge_for_flex_smear(latt_info,gauge, zdir, scale_z, -mom_smear_phase)
    point_source_smear_antiquark = source.gaussianSmear(point_source_quark, gauge_for_smear, radius, nsteps)
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        # log_memory("smear antiquark source")
        start_time=log_time("smear antiquark source",start_time)
    del point_source_quark

    dirac.loadGauge(gauge,True)
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        start_time=log_time("reload gauge",start_time)
    smear_point_propag_antiquark = invertLCPropagator(dirac, point_source_smear_antiquark, dir = 0)
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        # log_memory("inverse antiquark")
        start_time=log_time("inversion",start_time)
    del point_source_smear_antiquark


    smear_smear_propag_antiquark = source.gaussianSmear(smear_point_propag_antiquark, gauge_for_smear, radius, nsteps)
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        # log_memory("get antiquark propagator")

        print(smear_smear_propag_quark.data.shape)

        print(smear_smear_propag_quark.data[:,:,:,:,:,1:3,3::-3].shape)
        start_time=log_time("get antiquark propagator",start_time)
    del smear_point_propag_antiquark

    
    # Time the contraction
    cp.cuda.runtime.deviceSynchronize()
    start_contract = time.time()


    #! contract color and sites
    pion_2pt = oe.contract(
        "wtzyxijba,wtzyxijba,pwtzyx->pt",   # the slicing will move the sliced dimension to the first two
        smear_smear_propag_antiquark.data.conj()[:,:,:,:,:,3::-3,1:3],
        smear_smear_propag_quark.data[:,:,:,:,:,1:3,3::-3], mom_proj, optimize='optimal'
    )
    # nucleon interpolator can be written as (d^T.(g_g+).Cg5.g+.(g_g+).u) (g_g+).u
    # where g_g+ is diagonal (1,1) for [1,2] index, and Cg5 is off-diagonal (i,-i) for [1,2] index
    sign_array=np.array([1,-1])
    for a, b, c in permutations(tuple(range(3))):
        for d, e, f in permutations(tuple(range(3))):
            sign = 1 if b == (a + 1) % 3 else -1
            sign *= 1 if e == (d + 1) % 3 else -1
            ncl_2pt += sign  * (
                oe.contract(
                    "wtzyxik,i,wtzyxik,k,wtzyxmm,pwtzyx->pt",
                    smear_smear_propag_quark.data[:, :, :, :, :, 1:3, 3::-3, a, d],sign_array,
                    smear_smear_propag_quark.data[:, :, :, :, :, 3:1:-1, 0::3, b, e],sign_array,
                    smear_smear_propag_quark.data[:, :, :, :, :, 1:3, 3::-3, c, f],mom_proj, optimize='optimal'
                )
                + oe.contract(
                    "wtzyxik,i,wtzyxim,k,wtzyxmk,pwtzyx->pt",
                    smear_smear_propag_quark.data[:, :, :, :, :, 1:3, 3::-3, a, d],sign_array,
                    smear_smear_propag_quark.data[:, :, :, :, :, 3:1:-1, 3::-3, b, e],sign_array,
                    smear_smear_propag_quark.data[:, :, :, :, :, 1:3, 0::3, c, f],mom_proj, optimize='optimal'
                )
            )
            
    cp.cuda.runtime.deviceSynchronize()
    end_contract = time.time()
    print(f">>> Contraction time: {end_contract - start_contract:.3f} seconds")
    
    del smear_smear_propag_quark
    del smear_smear_propag_antiquark

    # Gather and average over spatial lattice
    pion_2pt = core.gatherLattice(pion_2pt.get(), [2, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis
    # log_memory("Full computation")


    # Gather and average over spatial lattice
    ncl_2pt = core.gatherLattice(ncl_2pt.get(), [2, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis
    # log_memory("Full computation")

    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        end_tloop = time.time()
        print(f">>> Total T-loop time: {end_tloop - start_tloop:.3f} seconds")

    if latt_info.mpi_rank == 0:
        print("latt_info.Lt: ", latt_info.Lt)
        print("pion_2pt shape: ", np.shape(pion_2pt))
        
        
        pion_2pt = np.roll(pion_2pt, -x_src[3], 2)
        
        pion_2pt_all.append(pion_2pt)


        ncl_2pt = np.roll(ncl_2pt, -x_src[3], 2)

        ncl_2pt_all = np.roll(ncl_2pt, -x_src[3], 2)
        
        dump_dic = {}
        dump_dic[f"pion"] = np.array(pion_2pt_all)
        dump_dic[f"ncl"] = np.array(ncl_2pt_all)
        np.savez(f"data/pion_plus_DA_k{k_smear}_conf{args.cfg}.npz", **dump_dic)
    # print(">>> Mean value of pion_DA: \n", np.mean(pion_DA, axis=0)[:, :20])
dirac.destroy()




if latt_info.mpi_rank == 0:
    total_time_end = time.time()
    print(f"\n Measurement done on configuration {args.cfg} with {len(x_src_list)} sources.\n Total time elapsed {total_time_end-total_time_start} secs.")
# %%
