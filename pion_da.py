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
k_smear = 5.0
pz = 8
mom_smear_phase = k_smear*2*np.pi/Ls
inv_precision = 1e-10  # todo

# smearing parameters
radius = 3
nsteps = 35
zdir = 2
scale_z = 0.07


csw_r = 1
csw_t = 1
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


z_list = list(range(Ls))

# Choose 2 points in each direction using linspace or slicing
# src_grids=[4,4,2,2]
src_grids=[4,4,2,2]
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
    pion_DA_tmp = cp.zeros((len(z_list), len(all_gammas_l), len(mom_list), latt_info.Lt), "<c16")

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


    if mom_smear_phase == 0.0:
        del point_source_quark


    dirac.loadGauge(gauge,True)
    if latt_info.mpi_rank == 0:
        start_time=log_time("reload gauge",start_time)
    smear_point_propag_quark = core.invertPropagator(dirac, point_source_smear_quark)
    if latt_info.mpi_rank == 0:
        # log_memory("inversion quark")
        start_time=log_time("inversion",start_time)

    del point_source_smear_quark


    smear_smear_propag_quark = source.gaussianSmear(smear_point_propag_quark, gauge_for_smear, radius, nsteps)

    if latt_info.mpi_rank == 0:
        start_time=log_time("smear sink",start_time)

    del smear_point_propag_quark


    # create antiquark source and compute propagator 
    if mom_smear_phase == 0.0:
        smear_smear_propag_antiquark=smear_smear_propag_quark.copy()
        
        # if latt_info.mpi_rank == 0:
            # log_memory("get antiquark propagator")
    else:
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
        smear_point_propag_antiquark = core.invertPropagator(dirac, point_source_smear_antiquark)
        cp.cuda.runtime.deviceSynchronize()
        if latt_info.mpi_rank == 0:
            # log_memory("inverse antiquark")
            start_time=log_time("inversion",start_time)
        del point_source_smear_antiquark


        smear_smear_propag_antiquark = source.gaussianSmear(smear_point_propag_antiquark, gauge_for_smear, radius, nsteps)
        cp.cuda.runtime.deviceSynchronize()
        if latt_info.mpi_rank == 0:
            # log_memory("get antiquark propagator")
            start_time=log_time("get antiquark propagator",start_time)
        del smear_point_propag_antiquark


        # log_memory("get shifted propagator")

    smear_smear_propag_backward_data = cp.zeros((len(all_gammas_l), *smear_smear_propag_antiquark.data.shape),dtype=smear_smear_propag_antiquark.data.dtype)
    for g_idx, gamma1 in enumerate(all_gammas_l):
        smear_smear_propag_backward_data[g_idx] = oe.contract(
            "li,wtzyxjiba,jk->wtzyxklba",
            gamma1 @ G5,
            smear_smear_propag_antiquark.data.conj(),
            G5 @ all_gammas_r[g_idx], optimize='optimal'
        )

    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        log_memory("partial contraction")
        start_time=log_time("partial contraction",start_time)
    # del smear_smear_propag_antiquark

    for z in z_list:
        # Time the contraction
        cp.cuda.runtime.deviceSynchronize()
        start_contract = time.time()
        

        #! contract color and sites
        pion_DA_tmp[z] = oe.contract(
            "gwtzyxjiba,wtzyxklba,pwtzyx->gpt",
            smear_smear_propag_backward_data,
            smear_smear_propag_quark.data, mom_proj, optimize='optimal'
        )
             
        cp.cuda.runtime.deviceSynchronize()
        end_contract = time.time()
        print(f">>> Contraction time: {end_contract - start_contract:.3f} seconds")
        
        # Time the shift operation
        cp.cuda.runtime.deviceSynchronize()
        start_shift = time.time()
                
        #! shift each fermion's data
        smear_smear_propag_quark = smear_smear_propag_quark.shift(-1, Z)
        #!
        
        cp.cuda.runtime.deviceSynchronize()
        end_shift = time.time()
        print(f">>> Shift time: {end_shift - start_shift:.3f} seconds")
    
    del smear_smear_propag_quark
    del smear_smear_propag_backward_data

    # Gather and average over spatial lattice
    pion_DA_tmp = core.gatherLattice(pion_DA_tmp.get(), [3, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis
    # log_memory("Full computation")

    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        end_tloop = time.time()
        print(f">>> Total T-loop time: {end_tloop - start_tloop:.3f} seconds")

    if latt_info.mpi_rank == 0:
        print("latt_info.Lt: ", latt_info.Lt)
        print("pion_DA_tmp shape: ", np.shape(pion_DA_tmp))
        
        
        pion_DA_tmp = np.roll(pion_DA_tmp, -x_src[3], 3)
        
        pion_DA.append(pion_DA_tmp)
        
        dump_dic = {}
        dump_dic[f"all-srcs"] = np.array(pion_DA)
        np.savez(f"data/pion_DA_k{k_smear}_conf{args.cfg}.npz", **dump_dic)
    # print(">>> Mean value of pion_DA: \n", np.mean(pion_DA, axis=0)[:, :20])
dirac.destroy()




if latt_info.mpi_rank == 0:
    total_time_end = time.time()
    print(f"\n Measurement done on configuration {args.cfg} with {len(x_src_list)} sources.\n Total time elapsed {total_time_end-total_time_start} secs.")
# %%
