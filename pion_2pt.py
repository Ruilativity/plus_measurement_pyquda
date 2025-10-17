import os
import time
import numpy as np
import scipy as sp
# import gvar as gv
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
cache_dir="../.cache"
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    print("Created .cache directory for PyQUDA resources")



start_time = time.time()

Ls = 48
Lt = 96
init(mpi_geometry, [Ls, Ls, Ls, Lt], resource_path=cache_dir)
start_time=log_time("Initialization",start_time)

conf_file = f"/work/lqcd/d20b/ensembles/isoClover/cl21_48_96_b6p3_m0p2416_m0p2050-1000/cfgs/cl21_48_96_b6p3_m0p2416_m0p2050-1000_cfg_{args.cfg}.lime"

# Lattice parameters
xi_0, nu = 1.0, 1.0
# kappa =  0.12547  # 0.12575 for pion mass ~175 MeV 
# mass = 1 / (2 * kappa) - 4
# k_smear = 6.0 # k = 0.73 * Pz
mass = -0.2416
k_smear = 0
pz = 0
mom_smear_phase = k_smear*2*np.pi/Ls
inv_precision = 1e-10  # todo

# smearing parameters
radius = 5
nsteps = 15
zdir = 2
scale_z = 1
t_sep_list = list(range(2,12))

csw_r = 1.20537
csw_t = 1.20537
gevp_shift_test = 1 # shift in z direction for GEVP

# multigrid = [[2,4,4,4],[3,3,3,2]]
multigrid = None

latt_info = core.LatticeInfo([Ls, Ls, Ls, Lt], -1, xi_0 / nu)
dirac = core.getDirac(
    latt_info, mass, inv_precision, 1000, xi_0, csw_t, csw_r, multigrid
)


# * gamma.gamma(n) is the same as QLUA setting
C = gamma.gamma(2) @ gamma.gamma(8)
G0 = gamma.gamma(0)
G4 = gamma.gamma(8)
G5 = gamma.gamma(15)
G4G5 = gamma.gamma(7)
G5Z = gamma.gamma(11)
G5X = gamma.gamma(13)
G5P = (G4G5+1j*G5Z) / cp.sqrt(2)
G5M = (G4G5-1j*G5Z) / cp.sqrt(2)


all_gammas_l = [G5,G4G5]
all_gammas_r = [G5,-G4G5]
# all_gammas_l = [G5]
# all_gammas_r = [G5]


z_list = list(range(Ls))
z_max = 10

# Choose 2 points in each direction using linspace or slicing
src_grids=[4,4,4,4]
# src_grids=[1,1,1,1]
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
mom_list = list(range(pz-1, pz+2))

# pion_pdf = []
pion_2pt = []

if latt_info.mpi_rank == 0:
    pion_3pt_gi = {}
    pion_3pt_cg = {}
    for t_sep in t_sep_list:
        pion_3pt_gi[f'tsep{t_sep}'] = []
        pion_3pt_cg[f'tsep{t_sep}'] = [] 


# for cfg_idx, cfg in tqdm(enumerate(cfg_list), desc="Processing configurations"):

    # Print current time and configuration number
current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# print(f"\nProcessing configuration {args.cfg} at {current_time}")


gauge = io.readQIOGauge(conf_file)
dirac.loadGauge(gauge)



if latt_info.mpi_rank == 0:
    # log_memory("gauge load")
    start_time=log_time("gauge load",start_time)


# src_idx=0
# x_src=x_src_list[src_idx]
for src_idx, x_src in enumerate(x_src_list):

    cp.cuda.runtime.deviceSynchronize()
    start_tloop = time.time()

    pion_2pt_tmp = cp.zeros((len(z_list), len(mom_list), latt_info.Lt), "<c16")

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
    smear_point_propag_quark = core.invertPropagator(dirac, point_source_smear_quark)
    if latt_info.mpi_rank == 0:
        # log_memory("inversion quark")
        start_time=log_time("inversion",start_time)

    del point_source_smear_quark


    smear_smear_propag_quark = source.gaussianSmear(smear_point_propag_quark, gauge_for_smear, radius, nsteps)

    if latt_info.mpi_rank == 0:
        start_time=log_time("smear sink",start_time)


    if k_smear != 0:
        # create antiquark source and compute propagator 
        del smear_point_propag_quark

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
    
    else:
        smear_point_propag_antiquark = smear_point_propag_quark
        smear_smear_propag_antiquark = smear_smear_propag_quark
    
    
    

    for z in z_list:
        # Time the contraction
        cp.cuda.runtime.deviceSynchronize()
        start_contract = time.time()

        #! contract color and sites
        pion_2pt_tmp[z] = oe.contract(
            "wtzyxijba,wtzyxijba,pwtzyx->pt",   # the slicing will move the sliced dimension to the first two
            smear_smear_propag_antiquark.data.conj(),
            smear_smear_propag_quark.data,
            mom_proj, optimize='optimal'
        )
             
        cp.cuda.runtime.deviceSynchronize()
        end_contract = time.time()
        print(f">>> Contraction time: {end_contract - start_contract:.3f} seconds")
        
        # Time the shift operation
        cp.cuda.runtime.deviceSynchronize()
        start_shift = time.time()
                
        #! shift each fermion's data
        smear_smear_propag_quark = smear_smear_propag_quark.shift(-1, Z) 
        #! should eventually return to origin after full loop of z < Ls
        
        cp.cuda.runtime.deviceSynchronize()
        end_shift = time.time()
        print(f">>> Shift time: {end_shift - start_shift:.3f} seconds")

    if latt_info.mpi_rank == 0:
        # log_memory("get antiquark propagator")
        start_time=log_time("2pt contraction",start_time)
    
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        end_tloop = time.time()
        print(f">>> Total T-loop time: {end_tloop - start_tloop:.3f} seconds")


    # Gather and average over spatial lattice
    pion_2pt_tmp = core.gatherLattice(pion_2pt_tmp.get(), [2, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis
    
    if latt_info.mpi_rank == 0:
        pion_2pt_tmp = np.roll(pion_2pt_tmp, -x_src[3], 2)
        pion_2pt.append(pion_2pt_tmp)

if latt_info.mpi_rank == 0:
    print("latt_info.Lt: ", latt_info.Lt)
    np.save(f"data/pion_plus_2pt_k{k_smear}_conf{args.cfg}.npy", np.array(pion_2pt))

    # dump_dic = {}
    # dump_dic[f"2pt"] = np.array(pion_2pt)
    # np.savez(f"data/pion_plus_2pt_k{k_smear}_conf{args.cfg}.npz", **dump_dic)

dirac.destroy()

if latt_info.mpi_rank == 0:
    total_time_end = time.time()
    print(f"\n Measurement done on configuration {args.cfg} with {len(x_src_list)} sources.\n Total time elapsed {total_time_end-total_time_start} secs.")
# %%
