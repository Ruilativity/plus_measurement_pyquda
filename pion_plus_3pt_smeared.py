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
from pyquda_utils.smear import gauge_for_flex_smear, invertLCPropagator, gaussianSmearLC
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
mpi_geometry = [1, 1, 1, 1]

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
k_smear = 6.0
pz = 8
mom_smear_phase = k_smear*2*np.pi/Ls
inv_precision = 1e-10  # todo

# smearing parameters
radius = 4.26401
nsteps = 50
zdir = 2
scale_z = 1
t_sep_list = list(range(12))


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
G5P = (G4G5+1j*G5Z) / 2
G5M = (G4G5-1j*G5Z) / 2


all_gammas_l = [G4G5,G4G5+1j*G5Z]
all_gammas_r = [-G4G5,-G4G5-1j*G5Z]
# all_gammas_l = [G5]
# all_gammas_r = [G5]


z_list = list(range(Ls))
z_max = 8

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
x_src_list_old = grid.reshape(-1, 4).tolist()


new_grids = [4,4,4,4]
x_vals_new = np.arange(0, Ls, Ls // new_grids[0], dtype=int)
y_vals_new = np.arange(0, Ls, Ls // new_grids[1], dtype=int)
z_vals_new = np.arange(0, Ls, Ls // new_grids[2], dtype=int)
t_vals_new = np.arange(0, Lt, Lt // new_grids[3], dtype=int)
grid_new = np.stack(np.meshgrid(x_vals_new, y_vals_new, z_vals_new, t_vals_new, indexing='ij'), axis=-1)
x_src_list_new = grid_new.reshape(-1, 4).tolist()


old_set = set(map(tuple, x_src_list_old))
new_set = set(map(tuple, x_src_list_new))

x_src_list = list(new_set - old_set)
x_src_list = [list(item) for item in x_src_list]

# mom_list = [6, 8, 10]
# mom_list = [-1,0,1]
mom_list = list(range(pz-2, pz+3))

# pion_pdf = []
pion_DA = []

if latt_info.mpi_rank == 0:
    pion_3pt_gi = {}
    pion_3pt_cg = {}
    for t_sep in t_sep_list:
        pion_3pt_gi[f'tsep{t_sep}'] = []
        pion_3pt_cg[f'tsep{t_sep}'] = [] 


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


# src_idx=0
# x_src=x_src_list[src_idx]
for src_idx, x_src in enumerate(x_src_list):


    cp.cuda.runtime.deviceSynchronize()
    start_tloop = time.time()

    pion_DA_tmp = cp.zeros((len(z_list), len(mom_list), latt_info.Lt), "<c16")

    mom_proj = MomentumPhase(latt_info).getPhases([[0, 0, mom] for mom in mom_list],x_src)
    gauge_for_smear = gauge_for_flex_smear(latt_info, gauge, zdir, scale_z, mom_smear_phase)

    # create quark source and compute propagator
    point_source_quark = source.propagator(latt_info, "point", x_src)
    if latt_info.mpi_rank == 0:
        # log_memory("create source")
        start_time=log_time(f"create source{src_idx}",start_time)
        

    point_source_smear_quark = gaussianSmearLC(point_source_quark, gauge_for_smear, radius, nsteps, dir = 0)
    if latt_info.mpi_rank == 0:
        # log_memory("smear source")
        start_time=log_time("smear source",start_time)


    dirac.loadGauge(gauge,True)
    if latt_info.mpi_rank == 0:
        start_time=log_time("reload gauge",start_time)
    smear_point_propag_quark = invertLCPropagator(dirac, point_source_smear_quark, dir = 0)
    if latt_info.mpi_rank == 0:
        # log_memory("inversion quark")
        start_time=log_time("inversion",start_time)

    del point_source_smear_quark


    smear_smear_propag_quark = gaussianSmearLC(smear_point_propag_quark, gauge_for_smear, radius, nsteps, dir = 0)

    if latt_info.mpi_rank == 0:
        start_time=log_time("smear sink",start_time)

    del smear_point_propag_quark


    # create antiquark source and compute propagator 
    gauge_for_smear=gauge_for_flex_smear(latt_info,gauge, zdir, scale_z, -mom_smear_phase)
    point_source_smear_antiquark = gaussianSmearLC(point_source_quark, gauge_for_smear, radius, nsteps, dir = 1)
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        # log_memory("smear antiquark source")
        start_time=log_time("smear antiquark source",start_time)
    del point_source_quark

    dirac.loadGauge(gauge,True)
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        start_time=log_time("reload gauge",start_time)
    smear_point_propag_antiquark = invertLCPropagator(dirac, point_source_smear_antiquark, dir = 1)
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        # log_memory("inverse antiquark")
        start_time=log_time("inversion",start_time)
    del point_source_smear_antiquark


    smear_smear_propag_antiquark = gaussianSmearLC(smear_point_propag_antiquark, gauge_for_smear, radius, nsteps, dir = 1)
    cp.cuda.runtime.deviceSynchronize()
    
    if latt_info.mpi_rank == 0:
        # log_memory("get antiquark propagator")
        start_time=log_time("get antiquark propagator",start_time)

    for z in z_list:
        # Time the contraction
        cp.cuda.runtime.deviceSynchronize()
        start_contract = time.time()


        #! contract color and sites
        pion_DA_tmp[z] = oe.contract(
            "wtzyxijba,wtzyxijba,pwtzyx->pt",   # the slicing will move the sliced dimension to the first two
            smear_smear_propag_antiquark.data.conj()[:,:,:,:,:,3::-3,1:3],
            smear_smear_propag_quark.data[:,:,:,:,:,1:3,3::-3], mom_proj, optimize='optimal'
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

    mom_proj_3pt = MomentumPhase(latt_info).getPhase([0, 0, pz] ,x_src)



    for t_sep_idx, t_sep in enumerate(t_sep_list):
        #! 3pt


        pt3_tmp_cg = cp.zeros((Ls, t_sep+1), "<c16")
        pt3_tmp_gi = cp.zeros((2 * z_max, t_sep+1), "<c16")
        t_snk = (x_src[3] + t_sep) % Lt
        tau_list = [(x_src[3] + i) % Lt for i in range(t_sep + 1)]
        seq_source = core.LatticePropagator(latt_info)
        seq_source.data = oe.contract("etzyx,etzyxjkab,ij->etzyxikab", mom_proj_3pt, smear_smear_propag_quark.data, G5P, optimize='optimal')
        seq_source = source.sequential12(seq_source, t_snk)

        if latt_info.mpi_rank == 0:
            # log_memory("get antiquark propagator")
            start_time=log_time(f"seq source at tsep={t_sep}",start_time)

        gauge_for_smear=gauge_for_flex_smear(latt_info,gauge, zdir, scale_z, -mom_smear_phase)
        seq_source_smear = gaussianSmearLC(seq_source, gauge_for_smear, radius, nsteps, dir = 0)
        del seq_source

        if latt_info.mpi_rank == 0:
            # log_memory("get antiquark propagator")
            start_time=log_time(f"smear seq source at tsep={t_sep}",start_time)


        dirac.loadGauge(gauge,True)
        seq_propag = invertLCPropagator(dirac, seq_source_smear, dir = 0)
        del seq_source_smear



        if latt_info.mpi_rank == 0:
            # log_memory("get antiquark propagator")
            start_time=log_time(f"invert seq propagator at tsep={t_sep}",start_time)

        for z in range(0,Ls):

            cp.cuda.runtime.deviceSynchronize()
            start_contract = time.time()
        
            pt3_tmp_cg[z] = oe.contract(
                "etzyxjiba,jk,etzyxkiba->t",
                smear_point_propag_antiquark.data.conj()[:,tau_list,:,:,:,:,1:3],
                G4G5,
                seq_propag.data[:,tau_list,:,:,:,:,3::-3],
            )
            
            cp.cuda.runtime.deviceSynchronize()
            end_contract = time.time()
            print(f">>> Contraction time: {end_contract - start_contract:.3f} seconds")

            # Time the shift operation
            cp.cuda.runtime.deviceSynchronize()
            start_shift = time.time()
                    
            #! shift each fermion's data
            seq_propag = seq_propag.shift(-1, Z) 
            #! should eventually return to origin after full loop of z < Ls
            
            cp.cuda.runtime.deviceSynchronize()
            end_shift = time.time()
            print(f">>> Shift time: {end_shift - start_shift:.3f} seconds")
        for z_shift_dir in range(2):
            seq_propag_shift = seq_propag.copy()
            for z in range(0,z_max):

                # Time the shift operation
                cp.cuda.runtime.deviceSynchronize()
                start_shift = time.time()
                        
                #! shift each fermion's data
                for spin in [3,0]:
                    for color in range(3):
                        fermion = seq_propag_shift.getFermion(spin, color)
                        fermion_shift = gauge.gauge_dirac.covDev(fermion, 2 + z_shift_dir * 4)
                        seq_propag_shift.setFermion(fermion_shift,spin, color)
                
                cp.cuda.runtime.deviceSynchronize()
                end_shift = time.time()
                print(f">>> Shift time: {end_shift - start_shift:.3f} seconds")

                cp.cuda.runtime.deviceSynchronize()
                start_contract = time.time()
            
                pt3_tmp_gi[z + z_shift_dir * z_max] = oe.contract(
                    "etzyxjiba,jk,etzyxkiba->t",
                    smear_point_propag_antiquark.data.conj()[:,tau_list,:,:,:,:,1:3],
                    G4G5,
                    seq_propag_shift.data[:,tau_list,:,:,:,:,3::-3],
                )
                
                cp.cuda.runtime.deviceSynchronize()
                end_contract = time.time()
                print(f">>> Contraction time: {end_contract - start_contract:.3f} seconds")
            
        del seq_propag
        del seq_propag_shift

        pt3_tmp_gi=core.gatherLattice(pt3_tmp_gi.get(), [1, -1, -1, -1])
        pt3_tmp_cg=core.gatherLattice(pt3_tmp_cg.get(), [1, -1, -1, -1])

        if latt_info.mpi_rank == 0:
            
            pion_3pt_gi[f'tsep{t_sep}'].append(pt3_tmp_gi) # * since the 3pt has one more dimension of tsep, 2 means the axis 1 is the latt_info.Lt that needs to be gathered
            
            pion_3pt_cg[f'tsep{t_sep}'].append(pt3_tmp_cg) # * since the 3pt has one more dimension of tsep, 2 means the axis 1 is the latt_info.Lt that needs to be gathered
    
    
    cp.cuda.runtime.deviceSynchronize()
    if latt_info.mpi_rank == 0:
        end_tloop = time.time()
        print(f">>> Total T-loop time: {end_tloop - start_tloop:.3f} seconds")


    # Gather and average over spatial lattice
    pion_DA_tmp = core.gatherLattice(pion_DA_tmp.get(), [2, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis
    
    if latt_info.mpi_rank == 0:
        pion_DA_tmp = np.roll(pion_DA_tmp, -x_src[3], 2)
        pion_DA.append(pion_DA_tmp)

if latt_info.mpi_rank == 0:
    print("latt_info.Lt: ", latt_info.Lt)
    print("pion_DA_tmp shape: ", np.shape(pion_DA_tmp))

    for t_sep in t_sep_list:
        # print(pion_3pt_cg[f'tsep{t_sep}'])
        pion_3pt_cg[f'tsep{t_sep}'] = np.stack(pion_3pt_cg[f'tsep{t_sep}'], axis=0)
        # print(pion_3pt_gi[f'tsep{t_sep}'])
        pion_3pt_gi[f'tsep{t_sep}'] = np.stack(pion_3pt_gi[f'tsep{t_sep}'], axis=0)

    
    
    dump_dic = {}
    dump_dic[f"DA"] = np.array(pion_DA)
    np.savez(f"data/pion_plus_DA_k{k_smear}_conf{args.cfg}.npz", **dump_dic)
    np.savez(f"data/pion_plus_3pt_gi_k{k_smear}_conf{args.cfg}.npz", **pion_3pt_gi)
    np.savez(f"data/pion_plus_3pt_cg_k{k_smear}_conf{args.cfg}.npz", **pion_3pt_cg)

dirac.destroy()

if latt_info.mpi_rank == 0:
    total_time_end = time.time()
    print(f"\n Measurement done on configuration {args.cfg} with {len(x_src_list)} sources.\n Total time elapsed {total_time_end-total_time_start} secs.")
# %%
