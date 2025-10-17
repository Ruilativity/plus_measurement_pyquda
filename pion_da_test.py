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

Ls = 4
Lt = 4
init(mpi_geometry, [Ls, Ls, Ls, Lt], resource_path=".cache")
start_time=log_time("Initialization",start_time)

# Lattice parameters
xi_0, nu = 1.0, 1.0
kappa = 0.05  # 0.12575 for pion mass ~175 MeV 
mass = 1 / (2 * kappa) - 4
# k_smear = 6.0 # k = 0.73 * Pz
k_smear = 0.5
mom_smear_phase = 2* k_smear * np.pi / Ls
inv_precision = 1e-10  # todo

# smearing parameters
radius = 2
nsteps = 5
zdir = 2
scale_z = 2


csw_r = 1
csw_t = 1
gevp_shift_test = 4 # shift in z direction for GEVP

# multigrid = [[4,4,4,4],[2,2,2,3]]
# multigrid = [[4,4,4,4]]
multigrid = None

latt_info = core.LatticeInfo([Ls, Ls, Ls, Lt], -1, xi_0 / nu)
dirac = core.getWilson(
    latt_info, mass, inv_precision, 1000, multigrid
)


# * gamma.gamma(n) is the same as QLUA setting
C = gamma.gamma(2) @ gamma.gamma(8)
G0 = gamma.gamma(0)
G4 = gamma.gamma(8)
G5 = gamma.gamma(15)
G4G5 = gamma.gamma(7)
G5Z = gamma.gamma(11)

# mom_list = [6, 8, 10]
mom_list = [-1,0,1]

# pion_pdf = []
pion_DA = []


# for cfg_idx, cfg in tqdm(enumerate(cfg_list), desc="Processing configurations"):

    # Print current time and configuration number


gauge = io.readNERSCGauge(f"3pt_test_nersc.cfg")
dirac.loadGauge(gauge)


gauge_for_smear=gauge_for_flex_smear(latt_info,gauge, zdir, scale_z, mom_smear_phase)

start_time=log_time("gauge load",start_time)


cp.cuda.runtime.deviceSynchronize()
start_tloop = time.time()


pion_DA_tmp = cp.zeros((len(mom_list), latt_info.Lt), "<c16")


x_src=[0,0,0,0]
mom_proj = MomentumPhase(latt_info).getPhases([[0, 0, mom] for mom in mom_list],x_src)

# create quark source and compute propagator
point_source_quark = source.propagator(latt_info, "point", x_src)
mom_smear_phase = k_smear*2*np.pi/Ls
start_time=log_time("create source",start_time)
    

point_source_smear_quark = source.gaussianSmear(point_source_quark, gauge_for_smear, radius, nsteps)

start_time=log_time("smear source",start_time)




dirac.loadGauge(gauge)
start_time=log_time("reload gauge",start_time)


smear_point_propag_quark = core.invertPropagator(dirac, point_source_smear_quark)

start_time=log_time("inversion",start_time)



smear_smear_propag_quark = source.gaussianSmear(smear_point_propag_quark, gauge_for_smear, radius, nsteps)

start_time=log_time("smear sink",start_time)




gauge_for_smear=gauge_for_flex_smear(latt_info,gauge, zdir, scale_z, -mom_smear_phase)
point_source_smear_antiquark = source.gaussianSmear(point_source_quark, gauge_for_smear, radius, nsteps)

start_time=log_time("smear antiquark source",start_time)

dirac.loadGauge(gauge)
start_time=log_time("reload gauge",start_time)
smear_point_propag_antiquark = core.invertPropagator(dirac, point_source_smear_antiquark)
start_time=log_time("inversion",start_time)


smear_smear_propag_antiquark = source.gaussianSmear(smear_point_propag_antiquark, gauge_for_smear, radius, nsteps)

start_time=log_time("get antiquark propagator",start_time)




smear_smear_propag_backward_data = oe.contract(
    "li,wtzyxjiba,jk->wtzyxklba",
    G4G5 @ G5,
    smear_smear_propag_antiquark.data.conj(),
    G5 @ G4G5, optimize='optimal'
)



#! contract on each site
tmp = oe.contract(
    "wtzyxklba,wtzyxlkba->wtzyx",
    smear_smear_propag_backward_data,
    smear_smear_propag_quark.data, optimize='optimal'
)
#!


#! contract for the phase
pion_DA_tmp= oe.contract(
    "wtzyx,pwtzyx->pt",
    tmp,
    mom_proj
)
#!
# Gather and average over spatial lattice
pion_DA_tmp = core.gatherLattice(pion_DA_tmp.get(), [1, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis
log_memory("Full computation")
print(pion_DA_tmp)

cp.cuda.runtime.deviceSynchronize()
end_tloop = time.time()
print(f">>> Total T-loop time: {end_tloop - start_tloop:.3f} seconds")


print("latt_info.Lt: ", latt_info.Lt)
print("pion_DA_tmp shape: ", np.shape(pion_DA_tmp))

for src_idx, x_src in enumerate(x_src_list):
    pion_DA_tmp[src_idx] = np.roll(pion_DA_tmp[src_idx], -x_src[0], 0)

pion_DA.append(pion_DA_tmp)


dump_dic = {}
dump_dic[f"pion_DA"] = np.array(pion_DA)

np.savez(f"data/pion_DA_k0.5.npz", **dump_dic)

