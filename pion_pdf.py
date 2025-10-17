import os
import time
import numpy as np
import scipy as sp
import gvar as gv
import cupy as cp
from tqdm import tqdm
from pyquda import init
# from pyquda_utils import core, io, source
from opt_einsum import contract
from pyquda.field import LatticeGauge, evenodd
from pyquda_utils import core, io, gamma, source
from pyquda_utils.core import X, Y, Z, T
from pyquda_utils.smear import smear_cg
from datetime import datetime

# import gpt as g
# from pyquda_utils.gpt import LatticePropagatorGPT

# mpi_geometry = g.default.get_single("--mpi_geometry", "1.1.1.4").split(".")
# mpi_geometry = [int(x) for x in mpi_geometry]
mpi_geometry = [1, 1, 1, 1]

if not os.path.exists(".cache"):
    os.makedirs(".cache", exist_ok=True)
    print("Created .cache directory for PyQUDA resources")


Ls = 32
Lt = 48
init(mpi_geometry, [Ls, Ls, Ls, Lt], resource_path=".cache")


conf_path = "cfgs"
cfg_list = range(300,1800,50)
N_conf = len(cfg_list)

# Lattice parameters
xi_0, nu = 1.0, 1.0
kappa = 0.12575  # 0.12575 for pion mass ~175 MeV 
k_smear = 6.0 # k = 0.73 * Pz
mass = 1 / (2 * kappa) - 4
inv_precision = 1e-10  # todo
sigma = [4, 1, 1] # z, y, x
csw_r = 1
csw_t = 1
gevp_shift_test = 4 # shift in z direction for GEVP

multigrid = [[2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 3]]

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


x_src_list = [[0, 0, 0, 0]]
z_list = list(range(8))

mom_list = [8]

pion_pdf = []


for cfg_idx, cfg in tqdm(enumerate(cfg_list), desc="Processing configurations"):

    # Print current time and configuration number
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\nProcessing configuration {cfg} at {current_time}")


    gauge = io.readMILCGauge(
        f"{conf_path}/l3248f211b580m002426m06730m8447a.flow1.gf.{cfg}"
    )
    dirac.loadGauge(gauge)


    if latt_info.mpi_rank == 0:
        cp.cuda.runtime.deviceSynchronize()
        start_tloop = time.time()



    pion_2pt_tmp = cp.zeros((4, tsep+1), "<c16")


    for src_idx, x_src in enumerate(x_src_list):

        mom_proj = MomentumPhase(latt_info).getPhases([[mom, 0, 0] for mom in mom_list],x_src)
        
        # create quark source and compute propagator
        point_source_quark = source.propagator(latt_info, "point", x_src)
        mom_smear_phase = k_smear*2*np.pi/Ls
        
        point_source_smear_quark = point_source_quark.copy()
        point_source_smear_quark.data = evenodd(smear_cg(
            point_source_quark.lexico(), 
            axes = [1,2,3], # z, y, x
            radius = radius, 
            phase = [mom_smear_phase,0,0] # apply momentum smearing in z-direction
        ))


        smear_point_propag_quark1 = core.invertPropagator(dirac, point_source_smear_quark) # first local propogator

        point_source_smear_quark=point_source_smear_quark.shift(gevp_shift_test, Z)

        smear_point_propag_quark2 = core.invertPropagator(dirac, point_source_smear_quark) # second non-local propogator

        smear_smear_propag_quark1 = smear_point_propag_quark1.copy()
        smear_smear_propag_quark1.data = evenodd(smear_cg(
            smear_point_propag_quark1.lexico(), 
            axes = [1,2,3], # z, y, x
            radius = radius, 
            phase = [mom_smear_phase,0,0] # apply momentum smearing in z-direction
        ))

        smear_smear_propag_quark2 = smear_point_propag_quark2.copy()
        smear_smear_propag_quark2.data = evenodd(smear_cg(
            smear_point_propag_quark2.lexico(), 
            axes = [1,2,3], # z, y, x
            radius = radius, 
            phase = [mom_smear_phase,0,0] # apply momentum smearing in z-direction
        ))


        # create antiquark source and compute propagator 
        if mom_smear_phase == 0.0:
            smear_smear_propag_antiquark=smear_smear_propag_quark1
        else:
            point_source_smear_antiquark = point_source_quark.copy()
            point_source_smear_antiquark.data = evenodd(smear_cg(
                point_source_quark.lexico(), 
                axes = [1,2,3], # z, y, x
                radius = radius, 
                phase = [-mom_smear_phase,0,0] # apply momentum smearing in z-direction
            ))


            smear_point_propag_antiquark = core.invertPropagator(dirac, point_source_smear_antiquark)

            smear_smear_propag_antiquark = smear_point_propag_antiquark.copy()
            smear_smear_propag_antiquark.data = evenodd(smear_cg(
                smear_smear_propag_antiquark.lexico(), 
                axes = [1,2,3], # z, y, x
                radius = radius, 
                phase = [-mom_smear_phase,0,0] # apply momentum smearing in z-direction
            ))



        
        smear_smear_propag_backward_data = contract(
            "li,wtzyxjiba,jk->wtzyxklba",
            G4G5 @ G5,
            smear_smear_propag_antiquark.data.conj(),
            G5 @ G4G5
        )
        


        for t_sep_idx, t_sep in enumerate(t_sep_list):
        for z in z_list:
            # Time the contraction
            cp.cuda.runtime.deviceSynchronize()
            start_contract = time.time()
            

            #! contract on each site
            tmp = contract(
                "wtzyxklba,wtzyxklba->wtzyx",
                smear_smear_propag_backward_data,
                smear_smear_propag_quark_shift.data
            )
            #!
            
        
            #! contract for the phase
            pion_DA_tmp[src_idx, z] = contract(
                "wtzyx,pwtzyx->pt",
                tmp,
                mom_proj
            )
            #!
            
            cp.cuda.runtime.deviceSynchronize()
            end_contract = time.time()
            print(f">>> Contraction time: {end_contract - start_contract:.3f} seconds")
            
            # Time the shift operation
            cp.cuda.runtime.deviceSynchronize()
            start_shift = time.time()
                    
            #! shift each fermion's data
            smear_smear_propag_quark_shift = smear_smear_propag_quark_shift.shift(-1, Z)
            #!
            
            cp.cuda.runtime.deviceSynchronize()
            end_shift = time.time()
            print(f">>> Shift time: {end_shift - start_shift:.3f} seconds")
                    
    # Gather and average over spatial lattice
    pion_DA_tmp = core.gatherLattice(pion_DA_tmp.get(), [2, -1, -1, -1]) # 2 means the t-axis is the 2-nd axis


    if latt_info.mpi_rank == 0:
        cp.cuda.runtime.deviceSynchronize()
        end_tloop = time.time()
        print(f">>> Total T-loop time: {end_tloop - start_tloop:.3f} seconds")

    if latt_info.mpi_rank == 0:
        print("latt_info.Lt: ", latt_info.Lt)
        print("pion_DA_tmp shape: ", np.shape(pion_DA_tmp))
        
        for src_idx, x_src in enumerate(x_src_list):
            pion_DA_tmp[src_idx] = np.roll(pion_DA_tmp[src_idx], -x_src[0], 0)
        
        pion_DA.append(pion_DA_tmp)

dirac.destroy()

if latt_info.mpi_rank == 0:
    dump_dic = {}
    dump_dic["pion_DA"] = np.array(pion_DA)
    
    np.savez(f"data/pion_DA_Nconf{N_conf}.npz", **dump_dic)
    # print(">>> Mean value of pion_DA: \n", np.mean(pion_DA, axis=0)[:, :20])

# %%
