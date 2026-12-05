import numpy as np
import datetime
import sys
import glob
import os
import h5py
from collections import OrderedDict
import hdf5plugin
import copy
import pickle
import matplotlib.pyplot as plt
from fx_io_rams import read_head, read_head_base, save_rams_to_netcdf, pad_w_terms, read_var
import xarray as xr

# Calculate density form RAMS data
def calc_dens(h5file,idy0,idy1,idx0,idx1):
    cp = 1004; # J/kg/K
    rd = 287; # J/kg/K
    p00 = 100000; # Reference Pressure
        
    # Load variables needed to calculate density
    th = read_var(h5file,'THETA',idy0,idy1,idx0,idx1)
    pi = read_var(h5file,'PI',idy0,idy1,idx0,idx1)
    rv = read_var(h5file,'RV',idy0,idy1,idx0,idx1)
        
    # Convert RAMS native variables to temperature and pressure
    pres = np.power((pi/cp),cp/rd)*p00
    temp = th*(pi/cp)
    del(th,pi)
    
    # Calculate atmospheric density
    dens = pres/(rd*temp*(1+0.61*rv))
    del(pres,temp,rv)

    return dens

# Calculate Horizontal Advection
def calc_hadv(h5file,dx,dy,idy0,idy1,idx0,idx1):
    Wedge = read_var(h5file,'WP',idy0,idy1,idx0,idx1)

   # Load W,U,V
    w = read_var(h5file,'WP',idy0,idy1,idx0,idx1)
    u = read_var(h5file,'UP',idy0,idy1,idx0,idx1)
    v = read_var(h5file,'VP',idy0,idy1,idx0,idx1)
    
    w = w[:,1:,1:]
    u = u[1:,1:,:]
    v = v[1:,:,1:] # Now RAMS on similar grid to WRF

    # calculate midpoints for all the variables (centers of boxes)
    Wmids = 0.5*(w[1:,:,:]+w[:-1,:,:])
    Umids = 0.5*(u[:,:,1:]+u[:,:,:-1])
    Vmids = 0.5*(v[:,1:,:]+v[:,:-1,:])
    del(w,u,v)
    
    # Calculate W at x edges, and use that for x advection
    W4U = 0.5*(Wmids[:,:,1:]+Wmids[:,:,:-1])

    # Calculate W at y edges, and use that for y advection
    W4V = 0.5*(Wmids[:,1:,:]+Wmids[:,:-1,:])

    # add X and Y advection
    UADV = -Umids[:,:,1:-1] * (W4U[:,:,1:]-W4U[:,:,:-1]) / dx
    VADV = -Vmids[:,1:-1,:] * (W4V[:,1:,:]-W4V[:,:-1,:]) / dy
    del(Wmids,Umids,Vmids,W4U,W4V)

    # Save results as a cube
    hadv = VADV[:,:,1:-1] + UADV[:,1:-1,:]    
    hadv = hadv[1:-1,:,:]
    
    return hadv

# Calculate Vertical Advection
def calc_vadv(h5file,Zedge,idy0,idy1,idx0,idx1):
    Wedge = read_var(h5file,'WP',idy0,idy1,idx0,idx1) # Read in W
    Wmids = 0.5*(Wedge[1:,:,:]+Wedge[:-1,:,:]) # Recalculate w and mid-points of grid box
    wdwdz = -Wmids * (Wedge[1:,:,:]-Wedge[:-1,:,:]) / (Zedge[1:,:,:]-Zedge[:-1,:,:]) # Calculate Vertical Advection
    del(Wedge,Wmids,Zedge)
    wdwdz = wdwdz[1:-1,2:-1,2:-1]  # Place it on the same grid
    return wdwdz

# Calcualte Condensate Loading
def calc_buoy_cond(TWC):
    g = 9.80
    var = TWC # Calculate total condensate
    var_B_CL = var * -g # Calculate condensate loading term  
    # Convert values to the same grids for all terms
    var_B_CL = var_B_CL[2:-1,2:-1,2:-1]
    return var_B_CL

# Calculate Thermal Buoyancy
def calc_buoy_thermal(h5file,base3d,idy0,idy1,idx0,idx1):
    g = 9.80
    var = read_var(h5file,'THETA',idy0,idy1,idx0,idx1)*(1. + 0.61*read_var(h5file,'RV',idy0,idy1,idx0,idx1)) # Read in and calc Virtual Pot. Temp.
    var_P_data = var - base3d # Calculate perturbatio from base state
    var_B_TH = g * var_P_data / base3d  # Calculate thermal buoyancy
    del(var_P_data,var,base3d)
    # Convert values to the same grids for all terms
    var_B_TH = var_B_TH[2:-1,2:-1,2:-1]
    return var_B_TH

# Calculate Thermal Buoyancy from Density
def calc_buoy_thermal_dens(h5file,base3d,idy0,idy1,idx0,idx1):
    g = 9.80
    cp = 1004; # J/kg/K
    rd = 287; # J/kg/K
    p00 = 100000; # Reference Pressure  
    varT = read_var(h5file,'THETA',idy0,idy1,idx0,idx1)*(1. + 0.61*read_var(h5file,'RV',idy0,idy1,idx0,idx1)) # Read in and calc Virtual Pot. Temp.
    varP = np.power((read_var(h5file,'PI',idy0,idy1,idx0,idx1)/cp),cp/rd)*p00
    var = varP/(rd*varT*(read_var(h5file,'PI',idy0,idy1,idx0,idx1)/cp))
    print('new computation')
    var_P_data = var - base3d # Calculate perturbatio from base state
    var_B_TH = -g * var_P_data / base3d  # Calculate thermal buoyancy
    del(var_P_data,varT,varP,var,base3d)
    # Convert values to the same grids for all terms
    var_B_TH = var_B_TH[2:-1,2:-1,2:-1]
    return var_B_TH

def calc_ppgf_pi(h5file,Zedge,base3d,idy0,idy1,idx0,idx1):

    cp = 1004; # J/kg/K
    # Calculate Perturbation PI
    var = read_var(h5file,'PI',idy0,idy1,idx0,idx1)/cp
    var_P_data = var - base3d/cp # Calculate perturbatio from base state

    # Virtual Potential Temperature
    varth = read_var(h5file,'THETA',idy0,idy1,idx0,idx1)*(1. + 0.61*read_var(h5file,'RV',idy0,idy1,idx0,idx1))

    # Calculate pi prime at grid box vertical edges
    Pedge = 0.5*(var_P_data[1:,:,:]+var_P_data[:-1,:,:])    
    del(var_P_data,var)
    
    # Calculate VPGF
    VPGF = -cp*varth[1:-1,:,:]*(Pedge[1:,:,:]-Pedge[:-1,:,:])/(Zedge[1:-1,:,:]-Zedge[:-2,:,:])     
    del(varth,Pedge,Zedge)
    
    VPGF = VPGF[1:,2:-1,2:-1]
    return VPGF


