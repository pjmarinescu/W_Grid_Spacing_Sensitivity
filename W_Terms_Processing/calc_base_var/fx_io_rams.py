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
import re
import xarray as xr

# Function to read rams hdf files
#def read_var(filename,varname):
#    with h5py.File(filename,"r") as f:
#        data_out = f[varname][:,450:550,400:500]
#    return data_out

def read_var(filename,varname,idy0,idy1,idx0,idx1):
    with h5py.File(filename,"r") as f:
        if len(np.shape(f[varname])) == 3:
            #data_out = f[varname][:,:,:]
            data_out = f[varname][:,idy0:idy1,idx0:idx1]
        else:
            #data_out = f[varname][:,:]
            data_out = f[varname][idy0:idy1,idx0:idx1]
    return data_out

# Function to read RAMS header files
def read_head(headfile,h5file):
    
    # Function that reads header files from RAMS
    
    # Inputs:
    #   headfile: header file including full path in str format
    #   h5file: h5 datafile including full path in str format
    
    # Returns:
    #   zmn: height levels for momentum values (i.e., grid box upper and lower levels)
    #   ztn: height levels for thermodynaic values (i.e., grid box centers)
    #   nx:: the number of x points for the domain associated with the h5file
    #   ny: the number of y points for the domain associated with the h5file
    #   npa: the number of surface patches
    
    
    dom_num = h5file[h5file.index('.h5')-1] # Find index of .h5 to determine position showing which nest domain to use

    with open(headfile) as f:
        contents = f.readlines()
        
    idx_zmn = contents.index('__zmn0'+dom_num+'\n')
    nz_m = int(contents[idx_zmn+1])
    zmn = np.zeros(nz_m)
    for i in np.arange(0,nz_m):
        zmn[i] =  float(contents[idx_zmn+2+i])
    
    idx_ztn = contents.index('__ztn0'+dom_num+'\n')
    nz_t = int(contents[idx_ztn+1])
    ztn = np.zeros(nz_t)
    for i in np.arange(0,nz_t):
        ztn[i] =  float(contents[idx_ztn+2+i])
    
    ztop = np.max(ztn) # Model domain top (m)
    
    # Grad the size of the horizontal grid spacing
    idx_dxy = contents.index('__deltaxn\n')
    dxy = float(contents[idx_dxy+1+int(dom_num)].strip())

    idx_npatch = contents.index('__npatch\n')
    npa = int(contents[idx_npatch+2])
    
    idx_ny = contents.index('__nnyp\n')
    idx_nx = contents.index('__nnxp\n')
    ny = np.ones(int(contents[idx_ny+1]))
    nx = np.ones(int(contents[idx_ny+1]))
    for i in np.arange(0,len(ny)):
        nx[i] = int(contents[idx_nx+2+i])
        ny[i] = int(contents[idx_ny+2+i])

    ny_out = ny[int(dom_num)-1]
    nx_out = nx[int(dom_num)-1]

    return zmn, ztn, nx_out, ny_out, dxy, npa 

# Need to convert this to a function
def read_head_base(hfile,h5file):
    
    # Function that reads base state profiles from header files from RAMS
    
    # Inputs:
    #   headfile: header file including full path in str format
    #   h5file: rams data file including full path in str format
    
    # Returns:
    
    # Read all the contents of the header file
    with open(hfile) as f:
        contents = f.readlines()

    # Get the domain number from the rams data file
    dom_num = h5file[h5file.index('.h5')-1] # Find index of .h5 to determine position showing which nest domain to use

    # Grab the dzmn variable
    idx_dzmn = contents.index('__dzmn0'+dom_num+'\n')
    nz_t = int(contents[idx_dzmn+1])
    dzmn = np.zeros(nz_t)
    for i in np.arange(0,nz_t):
        dzmn[i] =  float(contents[idx_dzmn+2+i])

    # Grab the pi base state
    idxb = contents.index('__pi01dn0'+dom_num+'\n')
    nz_t = int(contents[idxb+1])
    pidn = np.zeros(nz_t)
    for i in np.arange(0,nz_t):
        pidn[i] =  float(contents[idxb+2+i])

    # Grab the theta-v base state
    idxb = contents.index('__th01dn0'+dom_num+'\n')
    nz_t = int(contents[idxb+1])
    thdn = np.zeros(nz_t)
    for i in np.arange(0,nz_t):
        thdn[i] =  float(contents[idxb+2+i])

    # Grab the density base state
    idxb = contents.index('__dn01dn0'+dom_num+'\n')
    nz_t = int(contents[idxb+1])
    dndn = np.zeros(nz_t)
    for i in np.arange(0,nz_t):
        dndn[i] =  float(contents[idxb+2+i])

    # Grab the water vapor base state
    idxb = contents.index('__rt01dn0'+dom_num+'\n')
    nz_t = int(contents[idxb+1])
    rtdn = np.zeros(nz_t)
    for i in np.arange(0,nz_t):
        rtdn[i] =  float(contents[idxb+2+i])

    return dzmn, pidn, thdn, dndn, rtdn

def pad_w_terms(in3d):
    
    # Function to pad terms in rams, where are creater with 2:-1 arrays due to gradient calculations
    # pads terms to original sizes
    out3d = np.insert(in3d,np.shape(in3d)[0],-999,axis=0)
    out3d = np.insert(out3d,0,-999,axis=0)
    out3d = np.insert(out3d,0,-999,axis=0)

    out3d = np.insert(out3d,np.shape(out3d)[1],-999,axis=1)
    out3d = np.insert(out3d,0,-999,axis=1)
    out3d = np.insert(out3d,0,-999,axis=1)

    out3d = np.insert(out3d,np.shape(out3d)[2],-999,axis=2)
    out3d = np.insert(out3d,0,-999,axis=2)
    out3d = np.insert(out3d,0,-999,axis=2)
    
    return out3d

def save_rams_to_netcdf(h5path, ztn, vars_in,var_names,cn,outpath,saveadd,effb_flag):
 
    # Function that saves extra RAMS variables as compressed NetCDF files
    
    # Inputs:
    #   h5file: h5 datafile including full path in str format
    #   zmn: vertical dimension in RAMS (grid midpoints)
    #   vars_in: array of 2D varables to be saved
    #   var_names: names of variables in saved file
    #   cn: Incus casename for saving
    #   outpath: pathname where to save netcdf files     
        
    # xarray needs two dicts: data and coordinates. 
    # Start with 2D coordinates
    coords_out = dict()

    # Pull RAMS model output date from filename
    rams_path_fnonly = h5path.split('/')[-1]
    gridnum = rams_path_fnonly[len(rams_path_fnonly)-4:len(rams_path_fnonly)-3]
    rams_date_str = re.findall("a-[LA]-(.*?)-g"+gridnum+".h5", rams_path_fnonly)[0]
    rams_date = datetime.datetime.strptime(rams_date_str, "%Y-%m-%d-%H%M%S")

    # Create coordinates for output data
    coords_out['time'] = [rams_date,] 
    coords_out['X'] = np.arange(0, np.shape(vars_in[0])[2], 1)
    coords_out['Y'] = np.arange(0, np.shape(vars_in[0])[1], 1)
    coords_out['Z'] = ztn
    coords_out['lat'] = (['Y', 'X'], read_var(h5path,'GLAT'))
    coords_out['lon'] = (['Y', 'X'], read_var(h5path,'GLAT'))

    # Next do the data_out
    data_out = dict()
    # 3D variable, always z by y by x
    for v in np.arange(0,len(vars_in)):
        data_out[var_names[v]] = (['Z','Y', 'X'], vars_in[v])

    save_data = xr.Dataset(data_vars = data_out, coords=coords_out)

    encoding =  {"zlib": True, "complevel": 6, "least_significant_digit": 5} # Compression
    if effb_flag == 0:
        save_filename = cn+'-WT-'+saveadd+'-'+rams_date_str+'-g'+gridnum+'.nc'
    elif effb_flag == 1:
        save_filename = cn+'-AB-'+saveadd+'-'+rams_date_str+'-g'+gridnum+'.nc'
    print('Saving '+save_filename+' to path: '+outpath)
    save_data.to_netcdf(outpath+'/'+save_filename, encoding={var_name: encoding for var_name in list(save_data.variables)}, engine='netcdf4')

    return rams_date_str


def save_rams_to_netcdf2(h5path, ztn, vars_in,var_names,cn,outpath,saveadd,effb_flag):
 
    # Function that saves extra RAMS variables as compressed NetCDF files
    
    # Inputs:
    #   h5file: h5 datafile including full path in str format
    #   zmn: vertical dimension in RAMS (grid midpoints)
    #   vars_in: array of 2D varables to be saved
    #   var_names: names of variables in saved file
    #   cn: Incus casename for saving
    #   outpath: pathname where to save netcdf files     
        
    # xarray needs two dicts: data and coordinates. 
    # Start with 2D coordinates
    coords_out = dict()

    # Pull RAMS model output date from filename
    rams_path_fnonly = h5path.split('/')[-1]
    gridnum = rams_path_fnonly[len(rams_path_fnonly)-4:len(rams_path_fnonly)-3]
    rams_date_str = re.findall("a-[LA]-(.*?)-g"+gridnum+".h5", rams_path_fnonly)[0]
    rams_date = datetime.datetime.strptime(rams_date_str, "%Y-%m-%d-%H%M%S")

    # Create coordinates for output data
    coords_out['time'] = [rams_date,] 
    coords_out['X'] = np.arange(0, np.shape(vars_in[0])[2], 1)
    coords_out['Y'] = np.arange(0, np.shape(vars_in[0])[1], 1)
    coords_out['Z'] = ztn
    coords_out['lat'] = (['Y', 'X'], read_var(h5path,'GLAT'))
    coords_out['lon'] = (['Y', 'X'], read_var(h5path,'GLAT'))

    # Next do the data_out
    data_out = dict()
    # 3D variable, always z by y by x
    for v in np.arange(0,len(vars_in)):
        data_out[var_names[v]] = (['Z','Y', 'X'], vars_in[v])

    save_data = xr.Dataset(data_vars = data_out, coords=coords_out)

    encoding =  {"zlib": True, "complevel": 5, "least_significant_digit": 5} # Compression
    if effb_flag == 0:
        save_filename = cn+'-WT-'+saveadd+'-'+rams_date_str+'-g'+gridnum+'.nc'
    elif effb_flag == 1:
        save_filename = cn+'-AB-'+saveadd+'-'+rams_date_str+'-g'+gridnum+'.nc'
    print('Saving '+save_filename+' to path: '+outpath)
    save_data.to_netcdf(outpath+'/'+save_filename, encoding={var_name: encoding for var_name in list(save_data.variables)}, engine='netcdf4')

    return rams_date_str


def save_rams_to_netcdf3(h5path, ztn, ztn1, vars_in,var_names,cn,outpath,saveadd,effb_flag,idy0,idy1,idx0,idx1):
 
    # Function that saves extra RAMS variables as compressed NetCDF files
    
    # Inputs:
    #   h5file: h5 datafile including full path in str format
    #   zmn: vertical dimension in RAMS (grid midpoints)
    #   vars_in: array of 2D varables to be saved
    #   var_names: names of variables in saved file
    #   cn: Incus casename for saving
    #   outpath: pathname where to save netcdf files     
        
    # xarray needs two dicts: data and coordinates. 
    # Start with 2D coordinates
    coords_out = dict()

    # Pull RAMS model output date from filename
    rams_path_fnonly = h5path.split('/')[-1]
    gridnum = rams_path_fnonly[len(rams_path_fnonly)-4:len(rams_path_fnonly)-3]
    rams_date_str = re.findall("a-[LA]-(.*?)-g"+gridnum+".h5", rams_path_fnonly)[0]
    rams_date = datetime.datetime.strptime(rams_date_str, "%Y-%m-%d-%H%M%S")

    # Create coordinates for output data
    coords_out['time'] = [rams_date,] 
    coords_out['X'] = np.arange(idx0, idx1, 1)
    coords_out['Y'] = np.arange(idy0, idy1, 1)
    coords_out['Z'] = ztn
    coords_out['Zi'] = ztn1
    coords_out['lat'] = (['Y', 'X'], read_var(h5path,'GLAT',idy0,idy1,idx0,idx1))
    coords_out['lon'] = (['Y', 'X'], read_var(h5path,'GLAT',idy0,idy1,idx0,idx1))

    # Next do the data_out
    data_out = dict()
    # 3D variable, always z by y by x
    for v in np.arange(0,len(vars_in)):
        print(var_names[v],np.shape(vars_in[v]))
        if (len(np.shape(vars_in[v])) == 1) and (effb_flag == 1):
            #print('Saving ddiff')
            coords_out['iter'] = np.arange(1,len(vars_in[v])+1)
            #print(var_names[v])
            #print(vars_in[v])
            data_out[var_names[v]] = (['iter'],vars_in[v])
        elif len(np.shape(vars_in[v])) == 1:
            data_out[var_names[v]] = (['Zi'],vars_in[v])
        else:
            data_out[var_names[v]] = (['Z','Y', 'X'], vars_in[v])

    save_data = xr.Dataset(data_vars = data_out, coords=coords_out)

    encoding =  {"zlib": True, "complevel": 3, "least_significant_digit": 5} # Compression
    if effb_flag == 0:
        save_filename = cn+'-WT-'+saveadd+'-'+rams_date_str+'-g'+gridnum+'.nc'
    elif effb_flag == 1:
        save_filename = cn+'-AB-'+saveadd+'-'+rams_date_str+'-g'+gridnum+'.nc'
    print('Saving '+save_filename+' to path: '+outpath)
    save_data.to_netcdf(outpath+'/'+save_filename, encoding={var_name: encoding for var_name in list(save_data.variables)}, engine='netcdf4')

    return rams_date_str
