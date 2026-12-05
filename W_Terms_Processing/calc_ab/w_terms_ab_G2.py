#Import Libraries
import numpy as np
import glob
from collections import OrderedDict
import h5py
import math
import hdf5plugin
from netCDF4 import Dataset
import numba
import numba as nb
from numba import jit, set_num_threads, config, threading_layer, njit
import os
import copy
import time
import fx_io_rams
from fx_io_rams import read_head, read_head_base, save_rams_to_netcdf3, read_var
import xarray as xr

@jit(nopython=True,parallel=True,fastmath=True,cache=True)
def laplacian_finite_difference(f, dx, dy):
    """
    Calculates the horizontal Laplacian of a 2D field using second-order 
    centered finite differences.

    Args:
        f (np.ndarray): The 2D scalar field.
        dx (float): Grid spacing in the x-direction.
        dy (float): Grid spacing in the y-direction.

    Returns:
        np.ndarray: The Laplacian field (values at the interior points).
    """
    # Create an empty array for the result, same size as input
    laplacian_f = np.zeros_like(f)

    # Apply the 5-point stencil formula for interior points
    # The formula is (f[i+1, j] + f[i-1, j] - 2*f[i, j]) / dx**2 + 
    # (f[i, j+1] + f[i, j-1] - 2*f[i, j]) / dy**2
    #laplacian_f[1:-1, 1:-1] = (
    #    f[2:, 1:-1] + f[:-2, 1:-1] - 2 * f[1:-1, 1:-1]
    #) / dx**2 + (
    #    f[1:-1, 2:] + f[1:-1, :-2] - 2 * f[1:-1, 1:-1]
    #) / dy**2

    # Apply the 4-point stencil formula for interior points
    #laplacian_f[1:-1, 1:-1] = (
    #    f[2:, 1:-1] + f[:-2, 1:-1] + f[1:-1, 2:] + f[1:-1, :-2] - 4 * f[1:-1, 1:-1]
    #) / dx**2 

    # Apply the 9-point stencil formula for interior points
    laplacian_f[1:-1, 1:-1] = (
        (f[2:, 1:-1] + f[:-2, 1:-1] + f[1:-1, 2:] + f[1:-1, :-2]) / 2 +
        (f[:-2, :-2] + f[2:,:-2] + f[:-2,2:] + f[2:,2:]) / 4
        - 3 * f[1:-1, 1:-1]
    ) / dx**2

    return laplacian_f


@jit(nopython=True,parallel=True,fastmath=True,cache=True)
def A(v, dx, dy, dz_3d):
    """
    Computes the action of (-) the Poisson operator on any
    vector v_{ijk} for the interior grid nodes, thereby automatically applying Dirichlet BC

    Parameters
    ----------
    v : numpy.ndarray
        input vector
    dx : float
         grid spacing in the x direction
    dy : float
        grid spacing in the y direction
    dz : float (note 3d variable)
        grid spacing in the z direction


    Returns
    -------
    Av : numpy.ndarray
        action of A on v
    """

#    dz_3d_squared = dz_3d[0:]**2.0
#    multiplication_factor_3D = (4.0/dx**2.0)+(2.0/dz_3d_squared)
    #Av = (multiplication_factor_3D[1:-1,1:-1,1:-1] * v[1:-1,1:-1,1:-1]) - (v[1:-1,1:-1,:-2]+v[1:-1,1:-1,2:])/dx**2 - (v[1:-1,:-2,1:-1]+v[1:-1,2:,1:-1])/dy**2 \
    #                   -(v[:-2,1:-1,1:-1]+v[2:,1:-1,1:-1])/dz_3d_squared[1:-1,1:-1,1:-1]

    # To account for variable dz
    dz_3d_squared = dz_3d[:-1,:,:]*dz_3d[:-1,:,:]
    multiplication_factor_3D = (4.0/dx**2.0)+(2.0/dz_3d_squared)
    Av = (multiplication_factor_3D[:-1,1:-1,1:-1] * v[1:-1,1:-1,1:-1]) - (v[1:-1,1:-1,:-2]+v[1:-1,1:-1,2:])/dx**2 - (v[1:-1,:-2,1:-1]+v[1:-1,2:,1:-1])/dy**2 \
                       -(v[:-2,1:-1,1:-1]+v[2:,1:-1,1:-1])/dz_3d_squared[:-1,1:-1,1:-1]

    return Av

@njit(nopython=True,parallel=True,fastmath=True,cache=True) #- 176
def jacobi_numba_ab_all_vector_CGDBC(p0,dx,dy,dz_3D,RHS,MAX_ITER,TOL,ddiff_flag):

    # Place holders for the residual r and A(d)
    r = np.zeros(np.shape(p0))
    Ar = np.zeros(np.shape(p0))
    pnew = np.zeros(np.shape(p0))

    #pbar = tqdm(total=max_it)
    #pbar.set_description("iter / max_it");

    diff_out = []
    diff_old = 0.0

    it = 0 # iteration counter
    diff = 1.0
    #tol_hist_jac = []

    p = np.copy(p0)
    pold = np.copy(p0)
    pold2 = np.copy(p0)

    # Initial residual r0 and initial search direction d0
    r[1:-1, 1:-1, 1:-1] = -RHS[1:-1, 1:-1, 1:-1] - A(p, dx, dy, dz_3D)
    d = r.copy()

#    start_time = time.time()
#    start_time = np.datetime64('now')
    for iteration in np.arange(0,MAX_ITER+1):

        if iteration > MAX_ITER:
            print('Solution did not converged within the maximum number of iterations')
            print('Last diff was: '+str(np.round(diff,7)))
            break 

        # Laplacian of the search direction.
        Ar[1:-1, 1:-1, 1:-1] = A(d, dx, dy, dz_3D)
        # Magnitude of jump.
        alpha = np.sum(r*r) / np.sum(d*Ar)
        # Iterated solution
        pnew = p + alpha*d
        # Intermediate computation
        beta_denom = np.sum(r*r)
        # Update the residual.
        r = r - alpha*Ar
        # Compute beta
        beta = np.sum(r*r) / beta_denom
        # Update the search direction.
        d = r + beta*d

        #diff = np.sqrt(np.sum((p[2:-2,2:-2,2:-2] - pnew[2:-2,2:-2,2:-2])**2)) / np.size(p[2:-2,2:-2,2:-2])
        diff = np.max(np.abs(p[2:173,2:-2,2:-2] - pnew[2:173,2:-2,2:-2])) # up to 20km
        diff_out.append(diff)


        #diff = l2_diff(pnew, p)
        #tol_hist_jac.append(diff)

        # We update our progress bar
        #pbar.update(1)
        #finish_time = time.time()
#        finish_time = np.datetime64('now')
        if iteration%5.==0.0:
#            print('iteration = ',iteration,'  time:',str(int(finish_time-start_time)),'   diff = ',diff,'min rhoab'' = ',np.min(pnew[3:195,10:-10,10:-10]),' max rho_ab'' = ',np.max(pnew[3:195,10:-10,10:-10]))
            print('iteration = ',iteration,'   diff = ',diff,'min rhoab'' = ',np.min(pnew[2:173,2:-2,2:-2]),' max rho_ab'' = ',np.max(pnew[2:173,2:-2,2:-2]))

        if diff < TOL:
            print("Converged after "+str(iteration + 1)+" iterations")
            break

        # If 4 consecutive differences are larger than a value, then found a local minimum and stop
        if ddiff_flag == 1:
            if iteration > 10:
                if (diff_out[iteration-3]-diff_out[iteration-4]) > 0:
                    if (diff_out[iteration-2]-diff_out[iteration-4]) > 0:
                        if (diff_out[iteration-1]-diff_out[iteration-4]) > 0:
                            if (diff_out[iteration]-diff_out[iteration-4]) > 0:
                                print("Converged after "+str(iteration + 1)+" iterations due to d_diff")
                                pnew = np.copy(pold2)
                                break

        # Get ready for next iteration
        pold2 = np.copy(pold)
        pold = np.copy(p)
        p = np.copy(pnew)

    return pnew, diff_out

def calc_ab_for_case(cn):

    filetype = 'A'
    gridnum = '2'
    dx = 400
    dy = 400
    tol_level = 1e-4
    n_iter = 3000
    
    indata = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'-V1/G3/out_30s/'

    # Get lat/lon bounds from G3 (100m) 
    g3files = sorted(glob.glob(indata+'a-'+filetype+'*g3.h5'))
    g3data = xr.open_dataset(g3files[0], engine="h5netcdf", phony_dims='sort')
    templon = g3data['GLON'][:]
    templat = g3data['GLAT'][:]
    g3lons = [np.min(templon),np.max(templon)]
    g3lats = [np.min(templat),np.max(templat)]
    del(templon,templat)
    g3data.close()

    # Current Grid files
    #WTsavename = 'dommeanT0_dz50_dis25_lt1000_hydcl3'
    hefiles = sorted(glob.glob('/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'-V1/G3/out_30s/a-L*head.txt'))
    h5files = sorted(glob.glob('/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'-V1/G3/out_30s/a-L*g'+gridnum+'.h5'))
    #wtfiles = sorted(glob.glob('/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'-V1/W_Terms/'+cn+'-WT-'+WTsavename+'*g'+gridnum+'.nc'))

    saveadd = 'CGDBC9Df_'+f"{tol_level:.0E}"
    outpath0 = '/tempest/pmarin/monsoon/W_Terms/'+cn+'-V1/'
    #outpath0 = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'-V1/'
    outpath = outpath0+'W_Terms/'


    #check to make sure same number of files
    #if (len(hefiles) != len(h5files)) or (len(hefiles) != len(wtfiles)):
    #    print('Incorrect Number of Files')
    #    exit()

    #for i in np.arange(0,len(h5files)):
    for i in np.arange(72,len(h5files)):   
       
        headfile = hefiles[i]
        h5file = h5files[i]
        #wtfile = wtfiles[i]
        print(h5file)

        # Read header file to get array
        zmn, ztn, nx_out, ny_out, dxy, npa = read_head(headfile,h5file)

        #For first file time get bounds
        if i == 72:

            # Get Lat/Lon indicies for same area as G3 for other grids
            gdata = xr.open_dataset(h5file, engine="h5netcdf", phony_dims='sort')
            glon = gdata['GLON'][:]
            glat = gdata['GLAT'][:]
            idx0 = int(np.where(np.abs(np.nanmean(glon,axis=0)-g3lons[0].data) == np.min(np.abs(np.nanmean(glon,axis=0)-g3lons[0].data)))[0])
            idx1 = int(np.where(np.abs(np.nanmean(glon,axis=0)-g3lons[1].data) == np.min(np.abs(np.nanmean(glon,axis=0)-g3lons[1].data)))[0])
            idy0 = int(np.where(np.abs(np.nanmean(glat,axis=1)-g3lats[0].data) == np.min(np.abs(np.nanmean(glat,axis=1)-g3lats[0].data)))[0])
            idy1 = int(np.where(np.abs(np.nanmean(glat,axis=1)-g3lats[1].data) == np.min(np.abs(np.nanmean(glat,axis=1)-g3lats[1].data)))[0])
            gdata.close()
               
        # Calculate air density (adjusted for moisture and condensate) at current time
        timenow = time.time()
        epsi = 0.622;
        print(h5file)
        rams_file = h5py.File(h5file, 'r')

        # Constants for calculating total integrated condensate
        cp = 1004; # J/kg/K
        rd_gs = 287.0
        rv_gs = 461.5
        rd = 287.0; # J/kg/K
        p00 = 100000; # Reference Pressure

        # Load variables needed to calculate density
        th = rams_file['THETA'][:,idy0:idy1,idx0:idx1]#[0:zmax,ny1:ny2,nx1:nx2]
        pi = rams_file['PI'][:,idy0:idy1,idx0:idx1]#[0:zmax,ny1:ny2,nx1:nx2]

        # Convert RAMS native variables to temperature and pressure
        pres = np.power((pi/cp),cp/rd)*p00
        temp = th*(pi/cp)
        del(th,pi)
        time1 = time.time()
        print('calc pres, temp',str(time1-timenow))

        # Get water vapot and total water mixing ratio
        rv = rams_file['RV'][:,idy0:idy1,idx0:idx1]#[0:zmax,ny1:ny2,nx1:nx2]
        rtp = rams_file['RTP'][:,idy0:idy1,idx0:idx1]#[0:zmax,ny1:ny2,nx1:nx2]

        # Calculate atmospheric density
        #temp = temp*(1+rv/epsi)/(1+rtp)
        #dens = pres/(rd*temp)
        #Updated density temperature value
        temp = temp*(1+(rv_gs/rd_gs)*rv)/(1+rtp)
        dens = pres/(rd*temp)
        del(pres,temp,rv,rtp)
        rams_file.close()
        time2 = time.time()
        print('calc dens',str(time2-timenow))   

        # 3D variable Z Array (simple version for no topography)
        timenow = time.time()
        zte_diff = np.diff(ztn) # Different of thermodynamic laters
        zte_diff = np.insert(zte_diff,len(zmn)-1,zte_diff[len(zmn)-2])

        topt = read_var(h5file,'TOPT',idy0,idy1,idx0,idx1) # Read topography from RAMS
        zt_diff_3d3 = np.tile(zte_diff[:, np.newaxis, np.newaxis], (1, np.shape(topt)[0], np.shape(topt)[1]))
        print('calc dz3d array',str(time2-timenow))

        timenow = time.time()
        #############
        ### Calculate RHS
        #############
        # RHS of the equation of poisson equation for rho_ab
        #rhs_ab = -1.0*9.81*(np.gradient(np.gradient(dens,dx,axis=(2)),dx,axis=(2)) + \
        #             np.gradient(np.gradient(dens,dy,axis=(1)),dy,axis=(1)))

        # RHS of the equation of poisson equation for rho_ab / better calculatuion of horizontal laplacian
        rhs_ab = np.zeros(np.shape(dens))
        for k in np.arange(0,np.shape(rhs_ab)[0]):
            rhs_ab[k,:,:] = -1.0*9.81*laplacian_finite_difference(dens[k,:,:],dx,dy)
        rhs_ab = np.ma.getdata(rhs_ab[:,:,:])

        del(dens)
        time2 = time.time()
        print('calc RHS of equation',str(time2-timenow))

        # Solve Poisson Equation with Conjugate Gradient Jacobi Method (num iter, tol, ddiff_flag)
        temp_array = np.zeros_like(rhs_ab) # initialize with zeros
        set_num_threads(3)
        start_time = time.perf_counter()
        rho_bar_ab, ddiff = jacobi_numba_ab_all_vector_CGDBC(temp_array,dx,dy,zt_diff_3d3,rhs_ab,n_iter,tol_level,0)
        finish_time = time.perf_counter()
        print(finish_time-start_time) 

        #############
        ### Write out results
        #############                    
        # Make output directories if they do not exist
        if not os.path.exists(outpath0):
            os.makedirs(outpath0)
        if not os.path.exists(outpath):
            os.makedirs(outpath)

        # Specify variable names to write out and new names in netcdf file
        vars_in = [rho_bar_ab,np.log10(np.array(ddiff))]
        var_names = ['rho_bar_ab','diff']
        timenow = time.time()
        print('prewrite',cn,time.time())
        # Write out data to new netcdf files
        fx_io_rams.save_rams_to_netcdf3(h5file, ztn, ztn, vars_in, var_names, cn, outpath,saveadd+'cl3',1,idy0,idy1,idx0,idx1)

        print('write: cl3',cn,time.time()-timenow)
        del(rho_bar_ab,ddiff)
    return

#cns = ['WPO1.1-R','WPO1.1-RPR','PHI2.1-R','PHI1.1-R','SIO1.1-R']
#cns = ['MED1.1-R']
#cns = ['EAO1.1-R','MIL1.1-R']
#cns = ['USA2.1-R','MED1.1-R']
#cns = ['MIL1.2-R','USA1.1-R']

cns = ['WPO1.1-R']
cns = ['MED1.1-R','PHI2.1-R','PHI1.1-R']
cns = ['USA1.1-R','USA2.1-R','SIO1.1-R']
cns = ['WPO1.1-RPR']
cns = ['MED1.1-R','PHI2.1-R']
cns = ['USA1.1-R']
cns = ['SIO1.1-R']
#cns = ['MIL1.2-R','MIL1.1-R','EAO1.1-R']

from multiprocessing import Pool
if __name__ == '__main__':
    pool = Pool(processes=1)
    pool.map(calc_ab_for_case,cns)

