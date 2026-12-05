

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

#from https://stackoverflow.com/questions/6518811/interpolate-nan-values-in-a-numpy-array
def nan_helper(y):
    """Helper to handle indices and logical indices of NaNs.

    Input:
        - y, 1d numpy array with possible NaNs
    Output:
        - nans, logical indices of NaNs
        - index, a function, with signature indices= index(logical_indices),
          to convert logical indices of NaNs to 'equivalent' indices
    Example:
        >>> # linear interpolation of NaNs
        >>> nans, x= nan_helper(y)
        >>> y[nans]= np.interp(x(nans), x(~nans), y[~nans])
    """
    
    return np.isnan(y), lambda z: z.nonzero()[0]

def smooth_tri(arr,size):
    import numpy as np
    from scipy import signal
    
    # Pad array
    arr2 = np.pad(arr,(int(size/2)+1,int(size/2)+1),mode='edge')
    
    smooth_data = np.zeros(len(arr2))
    w = signal.triang(size)
    w_norm = w/np.sum(w)
    for t in np.arange(int(size/2),len(arr2)-int(size/2)):
        cnt_w = 0
        for tt in np.arange(t-int(size/2),t+int(size/2)+1):
            smooth_data[t] = smooth_data[t] + (w_norm[cnt_w]*arr2[tt])       
            cnt_w = cnt_w + 1         
    #smooth_data[0:int(size/2)] = arr[0:int(size/2)]
    #smooth_data[(len(arr)-int(size/2)):] = arr[(len(arr)-int(size/2)):]
    smooth_data = smooth_data[(int(size/2)+1):(len(arr2)-int(size/2)-1)]
    return smooth_data

#Create Base State
def create_base_dom_mean(var_scr, Zmids):

    nvl = np.arange(0,25000,250) # vertical levels of new base state profile
    if len(np.shape(Zmids)) == 4:
        # for time evolving heights in WRF
        Zmids_now = Zmids[tt,:,:,:]
    else:
        Zmids_now = Zmids

    # create 1D arrays for the data
    V_interp = var_scr.flatten()
    Z_interp = Zmids_now.flatten()
    Z_interp = Z_interp[~np.isnan(V_interp)]
    V_interp = V_interp[~np.isnan(V_interp)]
    Z_interp = np.float32(Z_interp)
    V_interp = np.float32(V_interp)

    V_avg = np.zeros(len(nvl)); V_cnt = np.zeros(len(nvl))
    for zz in np.arange(0,len(nvl)):
        # Find all grid points within 10m of our new profile levels (nvl)
        idxs = np.where(np.abs(Z_interp-nvl[zz])<125)
        V_cnt[zz] = len(idxs[0]) # number of grid points that fall within the 5m distance
        print(nvl[zz],V_cnt[zz])
        if len(idxs[0]) < 1000: # if less than 100 grid points, not enough to get a good base state
            V_avg[zz] = np.nan
        else:
            V_avg[zz] = np.nanmedian(V_interp[idxs])

    # Eliminate vertical levels where there were no data in the model
    nvl2 = nvl[~np.isnan(V_avg)]
    V_avg2 = V_avg[~np.isnan(V_avg)]

    return V_avg2, nvl2

#Create Base State
def create_base_i(var_scr, Zmids, case, varname):

    V_base = np.zeros(np.shape(var_scr))
    nvl = np.arange(0,25000,50) # vertical levels of new base state profile
    popt = OrderedDict(); pcov = OrderedDict();
    V_avg_smo_save = OrderedDict(); nvl_save = OrderedDict();
    var_now = var_scr[:,:,:]

    if len(np.shape(Zmids)) == 4:
        # for time evolving heights in WRF
        Zmids_now = Zmids[tt,:,:,:]
    else:
        Zmids_now = Zmids

    # create 1D arrays for the data
    V_interp = var_now.flatten()
    Z_interp = Zmids_now.flatten()
    Z_interp = Z_interp[~np.isnan(V_interp)]
    V_interp = V_interp[~np.isnan(V_interp)]
    Z_interp = np.float32(Z_interp)
    V_interp = np.float32(V_interp)

    V_avg = np.zeros(len(nvl)); V_cnt = np.zeros(len(nvl))
    for zz in np.arange(0,len(nvl)):
        # Find all grid points within 10m of our new profile levels (nvl)
        idxs = np.where(np.abs(Z_interp-nvl[zz])<10)
        V_cnt[zz] = len(idxs[0]) # number of grid points that fall within the 5m distance
        if len(idxs[0]) < 1000: # if less than 100 grid points, not enough to get a good base state
            V_avg[zz] = np.nan
        else:
            V_avg[zz] = np.nanmedian(V_interp[idxs])

    # Eliminate vertical levels where there were no data in the model
    nvl2 = nvl[~np.isnan(V_avg)]
    V_avg2 = V_avg[~np.isnan(V_avg)]

    from scipy.interpolate import interp1d
    fb = interp1d(nvl2, V_avg2,kind="linear",fill_value="extrapolate")
    del(nvl2,V_avg2)
    V_avg = fb(nvl)

    #V_avg_smo = smooth_121(V_avg)
    #V_avg_smo = smooth_121(V_avg_smo)        
    #V_avg_smo = smooth_121(V_avg_smo)
    #V_avg_smo = smooth_121(V_avg_smo)
    #V_avg_smo = smooth_121(V_avg_smo)

    from scipy import signal
    #V_avg_smo = signal.savgol_filter(V_avg,49,3)
    V_avg_smo = smooth_tri(V_avg,49)

    #V_avg_smo_11 = smooth_tri(V_avg_smo,11)
    #V_avg_smo_21 = smooth_tri(V_avg_smo,21)
    #V_avg_smo_31 = smooth_tri(V_avg_smo,31)
    #V_avg_smo_41 = smooth_tri(V_avg_smo,41)
    #V_avg_smo_51 = smooth_tri(V_avg_smo,51)
    #V_avg_smo_71 = smooth_tri(V_avg_smo,71)
    #V_avg_smo_91 = smooth_tri(V_avg_smo,91)


    #wsize = 11
    #window = signal.triang(wsize)
    #window = window/np.sum(window)
    #V_avg_smo = signal.convolve(V_avg_smo, window, mode='full')
    #V_avg_smo = V_avg_smo[int(wsize/2):len(V_avg_smo)-int(wsize/2)] 


    #wsize = 49
    #window = signal.triang(wsize)
    #window = window/np.sum(window)
    #V_avg2 = np.pad(V_avg, (wsize, wsize),mode='edge')
    #V_avg_smo = signal.convolve(V_avg2, window, mode='same')
    #V_avg_smo = V_avg_smo[wsize:(len(V_avg_smo)-wsize)] 
    #logging.info(varname)
    #plotdir='/group_workspaces/jasmin2/acpc/public/pmarin/Base_States/Test/'+varname+'/'
    #import os
    #os.makedirs(plotdir, exist_ok=True)
    #filename=model+'_'+case+'_'+str(tt)+'_tri1km_20_10_1000_med.png'

    #Z_interp = Z_interp[~np.isnan(V_interp)]
    #V_interp = V_interp[~np.isnan(V_interp)]

    #fig = plt.figure;
    #plt.scatter(V_interp,Z_interp,label='all_data')
    #plt.scatter(V_interp,Z_interp,s=1,label='all_data')
    #plt.scatter(V_avg,nvl,label='levels')
    #plt.plot(V_avg_smo,nvl,'-k',label='10m_smooth')
    #plt.plot(V_avg_smo_11,nvl,'-m',label='11')
    #plt.plot(V_avg_smo_31,nvl,'-b',label='31')
    #plt.plot(V_avg_smo_51,nvl,'-g',label='51')
    #plt.plot(V_avg_smo_71,nvl,'-y',label='71')
    #plt.plot(V_avg_smo_91,nvl,'-r',label='91')
    #plt.plot(V_avg_smo,nvl,'-k',label='10m_smooth')
    #plt.ylabel('Altitude (m)')
    #plt.xlabel('value')
    #plt.legend()
    #plt.savefig(os.path.join(plotdir,filename))
    #plt.close()

    V_avg_smo_save = V_avg_smo
    nvl_save = nvl

    from scipy.interpolate import interp1d        
    f = interp1d(nvl, V_avg_smo,kind="linear",fill_value="extrapolate")
    # Use fitted function to calculate base state value for each model grid point
    V_base_state_3D = f(np.array(Zmids_now.flatten()))
    V_base[:,:,:] = V_base_state_3D.reshape(np.shape(Zmids_now))
    del(V_interp,Z_interp,V_base_state_3D)
    del(Zmids,Zmids_now,var_scr,var_now,V_cnt,V_avg)

    return V_base, V_avg_smo_save, nvl_save 
