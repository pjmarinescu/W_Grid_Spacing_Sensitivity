"""
Script to plot plan views from RAMS files
"""

import numpy as np
import datetime
import sys
import glob
import rams_tools
import os
import h5py
from collections import OrderedDict
import hdf5plugin
import copy
#from jug import TaskGenerator
from fx_io_rams import read_head, read_head_base, save_rams_to_netcdf, save_rams_to_netcdf2, save_rams_to_netcdf3,  pad_w_terms, read_var
from fx_terms import calc_buoy_cond, calc_vadv, calc_hadv, calc_buoy_thermal, calc_ppgf_pi
import time
from fx_W_Terms_extra import create_base_dom_mean
import xarray as xr
import scipy
print('start script')

# Input data
#cns=['ARG1.2-R','AUS1.1-R','DRC1.1-R','PHI1.1-R','PHI2.1-R','WPO1.1-R','USA1.1-R','RSA1.1-R','BRA1.1-R','BRA1.2-R']
#cns=['ARG1.2-R','AUS1.1-R']#'DRC1.1-R','PHI1.1-R','PHI2.1-R','WPO1.1-R','USA1.1-R','RSA1.1-R','BRA1.1-R','BRA1.2-R']
#cns=['PHI2.1-R']
#cns=['WPO1.1-R','USA1.1-R','RSA1.1-R','BRA1.1-R','BRA1.2-R']
#cns=['RSA1.1-R']
#cns=['WPO1.1-R','WPO1.1-RPR','PHI2.1-R','SIO1.1-R','PHI1.1-R','USA1.1-R','ARG1.1-R','DRC1.1-R','BRA1.1-R','SAU1.1-R','ARG1.2-R','AUS1.1-R']
cns = ['WPO1.1-R']
cns = ['BRA2.1-R','MED1.1-R','BOT1.1-R','USA3.1-R']
cns = ['USA2.1-R']
cns = ['PHI1.1-R','PHI2.1-R','SIO1.1-R','USA1.1-R']
cns = ['USA1.1-R']
cns = ['EAO1.1-R','MIL1.1-R','MIL1.2-R']
cns = ['EAO1.1-R']
cns = ['MIL1.1-R']
cns = ['MIL1.2-R']
cns = ['WPO1.1-RPR']
#cns=['DRC1.1-R','BRA1.1-R','SAU1.1-R','ARG1.2-R','ARG1.1-R']
#cns=['PHI2.1-R']
#cns=['WPO1.1-R','DRC1.1-R']
#filetype = 'L'
#gridnum = '3'
#dx = 100.0
#saveadd = 'G'+gridnum+'dommeanT0_dz250_dis25_lt1000_hydsmo'
#@TaskGenerator
def case_anal(cn):

    filetype = 'L'
    gridnum = '3'
    dx = 100.0
    saveadd = 'G'+gridnum+'dommeanT0_dz250_dis125_lt1000_hydsmo'
    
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

    files = sorted(glob.glob(indata+'a-'+filetype+'*g'+gridnum+'.h5'))
    print(indata+'a-'+filetype+'*g'+gridnum+'.h5')
    hfiles = sorted(glob.glob(indata+'a-'+filetype+'*head.txt'))
    print(files[0],hfiles[0])

    # Loop through all model files
    cntf = 0
    for f in np.arange(0,len(files)):
#    for f in np.array([0,120,121]): 
        print('init',cn,time.time())        
        dfile = files[f]
        hfile = hfiles[f]
                              
        if cntf == 0:

            # Get Lat/Lon indicies for same area as G3 for other grids
            gdata = xr.open_dataset(dfile, engine="h5netcdf", phony_dims='sort')
            glon = gdata['GLON'][:]
            glat = gdata['GLAT'][:]
            idx0 = int(np.where(np.abs(np.nanmean(glon,axis=0)-g3lons[0].data) == np.min(np.abs(np.nanmean(glon,axis=0)-g3lons[0].data)))[0])
            idx1 = int(np.where(np.abs(np.nanmean(glon,axis=0)-g3lons[1].data) == np.min(np.abs(np.nanmean(glon,axis=0)-g3lons[1].data)))[0])+1
            idy0 = int(np.where(np.abs(np.nanmean(glat,axis=1)-g3lats[0].data) == np.min(np.abs(np.nanmean(glat,axis=1)-g3lats[0].data)))[0])
            idy1 = int(np.where(np.abs(np.nanmean(glat,axis=1)-g3lats[1].data) == np.min(np.abs(np.nanmean(glat,axis=1)-g3lats[1].data)))[0])+1
            gdata.close()

            zmn, ztn, nx_out, ny_out, dxy, npa  = read_head(hfiles[0],files[0]) # Read coordinates from header file
            dzmn, pidn, thdn, dndn, rtdn = read_head_base(hfiles[0],files[0]) # Read base state from header file
            ztn2 = ztn 
            dy = dx # Make dy = dx, specified in function read

            # Create topography adjusted heights        
            topt = read_var(dfile,'TOPT',idy0,idy1,idx0,idx1) # Read topography from RAMS
            Zedge = np.tile(zmn[:, np.newaxis, np.newaxis], (1, np.shape(topt)[0], np.shape(topt)[1]))
            Zmids = np.tile(ztn[:, np.newaxis, np.newaxis], (1, np.shape(topt)[0], np.shape(topt)[1]))
            ztop = np.max(Zedge)
            Zmids_now = np.zeros(np.shape(Zmids))
            Zedge_now = np.zeros(np.shape(Zmids))
            for i in np.arange(0,np.shape(topt)[0]):
                for j in np.arange(0,np.shape(topt)[1]):
                    rtgt = 1. - (topt[i,j] / ztop) # terrain following coordinate adjustment and flat model top
                    Zmids_now[:,i,j] = Zmids[:,i,j]*rtgt + topt[i,j] # Adding topography to the calculation
                    Zedge_now[:,i,j] = Zedge[:,i,j]*rtgt + topt[i,j] # Adding topography to the calculation
            del(Zedge,Zmids)
            ztnm = copy.deepcopy(ztn)
            print(pidn)
            # Replace base state from header file with new base state
            pi = read_var(files[0],'PI',idy0,idy1,idx0,idx1)
            pidn,ztn = create_base_dom_mean(pi,Zmids_now)
            del(pi)
            print(pidn)

            print(thdn)
            thv = read_var(files[0],'THETA',idy0,idy1,idx0,idx1)*(1. + 0.61*read_var(files[0],'RV',idy0,idy1,idx0,idx1))

            thdn,ztn2 = create_base_dom_mean(thv,Zmids_now)
            del(thv)
            print(thdn)

            # Create smoothed equivalent potential temperature field, because domain mean can have lots of stable / noisy layers
            
            thv_smo = scipy.signal.savgol_filter(thdn,8,3)
            thv_smo = scipy.signal.savgol_filter(thv_smo,8,3)

            # Apply bias correction, because smoothing function can create a biase
            nz = 4 # 2km depth (4*250m layers)
            med_val_fix = np.zeros(len(thv_smo))
            thv_smo_bias_cor = thv_smo*1.0
            for i in np.arange(0,len(thv_smo)):
                if i < nz:
                    med_val_fix[i] = np.nanmedian(thv_smo[0:i]-thdn[0:i])
                    #print(i,np.nanmedian(thv_smo[i-i:i+i]-thdn[i-i:i+i]))
                elif i > (len(thv_smo)-nz):
                    med_val_fix[i] = np.nanmedian(thv_smo[i-nz:len(thv_smo)]-thdn[i-nz:len(thv_smo)])
                    #print(i,np.nanmedian(thv_smo[i-nz:len(thv_smo)]-thdn[i-nz:len(thv_smo)]))
                    #print(thv_smo[i-nz:len(thv_smo)]-thdn[i-nz:len(thv_smo)])
                else:
                    med_val_fix[i] = np.nanmedian(thv_smo[i-nz:i+nz]-thdn[i-nz:i+nz])
                    #print(i,np.nanmedian(thv_smo[i-nz:i+nz]-thdn[i-nz:i+nz]))
                thv_smo_bias_cor[i] = thv_smo[i]-med_val_fix[i]
            thv_smo_bias_cor[0] = thv_smo[0]*1.0

            # Calculate pi base state that is in hydrostatic balance with new theta base state
            g = -9.80
            #avg_th = (thdn[1:]+thdn[:-1])/2.0 # Calculate average theta at midlevels
            avg_th = (thv_smo_bias_cor[1:]+thv_smo_bias_cor[:-1])/2.0 # Calculate average theta at midlevels
            pidn_hyd = np.zeros(len(pidn))
            pidn_hyd[len(pidn)-1] = pidn[len(pidn)-1]
            for k in np.arange(len(pidn)-2,-1,-1):
                pidn_hyd[k] = g/avg_th[k]*(ztn2[k]-ztn2[k+1])+pidn_hyd[k+1]
            pidn = copy.deepcopy(pidn_hyd)
            print(pidn)

        from scipy.interpolate import interp1d

        # Interpolate 1D base states to 3D using topography adjusted heights
        fbTref = interp1d(ztn2, thdn,kind="linear",fill_value="extrapolate") # Thetav base state linear interpolator
        fbPIref = interp1d(ztn, pidn,kind="linear",fill_value="extrapolate") # PI base state linear interpolator
        #fbVref = interp1d(ztn, rtdn,kind="linear",fill_value="extrapolate") # Water base state linear interpolator
        Tbase_3dref = np.zeros(np.shape(Zmids_now))
        PIbase_3dref = np.zeros(np.shape(Zmids_now))
        #Vbase_3dref = np.zeros(np.shape(Zmids))
        for i in np.arange(0,np.shape(topt)[0]):
            for j in np.arange(0,np.shape(topt)[1]):
                Tbase_3dref[:,i,j] = fbTref(Zmids_now[:,i,j])
                PIbase_3dref[:,i,j] = fbPIref(Zmids_now[:,i,j])
                #Vbase_3dref[:,i,j] = fbVref(Zmids_now[:,i,j])

        print('base',cn,time.time())
        
        ### Calculate W tendency equation terms
        # Calculate Condensate Loading
        TWC = read_var(dfile,'RTP',idy0,idy1,idx0,idx1)-read_var(dfile,'RV',idy0,idy1,idx0,idx1)
        wacc_B_CL = calc_buoy_cond(TWC)
        del(TWC)
        #print(np.shape(wacc_B_CL))

        print('CL',cn,time.time())

        # Calculate Vertical Advection
        wacc_VA = calc_vadv(dfile,Zedge_now,idy0,idy1,idx0,idx1)
        #print(np.shape(wacc_VA))

        # Calculate Horizontal Advection
        wacc_HA = calc_hadv(dfile,dx,dy,idy0,idy1,idx0,idx1)
        #print(np.shape(wacc_HA))

        print('ADV',cn,time.time())

        # Calculate Thermal Buoyancy
        wacc_B_TH = calc_buoy_thermal(dfile,Tbase_3dref,idy0,idy1,idx0,idx1)
        #print(np.shape(wacc_B_TH))

        print('BTH',cn,time.time())

        wacc_PPGF_pi = calc_ppgf_pi(dfile,Zedge_now,PIbase_3dref,idy0,idy1,idx0,idx1)
        #print(np.shape(wacc_B_TH))

        print('PPGF',cn,time.time())

        # pad all the terms with -999 in edges where calculations not conducted due to gradients
        wacc_B_CL = pad_w_terms(wacc_B_CL)
        wacc_VA = pad_w_terms(wacc_VA)
        wacc_HA = pad_w_terms(wacc_HA)
        wacc_B_TH = pad_w_terms(wacc_B_TH)
        wacc_PPGF_pi = pad_w_terms(wacc_PPGF_pi)

        print('pad',cn,time.time())

        # Make output directories if they do not exist
        outpath0 = '/tempest/pmarin/monsoon/W_Terms/'+cn
        outpath0 = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'-V1/'
        outpath = outpath0+'/out/'
        outpath = outpath0+'W_Terms/'
        if not os.path.exists(outpath0):
            os.makedirs(outpath0)
        if not os.path.exists(outpath):
            os.makedirs(outpath)
     

        # Specify variable names to write out and new names in netcdf file
        vars_in = [wacc_B_TH, wacc_PPGF_pi, wacc_B_CL, wacc_VA, wacc_HA, Tbase_3dref, PIbase_3dref, Zmids_now, thdn, pidn, ztn2]
        var_names = ['B_TH','VPPG','B_CL','VADV','HADV','Base_TH','Base_PI','Z_3D','Base_TH_1D','BASE_PI_1D','Z_1D']
        print('prewrite',cn,time.time())
        # Write out data to new netcdf files
        #save_rams_to_netcdf(dfile, ztnm, vars_in, var_names, cn, outpath,saveadd,0)
        #print('write',cn,time.time())

        #save_rams_to_netcdf2(dfile, ztnm, vars_in, var_names, cn, outpath,saveadd+'cl5',0)
        #print('write: cl5',cn,time.time())
        
        save_rams_to_netcdf3(dfile, ztnm, ztn, vars_in, var_names, cn, outpath,saveadd+'cl3',0,idy0,idy1,idx0,idx1)
        print('write: cl3',cn,time.time())
        
        cntf = cntf + 1


    return


from multiprocessing import Pool
if __name__ == '__main__':
#
    pool = Pool(processes=1)
    pool.map(case_anal,cns)

# Driver of code, loop through cases and call case_anal function (above)
for c in np.arange(0,len(cns)):
    print('Starting',cns[c])
    case_anal(cns[c])
