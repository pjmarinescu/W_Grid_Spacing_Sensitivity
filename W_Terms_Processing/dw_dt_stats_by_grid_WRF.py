# Import python libraries
import numpy as np
import matplotlib.pyplot as plt
import pickle as pickle
from collections import OrderedDict
import glob
import os
import matplotlib
import xarray as xr
import h5py
from multiprocessing import Pool
import copy
import cv2

cns = ['EAO1.1-WM-V1','PHI1.1-WM-V1','USA1.1-WM-V1','USA2.1-WM-V1','MIL1.2-WM-V1']
cns = ['WPO1.1-WT-V1','SIO1.1-WT-V1','PHI2.1-WT-V1','MED1.1-WT-V1','MIL1.1-WT-V1']
cns = ['EAO1.1-WT-V1','PHI1.1-WT-V1','USA1.1-WT-V1','USA2.1-WT-V1','MIL1.2-WT-V1']
cns = ['EPO1.1-WT-V1','NAM1.1-WT-V1','USA4.1-WT-V1','SAH1.1-WT-V1']
cns = ['EPO1.1-WM-V1','NAM1.1-WM-V1','USA4.1-WM-V1','SAH1.1-WM-V1']


def get_file_list_WRF(wfilepath,wtfilepath,cn,g):
    wfiles = sorted(glob.glob(wfilepath+'wrfout_d0'+str(int(g))+'*'))

    wfiles = wfiles[0::29] # Grab every 30th file / data every 15 mins
    ## COMMENT OUT EXCEPT for BRA1.1-WM-V1, G1 and G2 
    ##wfiles = wfiles[0::3] # Grab every 3rd file, since only 5 minute available for BRA1.1-WM-V1 for G1 and G2

    abfiles = []
    wtfiles = []
    
    #id_short = cn.find('-V1')
    #cn_short = cn[0:id_short]
    #for i in np.arange(0,len(wfiles)):    
    #    datestr = os.path.basename(wfiles[i])[4:21]
    #    if g == 3:
    #        wtfiles.append(wtfilepath+cn_short+'-WT-dommeanT0_dz50_dis25_lt1000_hydcl3-'+datestr+'-g'+str(int(g))+'.nc') 
    #    else:
    #        wtfiles.append(wtfilepath+cn_short+'-WT-G'+str(int(g))+'dommeanT0_dz50_dis25_lt1000_hydcl3-'+datestr+'-g'+str(int(g))+'.nc')
    #    abfiles.append(wtfilepath+cn_short+'-AB-CGDBC_1E-04cl3-'+datestr+'-g'+str(int(g))+'.nc')
    return wfiles,wtfiles,abfiles


# Function to coarsen data to 1.6 km grid
def coarsen_fx(temp_data,dx):
    import copy
    new_data = copy.deepcopy(temp_data)
    nx = int(1600.0 / dx)
    nx_2 = int(nx / 2)
    if nx > 1.0:
        for k in np.arange(0,np.shape(temp_data)[0],1):
            print(k)
            for i in np.arange(nx,np.shape(temp_data)[2]-nx):
                for j in np.arange(nx,np.shape(temp_data)[1]-nx):
                    new_data[k,j,i] = np.mean(temp_data[k,j-nx_2:j+nx_2,i-nx_2:i+nx_2])
    return new_data

# Same functionality as the code above, but ~150x faster for the 400m grid
def coarsen_fx(temp_data,dx):
    new_data = copy.deepcopy(temp_data)
    nx = int(1600.0 / dx)
    nx_2 = int(nx / 2)

    # Define a custom kernel (e.g., 5x5 averaging filter)
    kernel = np.ones((nx, nx), np.float32) / (nx*nx)

    for k in np.arange(0,np.shape(temp_data)[0],1):
#        print(k)
        new_data[k,:,:] = cv2.filter2D(np.array(temp_data[k,:,:].values), -1, kernel)
    return new_data

def grab_grid_points_WRF(cn):

    wthr = 5.0 
    cthr = 0.0001;
    coarsen = 0
    wfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/G3/'
    wtfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/W_Terms/'
    abfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/W_Terms/'
    savepath = '/tempest/pmarin/monsoon/W_Terms/Stats_wgt'+str(int(wthr))+'_cthrp1/'
    os.makedirs(savepath, exist_ok=True)
    
    wfiles = OrderedDict()
    wtfiles= OrderedDict()
    abfiles= OrderedDict()
    for g in np.arange(1,4):
        wfiles[g],wtfiles[g],abfiles[g] = get_file_list_WRF(wfilepath,wtfilepath,cn,g)
        
    g3wdata = xr.open_dataset(wfiles[3][0], engine="h5netcdf",phony_dims='sort')
    g3lons = [np.min(g3wdata['XLONG'].values),np.max(g3wdata['XLONG'].values)]
    g3lats = [np.min(g3wdata['XLAT'].values),np.max(g3wdata['XLAT'].values)]
    g3wdata.close()
        
    #for g in np.arange(1,4):
    for g in np.arange(1,4):
        vars_out = OrderedDict()

        # Grid spacings for each grid
        if g == 1:
           dx = 1600.0
        elif g == 2:
           dx = 400.0
        elif g == 3:
           dx = 100.0

        #for f in np.arange(0,len(wfiles[g])):
        for f in np.arange(0,5): # Loop through 5 file times

            wdata = xr.open_dataset(wfiles[g][f], engine="h5netcdf",phony_dims='sort')
            ylen,xlen = np.shape(wdata['XLAT'][0,:,:])

            # Screen w based on lat / lons of Grid 3 (make sure covering the same region)            
            varnow = wdata['W'][0,0:231,0:ylen-1,0:xlen-1]
            tc_vals_for_thr = (wdata['QCLOUD'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QRAIN'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QSNOW'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QICE'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QGRAUP'][0,0:231,0:ylen-1,0:xlen-1])

            if coarsen == 1:
                w_vals_for_thr = coarsen_fx(varnow,dx)
                varnow = coarsen_fx(varnow,dx)
                tc_vals_for_thr = coarsen_fx(tc_vals_for_thr,dx)
            else:
                w_vals_for_thr = copy.deepcopy(varnow)
            
            # make values outside of grid 3, nans
            cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]>=g3lats[0]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]<=g3lats[1]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]>=g3lons[0]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]<=g3lons[1]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)
          
            # make values below wthr nans
            cond = w_vals_for_thr>wthr
            varnow = np.where(cond,varnow,np.nan)
 
	    # make values below cthr nans
            cond = tc_vals_for_thr>cthr
            varnow = np.where(cond,varnow,np.nan)

            w_filt_r = np.ravel(varnow)
            if f == 0:
                vars_out['WP'] = w_filt_r[~np.isnan(w_filt_r)]
            else:
                vars_out['WP'] = np.concatenate((vars_out['WP'],w_filt_r[~np.isnan(w_filt_r)]))
            del(w_filt_r,varnow)
            ###########################

            varnow = (wdata['PHB'][0,0:231,0:ylen-1,0:xlen-1]+wdata['PH'][0,0:231,0:ylen-1,0:xlen-1])/9.81
            if coarsen == 1:
                varnow = coarsen_fx(varnow,dx)
            
            # make values outside of grid 3, nans
            cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]>=g3lats[0]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]<=g3lats[1]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]>=g3lons[0]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]<=g3lons[1]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)
            
            # make values below wthr, nans
            cond = w_vals_for_thr>wthr
            varnow = np.where(cond,varnow,np.nan)
	    
            # make values below cthr nans
            cond = tc_vals_for_thr>cthr
            varnow = np.where(cond,varnow,np.nan)
            
            wdata.close()
            w_filt_r = np.ravel(varnow)
            if f == 0:
                vars_out['Z_3D'] = w_filt_r[~np.isnan(w_filt_r)]
            else:
                vars_out['Z_3D'] = np.concatenate((vars_out['Z_3D'],w_filt_r[~np.isnan(w_filt_r)]))
            del(w_filt_r,varnow)
            
            ###########################

            varnow = (wdata['QCLOUD'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QRAIN'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QSNOW'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QICE'][0,0:231,0:ylen-1,0:xlen-1]+wdata['QGRAUP'][0,0:231,0:ylen-1,0:xlen-1])
            if coarsen == 1:
                varnow = coarsen_fx(varnow,dx)
            
            # make values outside of grid 3, nans
            cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]>=g3lats[0]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]<=g3lats[1]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]>=g3lons[0]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)

            cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]<=g3lons[1]
            cond_3d = np.tile(cond, (231, 1, 1))
            varnow = np.where(cond_3d,varnow,np.nan)
           
            # make values below wthr, nans
            cond = w_vals_for_thr>wthr
            varnow = np.where(cond,varnow,np.nan)
	    
            # make values below cthr nans
            cond = tc_vals_for_thr>cthr
            varnow = np.where(cond,varnow,np.nan)
 
            wdata.close()
            w_filt_r = np.ravel(varnow)
            if f == 0:
                vars_out['TC'] = w_filt_r[~np.isnan(w_filt_r)]
            else:
                vars_out['TC'] = np.concatenate((vars_out['TC'],w_filt_r[~np.isnan(w_filt_r)]))
            del(w_filt_r,varnow)

            ###########################
            if 'WT' in cn:
                hydros = ['QCLOUD', 'QRAIN', 'QSNOW', 'QICE', 'QGRAUP','QNCLOUD', 'QNRAIN', 'QNICE','H_DIABATIC']
                savename = '_hyd'
            elif 'WM' in cn:
                hydros = ['QCLOUD', 'QRAIN', 'QSNOW', 'QICE', 'QGRAUP','QNGRAUPEL', 'QNRAIN', 'QNICE','QNSNOW','H_DIABATIC']
                savename = '_hyd'

            #hydros = ['T','U','V','W','QVAPOR']
            #savename = '_dyn'
            
            #hydros = ['T','U','V','W','QVAPOR']
            #savename = '_dyn'
            if coarsen == 1:
                savename = '_dyn_coarse_cv'
            for i in np.arange(0,len(hydros)):
                hydro_name = hydros[i]
           
                ylen,xlen = np.shape(wdata['XLAT'][0,:,:])
                print(ylen,xlen)
 
                varnow = wdata[hydro_name][0,0:231,0:ylen-1,0:xlen-1]
                if coarsen == 1:
                    varnow = coarsen_fx(varnow,dx)

                # make values outside of grid 3, nans
                cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]>=g3lats[0]
                cond_3d = np.tile(cond, (231, 1, 1))
                varnow = np.where(cond_3d,varnow,np.nan)

                cond = wdata['XLAT'][0,0:ylen-1,0:xlen-1]<=g3lats[1]
                cond_3d = np.tile(cond, (231, 1, 1))
                varnow = np.where(cond_3d,varnow,np.nan)

                cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]>=g3lons[0]
                cond_3d = np.tile(cond, (231, 1, 1))
                varnow = np.where(cond_3d,varnow,np.nan)

                cond = wdata['XLONG'][0,0:ylen-1,0:xlen-1]<=g3lons[1]
                cond_3d = np.tile(cond, (231, 1, 1))
                varnow = np.where(cond_3d,varnow,np.nan)
            
                # make values below wthr, nans
                cond = w_vals_for_thr>wthr
                varnow = np.where(cond,varnow,np.nan)
	        
                # make values below cthr nans
                cond = tc_vals_for_thr>cthr
                varnow = np.where(cond,varnow,np.nan)

                wdata.close()
                w_filt_r = np.ravel(varnow)
                if f == 0:
                   vars_out[hydro_name] = w_filt_r[~np.isnan(w_filt_r)]
                else:
                   vars_out[hydro_name] = np.concatenate((vars_out[hydro_name],w_filt_r[~np.isnan(w_filt_r)]))
                del(w_filt_r,varnow)

        print(vars_out) 
        with open(savepath+cn+'_'+str(g)+savename+'.p', 'wb') as handle:
            pickle.dump([vars_out,wfiles,wtfiles],handle, protocol=pickle.HIGHEST_PROTOCOL)

        del(vars_out)
    return

if __name__ == '__main__':

    pool = Pool(processes=2)
    pool.map(grab_grid_points_WRF,cns)
