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
import cv2
import copy

cns = ['SIO1.1-R-V1','WPO1.1-R-V1']
cns = ['USA1.1-R-V1','USA2.1-R-V1']
cns = ['PHI2.1-R-V1','MED1.1-R-V1']
cns = ['MIL1.1-R-V1','MIL1.2-R-V1']
cns = ['EAO1.1-R-V1','PHI1.1-R-V1']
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


def get_file_list(wfilepath,wtfilepath,abfilepath,cn,g):
    wfiles = sorted(glob.glob(wfilepath+'a-A*g'+str(int(g))+'.h5'))
    #wfiles = wfiles[0::3]

    id_short = cn.find('-V1')
    cn_short = cn[0:id_short]
    
    abfiles = []
    wtfiles = []
    wlfiles = []
    for i in np.arange(0,len(wfiles)):    
        datestr = os.path.basename(wfiles[i])[4:21]
        wtfiles.append(wtfilepath+cn_short+'-WT-G'+str(int(g))+'dommeanT0_dz250_dis125_lt1000_hydsmocl3-'+datestr+'-g'+str(int(g))+'.nc')
        abfiles.append(abfilepath+cn_short+'-AB-CGDBC9Df_1E-04cl3-'+datestr+'-g'+str(int(g))+'.nc')
        wlfiles.append(wfilepath+'a-L-'+datestr+'-g'+str(int(g))+'.h5')
    return wfiles,wtfiles,abfiles,wlfiles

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


def grab_grid_points(cn):

    hfile = '/monsoon/MODEL/LES_MODEL_DATA/V1/PHI1.1-R-V1/G3/out_30s/a-A-2019-09-10-113000-head.txt' 
    afile = '/monsoon/MODEL/LES_MODEL_DATA/V1/PHI1.1-R-V1/G3/out_30s/a-A-2019-09-10-113000-g3.h5'
    zmn, ztn, nx_out, ny_out, dxy, npa  = read_head(hfile,afile)

    wthr = 5.0;
    cthr = 0.0001;
    if_terms = 1; # include all the terms of the tendency equation
    coarsen = 0; # Coarsen data to 1.6 km grid
    wfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/G3/out_30s/'
    wtfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/W_Terms/'
    abfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/W_Terms/'
    abfilepath = '/tempest/pmarin/monsoon/W_Terms/'+cn+'/W_Terms/'
    savepath = '/tempest/pmarin/monsoon/W_Terms/Stats_wgt'+str(int(wthr))+'_cthrp1/'
    os.makedirs(savepath, exist_ok=True)
    wfiles = OrderedDict()
    wtfiles= OrderedDict()
    abfiles= OrderedDict()
    wlfiles= OrderedDict()
    for g in np.arange(1,4):
        wfiles[g],wtfiles[g],abfiles[g],wlfiles[g]= get_file_list(wfilepath,wtfilepath,abfilepath,cn,g)
        
    for g in np.arange(1,4):
        print(g,wtfiles[g])
        vars_out = OrderedDict()
        #for f in np.arange(0,len(wtfiles[g])):
       
        filetype = 'A'
        indata = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/G3/out_30s/'
        # Get lat/lon bounds from G3 (100m) 
        g3files = sorted(glob.glob(indata+'a-'+filetype+'*g3.h5'))
        g3data = xr.open_dataset(g3files[0], engine="h5netcdf", phony_dims='sort')
        #templon = g3data['GLON'][100:-100,100:-100]
        #templat = g3data['GLAT'][100:-100,100:-100]
        templon = g3data['GLON'][:]
        templat = g3data['GLAT'][:]
        g3lons = [np.min(templon),np.max(templon)]
        g3lats = [np.min(templat),np.max(templat)]
        del(templon,templat)
        g3data.close()

        # Grid spacings for each grid
        if g == 1:
           dx = 1600.0
        elif g == 2:
           dx = 400.0
        elif g == 3:
           dx = 100.0

        for f in np.arange(0,5,1):
        #for f in np.arange(0,121,10): #for lite file tests
            
            if os.path.exists(wtfiles[g][f]):
                wtdata = xr.open_dataset(wtfiles[g][f], engine="h5netcdf")
            wdata = xr.open_dataset(wfiles[g][f], engine="h5netcdf",phony_dims='sort')
            #wdata = xr.open_dataset(wlfiles[g][f], engine="h5netcdf",phony_dims='sort')
            abdata = xr.open_dataset(abfiles[g][f], engine="h5netcdf",phony_dims='sort')

            # Way to get indicies if we have wtfiles
            #idx0 = np.min(wtdata['X']).values
            #idx1 = np.max(wtdata['X']).values+1 # to account for inclusive indexing
            #idy0 = np.min(wtdata['Y']).values
            #idy1 = np.max(wtdata['Y']).values+1 # to account for inclusive indexing

            glon = wdata['GLON'][:]
            glat = wdata['GLAT'][:]
            idx0 = int(np.where(np.abs(np.nanmean(glon,axis=0)-g3lons[0].data) == np.min(np.abs(np.nanmean(glon,axis=0)-g3lons[0].data)))[0][0])
            idx1 = int(np.where(np.abs(np.nanmean(glon,axis=0)-g3lons[1].data) == np.min(np.abs(np.nanmean(glon,axis=0)-g3lons[1].data)))[0][0])+1-1
            idy0 = int(np.where(np.abs(np.nanmean(glat,axis=1)-g3lats[0].data) == np.min(np.abs(np.nanmean(glat,axis=1)-g3lats[0].data)))[0][0])
            idy1 = int(np.where(np.abs(np.nanmean(glat,axis=1)-g3lats[1].data) == np.min(np.abs(np.nanmean(glat,axis=1)-g3lats[1].data)))[0][0])+1-1

            if coarsen == 1:
               coarse_val = coarsen_fx(wdata['WP'][:,idy0:idy1,idx0:idx1],dx)
               cond = coarse_val>wthr
            else:
               cond = wdata['WP'][:,idy0:idy1,idx0:idx1]>=wthr
               cond2 = (wdata['RTP'][:,idy0:idy1,idx0:idx1]-wdata['RV'][:,idy0:idy1,idx0:idx1])>=cthr
            #varnames = ['WP','RTP','RV',]
            #data_out = 
            #vnames = ['DW','WP_ADVDIF','WP_BUOY_COND','WP_BUOY_THETA','WP','WC','UP','VP','RV','THETA','TC','PI','PP','THP','Z_3D','DN0']
            
            
            #vnames = ['DW','WP_ADVDIF','WP_BUOY_COND','WP_BUOY_THETA','WP','WC','UP','VP','RV','THETA','TC','PI','PP','THP','DN0']
            #endsave = '_dyn_coarse_cv'
             
            vnames = ['DW','WP_ADVDIF','WP_BUOY_COND','WP_BUOY_THETA','WP','WC','UP','VP','RV','THETA','TC','PI','PP','THP','DN0','Z_3D','DZ_3D']
            endsave = '_dyn_9Df'
           
            # For testing number of files, changed file interval to every 10 files (every 5 mins) and to lite files
            # vnames = ['WP','TC','Z_3D']
            # endsave = '_lite'

            
            #vnames = ['WP','WC','TC','UP','VP','THETA','RV','DW','WP_ADVDIF','WP_BUOY_COND','WP_BUOY_THETA','Z_3D','RHP','RGP','RSP','RAP','RPP','RRP','RCP','RDP','QGRAUP','QSNOW','QRAIN','QICE','QCLOUD']
 #           endsave = '_hyd'
 #           vnames = ['WP','WC','TC','DW','Z_3D','CHP','CGP','CSP','CAP','CPP','CRP','CCP','CDP','QNGRAUP','QNSNOW','QNRAIN','QNICE','QNCLOUD','CN1NP','CN2NP','CIFNP','REGEN_AERO1_NP','REGEN_AERO2_NP']
#            endsave = '_hydn'
            #vnames = ['WP','WC','TC','DW','Z_3D','CLD2RAINT','EVAPICET','EVAPLIQT','FREEZINGT','ICE2RAINT','LATHEATFRZ','LATHEATVAP','LATHEATFRZT','LATHEATVAPT','MELTICET','MELTINGT','NUCCLDRT','NUCICERT','RAIN2ICET','RIMECLDT','VAPICET','VAPLIQT']
            #endsave = '_pro'
            for v in np.arange(0,len(vnames)):
                vname = vnames[v]
                if vname == 'TC':
                    varnow = wdata['RTP'][:,idy0:idy1,idx0:idx1]-wdata['RV'][:,idy0:idy1,idx0:idx1]
                elif vname == 'DW':
                    varnow = (wdata['WC'][:,idy0:idy1,idx0:idx1]-wdata['WP'][:,idy0:idy1,idx0:idx1])/0.5
                elif vname == 'Z_3D':
                    topt = wdata['TOPT'][idy0:idy1,idx0:idx1].values[:] # Read topography from RAMS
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
                    del(Zedge,Zmids,Zedge_now)
                    varnow = Zmids_now
                elif vname == 'DZ_3D':
                    topt = wdata['TOPT'][idy0:idy1,idx0:idx1].values[:] # Read topography from RAMS
                    Zedge = np.tile(zmn[:, np.newaxis, np.newaxis], (1, np.shape(topt)[0], np.shape(topt)[1]))
                    ztop = np.max(Zedge)
                    Zedge_now = np.zeros(np.shape(Zedge))
                    for i in np.arange(0,np.shape(topt)[0]):
                        for j in np.arange(0,np.shape(topt)[1]):
                            rtgt = 1. - (topt[i,j] / ztop) # terrain following coordinate adjustment and flat model top
                            Zedge_now[:,i,j] = Zedge[:,i,j]*rtgt + topt[i,j] # Adding topography to the calculation
                    del(Zedge)
                    dZ_edge_now = np.diff(Zedge_now,axis=0)
                    dZ_edge_now = np.insert(dZ_edge_now,np.shape(dZ_edge_now)[0],dZ_edge_now[np.shape(dZ_edge_now)[0]-1,:,:],axis=0)                    
                    varnow = dZ_edge_now
                elif vname == 'QGRAUP':
                    varnow = wdata['RHP'][:,idy0:idy1,idx0:idx1]+wdata['RGP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QSNOW':
                    varnow = wdata['RAP'][:,idy0:idy1,idx0:idx1]+wdata['RSP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QRAIN':
                    varnow = wdata['RRP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QICE':
                    varnow = wdata['RPP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QCLOUD':
                    varnow = wdata['RCP'][:,idy0:idy1,idx0:idx1]+wdata['RDP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QNGRAUP':
                    varnow = wdata['CHP'][:,idy0:idy1,idx0:idx1]+wdata['CGP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QNSNOW':
                    varnow = wdata['CAP'][:,idy0:idy1,idx0:idx1]+wdata['CSP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QNRAIN':
                    varnow = wdata['CRP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QNICE':
                    varnow = wdata['CPP'][:,idy0:idy1,idx0:idx1]
                elif vname == 'QNCLOUD':
                    varnow = wdata['CCP'][:,idy0:idy1,idx0:idx1]+wdata['CDP'][:,idy0:idy1,idx0:idx1]
                else:
                    varnow = wdata[vname][:,idy0:idy1,idx0:idx1]
                if coarsen == 1:
                    varnow = coarsen_fx(varnow,dx)

                temp_filt = np.where(cond,varnow,np.nan)
                temp_filt = np.where(cond2,temp_filt,np.nan)
                nz,ny,nx = np.shape(temp_filt)
                if g == 3:
                    nn = 80
                if g == 2:
                    nn = 20
                if g == 1:
                    nn = 5
                temp_filt[:,0:nn,:] = np.nan
                temp_filt[:,:,0:nn] = np.nan
                temp_filt[:,ny-nn:ny,:] = np.nan
                temp_filt[:,:,nx-nn:nx] = np.nan
                del(varnow)
                w_filt_r = np.ravel(temp_filt)
                if f == 0:
                    vars_out[vname] = w_filt_r[~np.isnan(w_filt_r)]
                else:
                    vars_out[vname] = np.concatenate((vars_out[vname],w_filt_r[~np.isnan(w_filt_r)]))
                del(temp_filt,w_filt_r)

            #if os.path.exists(wtfiles[g][f]):           
            if if_terms == 1:
                vnames = ['B_TH','B_CL','VPPG','VADV','HADV'] # Dimensions of Z_3D is not the same as other variables in these files..
                for v in np.arange(0,len(vnames)):
                    vname = vnames[v]
                    temp_varin = wtdata[vname][:,:-1,:-1]
                    if coarsen == 1:
                        temp_varin = coarsen_fx(temp_varin,dx)
                    temp_filt = np.where(cond,temp_varin,np.nan)
                    temp_filt = np.where(cond2,temp_filt,np.nan)
                    nz,ny,nx = np.shape(temp_filt)
                    if g == 3:
                        nn = 80
                    if g == 2:
                        nn = 20
                    if g == 1:
                        nn = 5
                    temp_filt[:,0:nn,:] = np.nan
                    temp_filt[:,:,0:nn] = np.nan
                    temp_filt[:,ny-nn:ny,:] = np.nan
                    temp_filt[:,:,nx-nn:nx] = np.nan
                    w_filt_r = np.ravel(temp_filt)
                    
                    if f == 0:
                        vars_out[vname] = w_filt_r[~np.isnan(w_filt_r)]
                    else:
                        vars_out[vname] = np.concatenate((vars_out[vname],w_filt_r[~np.isnan(w_filt_r)]))
                    del(temp_filt,w_filt_r)

                # Get Base State for calculating rho_bar
                temp_varin = wtdata['Base_TH'][:,:-1,:-1]
                if coarsen == 1:
                    temp_varin = coarsen_fx(temp_varin,dx)
                temp_base_th = np.where(cond,temp_varin,np.nan) 
                temp_base_th = np.where(cond2,temp_base_th,np.nan) 
                nz,ny,nx = np.shape(temp_base_th)
                if g == 3:
                    nn = 80
                if g == 2:
                    nn = 20
                if g == 1:
                    nn = 5
                temp_base_th[:,0:nn,:] = np.nan
                temp_base_th[:,:,0:nn] = np.nan
                temp_base_th[:,ny-nn:ny,:] = np.nan
                temp_base_th[:,:,nx-nn:nx] = np.nan
                temp_base_th = np.ravel(temp_base_th)
                temp_base_th = temp_base_th[~np.isnan(temp_base_th)]
                
                temp_varin = wtdata['Base_PI'][:,:-1,:-1]
                if coarsen == 1:
                    temp_varin = coarsen_fx(temp_varin,dx)
                temp_base_pi = np.where(cond,temp_varin,np.nan) 
                temp_base_pi = np.where(cond2,temp_base_pi,np.nan) 
                nz,ny,nx = np.shape(temp_base_pi)
                if g == 3:
                    nn = 80
                if g == 2:
                    nn = 20
                if g == 1:
                    nn = 5
                temp_base_pi[:,0:nn,:] = np.nan
                temp_base_pi[:,:,0:nn] = np.nan
                temp_base_pi[:,ny-nn:ny,:] = np.nan
                temp_base_pi[:,:,nx-nn:nx] = np.nan
                temp_base_pi = np.ravel(temp_base_pi)
                temp_base_pi = temp_base_pi[~np.isnan(temp_base_pi)]

                # Constants for calculating total integrated condensate
                cp = 1004; # J/kg/K
                rd = 287; # J/kg/K
                p00 = 100000; # Reference Pressure

                # Convert RAMS native variables to temperature and pressure
                pres = np.power((temp_base_pi/cp),cp/rd)*p00
                temp = temp_base_th*(temp_base_pi/cp)
                del(temp_base_th,temp_base_pi)

                # Calculate atmospheric density
                rho_bar = pres/(rd*temp) # 3D that accounts for topography
                del(pres,temp)                

                # Effective Buoyancy
                if g == 3:
                    temp_varin = abdata['rho_bar_ab'][:,idy0:idy1,idx0:idx1]
                    if coarsen == 1:
                        temp_varin = coarsen_fx(temp_varin,dx)
                    temp_filt = np.where(cond,temp_varin,np.nan)
                    temp_filt = np.where(cond2,temp_filt,np.nan)
                else:
                    temp_varin = abdata['rho_bar_ab']
                    if coarsen == 1:
                        temp_varin = coarsen_fx(temp_varin,dx)
                    temp_filt = np.where(cond,temp_varin,np.nan)
                    temp_filt = np.where(cond2,temp_filt,np.nan)
                nz,ny,nx = np.shape(temp_filt)
                if g == 3:
                    nn = 80
                if g == 2:
                    nn = 20
                if g == 1:
                    nn = 5
                temp_filt[:,0:nn,:] = np.nan
                temp_filt[:,:,0:nn] = np.nan
                temp_filt[:,ny-nn:ny,:] = np.nan
                temp_filt[:,:,nx-nn:nx] = np.nan
                
                w_filt_r = np.ravel(temp_filt)
                w_filt_r = w_filt_r[~np.isnan(w_filt_r)]
                if f == 0:
                   vars_out['AB'] = w_filt_r/rho_bar
                   vars_out['AB2'] = w_filt_r
                   vars_out['rho_bar'] = rho_bar
                else:
                   vars_out['AB'] = np.concatenate((vars_out['AB'],w_filt_r/rho_bar))
                   vars_out['AB2'] = np.concatenate((vars_out['AB2'],w_filt_r))
                   vars_out['rho_bar'] = np.concatenate((vars_out['rho_bar'],rho_bar))
                del(temp_filt,w_filt_r,rho_bar)

                wtdata.close()
                wdata.close()
                abdata.close()

                # Back out dpb/dz, inertial acceleration, and closure dw/dt
                vars_out['DPB_DZ'] = vars_out['AB']-vars_out['B_TH']-vars_out['B_CL']
                vars_out['AI'] = vars_out['VPPG']-vars_out['DPB_DZ']
                vars_out['AI2'] = vars_out['DW']-vars_out['AB']
                vars_out['DW2'] = vars_out['AI']+vars_out['AB']+vars_out['WP_ADVDIF']
                vars_out['AB2'] = vars_out['AB2']/vars_out['DN0']
                vars_out['AI3'] = vars_out['DW']-vars_out['AB2']
        
        with open(savepath+cn+'_'+str(g)+endsave+'.p', 'wb') as handle:
            pickle.dump([vars_out,wfiles,wtfiles,abfiles],handle, protocol=pickle.HIGHEST_PROTOCOL)

        del(vars_out)
    return

if __name__ == '__main__':

    pool = Pool(processes=4)
    pool.map(grab_grid_points,cns)
