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

def get_file_list(wfilepath,wtfilepath,cn,g):
    wfiles = sorted(glob.glob(wfilepath+'a-A*g'+str(int(g))+'.h5'))
    
    
    id_short = cn.find('-V1')
    cn_short = cn[0:id_short]
    
    abfiles = []
    wtfiles = []
    for i in np.arange(0,len(wfiles)):    
        datestr = os.path.basename(wfiles[i])[4:21]
        if g == 3:
            wtfiles.append(wtfilepath+cn_short+'-WT-dommeanT0_dz50_dis25_lt1000_hydcl3-'+datestr+'-g'+str(int(g))+'.nc') 
        else:
            wtfiles.append(wtfilepath+cn_short+'-WT-G'+str(int(g))+'dommeanT0_dz50_dis25_lt1000_hydcl3-'+datestr+'-g'+str(int(g))+'.nc')
        abfiles.append(wtfilepath+cn_short+'-AB-CGDBC_1E-04cl3-'+datestr+'-g'+str(int(g))+'.nc')
    return wfiles,wtfiles,abfiles

hfile = '/monsoon/MODEL/LES_MODEL_DATA/V1/PHI1.1-R-V1/G3/out_30s/a-A-2019-09-10-113000-head.txt'
afile = '/monsoon/MODEL/LES_MODEL_DATA/V1/PHI1.1-R-V1/G3/out_30s/a-A-2019-09-10-113000-g3.h5'
zmn, ztn, nx_out, ny_out, dxy, npa  = read_head(hfile,afile)

#Get RAMS DZ
cn = 'WPO1.1-R-V1'
w_thr = 5
wfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/G3/out_30s/'
wtfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/W_Terms/'
abfilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/'+cn+'/W_Terms/'

wfiles = OrderedDict()
wtfiles= OrderedDict()
abfiles= OrderedDict()

g = 1
f = 1
idx0 = 1
idx1 = 10
idy0 = 1
idy1 = 10

wfiles[g],wtfiles[g],abfiles[g] = get_file_list(wfilepath,wtfilepath,cn,g)
wdata = xr.open_dataset(wfiles[g][f], engine="h5netcdf")
topt = wdata['TOPT'][idy0:idy1,idx0:idx1].values[:] # Read topography from RAMS
Zedge = np.tile(zmn[:, np.newaxis, np.newaxis], (1, np.shape(topt)[0], np.shape(topt)[1]))
ztop = np.max(Zedge)
Zedge_now = np.zeros(np.shape(Zedge))
for i in np.arange(0,np.shape(topt)[0]):
    for j in np.arange(0,np.shape(topt)[1]):
        rtgt = 1. - (topt[i,j] / ztop) # terrain following coordinate adjustment and flat model top
        Zedge_now[:,i,j] = Zedge[:,i,j]*rtgt + topt[i,j] # Adding topography to the calculation
#del(Zedge)
dZ_edge_now = np.diff(Zedge_now,axis=0)
dZ_edge_now = np.insert(dZ_edge_now,np.shape(dZ_edge_now)[0],dZ_edge_now[np.shape(dZ_edge_now)[0]-1,:,:],axis=0)

# GET WRF DZs
wrffilepath = '/monsoon/MODEL/LES_MODEL_DATA/V1/WPO1.1-WM-V1/G3/wrfout_d03_2018-08-28_05_45_00'
wrfdata = xr.open_dataset(wrffilepath, engine="netcdf4")
wrfz_1d = (wrfdata['PHB'][0,:,1800,1800]+wrfdata['PH'][0,:,1800,1800])/9.81
wrfdata.close()

# 1D vertical grids for the three models
z1ds = OrderedDict()
z1ds['R'] = Zedge[:,0,0]
z1ds['WM'] = wrfz_1d
z1ds['WT'] = wrfz_1d

############ Get Pre-processed Data #####################
w_thr = 5
savepath = '/tempest/pmarin/monsoon/W_Terms/Stats_wgt'+str(w_thr)+'_cthrp1/'
# INCUS LES CASES
cns = ['WPO1.1','PHI1.1','SIO1.1','PHI2.1','USA1.1','MED1.1','USA2.1','EAO1.1','MIL1.1','MIL1.2']

grids = np.array([1,2,3])
models = ['R','WM','WT']

data_in = OrderedDict()
wfiles = OrderedDict()
wtfiles = OrderedDict()
abfiles = OrderedDict()
for m in models:
    for g in grids:
        for cn in cns:
            if 'W' in m:
                with open(savepath+cn+'-'+m+'-V1_'+str(g)+'_dyn.p', 'rb') as handle:
                    data_in[m,cn,g],wfiles[m,cn,g],wtfiles[m,cn,g] = pickle.load(handle)
            else:
                with open(savepath+cn+'-'+m+'-V1_'+str(g)+'_dyn_9Df.p', 'rb') as handle:
                    data_in[m,cn,g],wfiles[m,cn,g],wtfiles[m,cn,g],abfiles[m,cn,g] = pickle.load(handle)

# Specify W bins
bins1 = np.arange(5,51,2)
mids1 = (bins1[1:]+bins1[:-1])/2
cnt_adj = np.array([1600*1600,400*400,100*100]) # area adjustments for grid size differences
pctiles = [50,95] # percentiles for analysis

bins2 = np.arange(0,20001,500) # Vertical bins
mids2 = (bins2[1:]+bins2[:-1])/2

num_rand_samp = 50
rndm_seeds = np.arange(0,100,2)
rand_samp_size = [0,100,1600,25600]

# Make and Plot Histograams of w for all three modeling platforms
cnt_arr = np.zeros((num_rand_samp,3, len(grids)))
avg_arr = np.zeros((num_rand_samp,3, len(grids)))
med_arr = np.zeros((num_rand_samp,3, len(grids)))
p95_arr = np.zeros((num_rand_samp,3, len(grids)))
p75_arr = np.zeros((num_rand_samp,3, len(grids)))
w_arr = np.zeros((num_rand_samp,3, len(grids),len(pctiles)))
wpct_arr = np.zeros((num_rand_samp,3, len(grids),len(pctiles)))

cnt_arr_cn = np.zeros((num_rand_samp,3, len(cns), len(grids), len(mids2)))
cnt_arr_cn_prof = np.zeros((num_rand_samp,3, len(cns), len(grids), len(mids2)))

cnt_arr_cn_tot = np.zeros((num_rand_samp,3, len(cns), len(grids),len(pctiles)))
avg_arr_cn = np.zeros((num_rand_samp,3, len(cns), len(grids),len(pctiles)))
wpct_arr_cn = np.zeros((num_rand_samp,3, len(cns), len(grids),len(pctiles)))
var1 = OrderedDict()
var2 = OrderedDict()

varins = ['WP']

ttl_lbls=['(a) ','(b) ','(c) ']
ylabel = 'Relative Frequency'

mcs = OrderedDict() # model colors
mcs['R'] = 'orange'
mcs['WT'] = 'mediumorchid'
mcs['WM'] = 'green'

mls = OrderedDict() # Line styles
mls[0] = ':'
mls[1] = '--'
mls[2] = '-'

modelnames=OrderedDict() # Model names
modelnames['R'] = 'RAMS'
modelnames['WT'] = 'WRFT'
modelnames['WM'] = 'WRFM'

lblnames = OrderedDict() # Grid spacing names
lblnames[1] = 'G1600m'
lblnames[2] = 'G400m'
lblnames[3] = 'G100m'

pctiles = [50]
plt.rcParams['font.size'] = 18
fs_leg = 11
lw = 4
ylims = [0.00001,3]
cntp = 0
for pctile in pctiles:
    print(cntp)
    cntm = 0
    fig,ax = plt.subplots(1,3,figsize=[18,5])
    for m in models:
        print(m)
        for varin in varins:
            print(varin)
            #    varin = 'DW2'
            vn1 = 'WP'
            vn2 = 'Z_3D'
            cntg = 0
            for g in grids:
                print(g)
                for r in np.arange(0,num_rand_samp):
                    for c in np.arange(0,len(cns)):
                        cn = cns[c]; #print(cn)
                        var1_temp = data_in[m, cn, g][vn1]
                        var2_temp = data_in[m, cn, g][vn2]                    

                        for j in np.arange(0,len(mids2)):

                            var1_temp_j = var1_temp[(var2_temp >= bins2[j]) & (var2_temp < bins2[j+1])]       
                            var2_temp_j = var2_temp[(var2_temp >= bins2[j]) & (var2_temp < bins2[j+1])]       

                            arr_size = np.size(var1_temp_j)
                            random_sample_size = np.min([arr_size,rand_samp_size[g]])                            
#                            rand_ind = np.random.choice(arr_size,random_sample_size,replace=False)

                            rng = np.random.default_rng(seed=rndm_seeds[r])
                            rand_ind = rng.choice(arr_size,random_sample_size,replace=False)

                            
                            if (r == 0) and (c == 0) and (j == 0):
                                var1[g] = var1_temp_j[rand_ind]
                                var2[g] = var2_temp_j[rand_ind]
                            else:                       
                                var1[g] = np.hstack((var1[g],var1_temp_j[rand_ind]))
                                var2[g] = np.hstack((var2[g],var2_temp_j[rand_ind]))

                            cnt_arr_cn_prof[r,cntm,c,g-1,j] = np.shape(var1_temp_j)[0]
                            cnt_arr_cn[r,cntm,c,g-1,j] = np.shape(var1_temp_j[rand_ind])[0]

                        wpct_arr_cn[r,cntm,c,cntg,cntp] = np.nanpercentile(var1_temp,pctile)       
                        avg_arr_cn[r,cntm,c,cntg,cntp] = np.nanmean(var1_temp)      
                        cnt_arr_cn_tot[r,cntm,c,cntg,cntp] = len(var1_temp)

                    avg_arr[r,cntm,g-1] = np.nanmean(var1[g])       
                    cnt_arr[r,cntm,g-1] = len(var1[g])*cnt_adj[g-1]       
                    med_arr[r,cntm,g-1] = np.nanpercentile(var1[g],50)       
                    p75_arr[r,cntm,g-1] = np.nanpercentile(var1[g],75)       
                    p95_arr[r,cntm,g-1] = np.nanpercentile(var1[g],95)       

                    #cnt_arr[cntm,cntg,cntp,j] = len(v1_temp)*cnt_adj[cntg]
                    #avg_arr[cntm,cntg,cntp,j] = np.nanmean(v1_temp)
                    #med_arr[cntm,cntg,cntp,j] = np.nanmedian(v1_temp)
                    #w_arr[cntm,cntg,cntp,j] = np.nanmedian(v1_temp)
                    #wpct_arr[cntm,cntg,cntp,j] = np.nanpercentile(v1_temp,pctile)   

                    #avg_arr[cntg,:][cnt_arr[cntg,:] < minsize] = np.nan        
                    #med_arr[cntg,:][cnt_arr[cntg,:] < minsize] = np.nan        
                    #del(var1,var2)
                cntg = cntg + 1
            
            bins = np.arange(5,60.1,5)
            for g in np.arange(1,4):
                hist, bin_edges = np.histogram(var1[g],bins=bins)
                hist = np.insert(hist,0,0)
                ax[cntm].step(bin_edges,hist/np.sum(hist),ls=mls[g-1],c=mcs[models[cntm]],label=lblnames[g]+': '+f"{np.nanmean(avg_arr[:,cntm,g-1],axis=0):.1f}"+' | '+f"{np.nanmean(med_arr[:,cntm,g-1],axis=0):.1f}"+' | '+f"{np.nanmean(p95_arr[:,cntm,g-1],axis=0):.1f}")
                ax[cntm].set_yscale('log')
                ax[cntm].plot([np.nanmean(avg_arr[:,cntm,g-1],axis=0),np.nanmean(avg_arr[:,cntm,g-1],axis=0)],ylims,ls=mls[g-1],c='k',label='_no_legend_')
                ax[cntm].plot([np.nanmean(med_arr[:,cntm,g-1],axis=0),np.nanmean(med_arr[:,cntm,g-1],axis=0)],ylims,ls=mls[g-1],c='b',label='_no_legend_')
#                ax[cntm].plot([p75_arr[cntm,g-1],p75_arr[cntm,g-1]],ylims,ls=mls[g-1],c='r',label='_no_legend_')
                ax[cntm].plot([np.nanmean(p95_arr[:,cntm,g-1],axis=0),np.nanmean(p95_arr[:,cntm,g-1],axis=0)],ylims,ls=mls[g-1],c='r',label='_no_legend_')

                #                ax[cntm].plot([avg_arr[cntm,g-1],avg_arr[cntm,g-1]],ylims,ls=mls[g-1],c='k',label='G'+str(int(g))+' (Mean)')
#                ax[cntm].plot([med_arr[cntm,g-1],med_arr[cntm,g-1]],ylims,ls=mls[g-1],c='b',label='G'+str(int(g))+' (Median)')
                ax[cntm].set_xscale('log')
            ax[cntm].legend(fontsize = fs_leg)
            ax[cntm].set_title(ttl_lbls[cntm]+modelnames[models[cntm]])
            ax[cntm].set_ylim(ylims)
            ax[cntm].set_ylabel(ylabel)
            ax[cntm].set_xlabel('w (m s$^{-1}$)')
            tick_positions = np.array([5,6,7,8,9,10,20,30,40,50])
            tick_labels = ['5','','','','','10','20','30','40','50']
            ax[cntm].set_xticks(tick_positions,tick_labels)
            
        cntm = cntm + 1
    cntp = cntp + 1
    
plt.tight_layout()
plt.savefig("/home/pmarin/INCUS/Code/Grid_Spacing_Sensitivity/Analysis/Figure04.png", dpi=300, bbox_inches="tight")

import pickle
pick_data = {"avg": avg_arr, 
        "cnt": cnt_arr,
        "med": med_arr,
        "p75": p75_arr,
        "p95": p95_arr}
        
# Save the object to a file
with open("hist_data_fix_seeds_wo_replacement.p", "wb") as file:
    pickle.dump(pick_data, file)

# Define arrays
cnt_arr = np.zeros((3, len(grids)))
avg_arr = np.zeros((3, len(grids)))
med_arr = np.zeros((3, len(grids)))
p95_arr = np.zeros((3, len(grids)))
var1 = OrderedDict()
var2 = OrderedDict()

# Variable of interest (vertical velocity)
varins = ['WP']

# Defining plotting specifications
mcs = OrderedDict() # model colors
mcs['R'] = 'orange'
mcs['WT'] = 'mediumorchid'
mcs['WM'] = 'green'

mls = OrderedDict() # grid line sytles
mls[0] = ':'
mls[1] = '--'
mls[2] = '-'

modelnames=OrderedDict()
modelnames['R'] = 'RAMS'
modelnames['WT'] = 'WRFT'
modelnames['WM'] = 'WRFM'

ttl_lbls=['(a) ','(b) ','(c) ']
plt.rcParams['font.size'] = 18
fs_leg = 12
lw = 4
cntm = 0
fig,ax = plt.subplots(1,3,figsize=[18,5])
for m in models:
    print(m)
    for varin in varins:
        print(varin)
        #    varin = 'DW2'
        vn1 = 'WP'
        vn2 = 'Z_3D'
        cntg = 0
        for g in grids:
            print(g)
            for c in np.arange(0,len(cns)):
                cn = cns[c]; #print(cn)

                v1_cn = data_in[m, cn, g][vn1]
                v2_cn = data_in[m, cn, g][vn2]

                if c == 0:
                    var1[g] = data_in[m, cn, g][vn1]
                    var2[g] = data_in[m, cn, g][vn2]
                else:
                    var1[g] = np.hstack((var1[g],data_in[m, cn, g][vn1]))
                    var2[g] = np.hstack((var2[g],data_in[m, cn, g][vn2]))

            cntg = cntg + 1
        
        # Calculate 2D histogram for w and height       
        bins = np.arange(5,60.1,5)
        for g in np.arange(1,4):
            hist2d, x_edges, y_edges = np.histogram2d(var1[g],var2[g],bins=[bins,z1ds[m]])
            hist2d_vol = np.zeros(np.shape(hist2d))
            vol_per_w = np.zeros((3,np.shape(hist2d)[0]))
            # Convert grid points to volume
            for i in np.arange(0,np.shape(hist2d)[0]):
                hist2d_vol[i,:] = hist2d[i,:]*cnt_adj[g-1]*np.diff(z1ds[m])
            vol_per_w[g-1,:] = np.nansum(hist2d_vol,axis=1)                       
            print(m,g,vol_per_w[g-1,0]/np.sum(vol_per_w[g-1,:])*100)
            
            hist_plot = np.insert(vol_per_w[g-1,:],0,0)
#            ax[cntm].step(bins,hist_plot,ls=mls[g-1],c=mcs[models[cntm]],label=lblnames[g]+' (Total Volume > 5 m s$^{-1}$: '+f"{np.nansum(vol_per_w[g-1,:]):.2e}"+')')
            ax[cntm].step(bins,hist_plot,ls=mls[g-1],c=mcs[models[cntm]],label=lblnames[g]+' (Total Volume: '+f"{np.nansum(vol_per_w[g-1,:]):.2e}"+')')
            ax[cntm].set_yscale('log')
            ax[cntm].set_xscale('log')
            ax[cntm].legend(fontsize=fs_leg,framealpha=1, facecolor="white",loc=3)
            ax[cntm].set_title(ttl_lbls[cntm]+modelnames[models[cntm]])
            ax[cntm].set_ylim([1e8,2e14])
            ax[cntm].set_ylabel('Updraft Volume (m$^{3}$)')
            ax[cntm].set_xlabel('w (m s$^{-1}$)')
            tick_positions = np.array([5,6,7,8,9,10,20,30,40,50])
            tick_labels = ['5','','','','','10','20','30','40','50']
            ax[cntm].set_xticks(tick_positions,tick_labels)

    cntm = cntm + 1

plt.tight_layout()
plt.savefig("/home/pmarin/INCUS/Code/Grid_Spacing_Sensitivity/Analysis/Figure09.png", dpi=300, bbox_inches="tight")
