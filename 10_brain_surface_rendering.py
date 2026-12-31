"""Render the network masks for the forest plot from fsaverage."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import image
from config import PRE, S, NETWORK_ORDER as NET

import nibabel.freesurfer as fs
import pyvista as pv
template=Path(os.getenv("FSAVERAGE_DIR",Path.home()/"mne_data/MNE-fsaverage-data/fsaverage"))

def surface(side):
    points,faces=fs.read_geometry(template/f"surf/{side}.inflated")
    index,_,names=fs.read_annot(template/f"label/{side}.Schaefer2018_100Parcels_7Networks_order.annot")
    names=[n.decode() for n in names]
    regions=np.full(len(index),"",dtype="U16")
    for i,name in enumerate(names):
        if name.startswith("7Networks_"):
            regions[index==i]=name.split("_")[2]
    assert set(NET)<=set(regions)
    sulc=fs.read_morph_data(template/f"surf/{side}.sulc")
    gray=np.where(sulc>0,202,232).astype("uint8")
    mesh=pv.PolyData(points,np.column_stack([np.full(len(faces),3),faces]))
    return mesh,regions,gray


def render(side,network):
    mesh,regions,gray=meshes[side]
    rgb=np.repeat(gray[:,None],3,axis=1)
    rgb[regions==network]=32
    plot=pv.Plotter(off_screen=True,window_size=(800,560))
    plot.set_background("white")
    plot.add_mesh(mesh,scalars=rgb,rgb=True,smooth_shading=True,ambient=.46,diffuse=.54)
    plot.enable_parallel_projection()
    center=np.array(mesh.center)
    views=[]
    for sign in ([-1,1] if side=="lh" else [1,-1]):
        plot.camera_position=[center+[sign*500,0,0],center,[0,0,1]]
        plot.camera.parallel_scale=max(np.ptp(mesh.points[:,2])/2,np.ptp(mesh.points[:,1])*.35)*1.03
        plot.render()
        views.append(plot.screenshot(return_img=True).copy())
    plot.close()
    return views




if __name__=="__main__":
    meshes={side:surface(side) for side in ("lh","rh")}
    for network in pd.read_csv(S/"highlighted.csv").network.unique():
        views=render("lh",network)+render("rh",network)[::-1]
        image.imsave(PRE/(network+".png"),np.hstack(views)[:,:,0],cmap="gray",vmin=0,vmax=255)
