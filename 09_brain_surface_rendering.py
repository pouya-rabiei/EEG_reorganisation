"""Render standalone fsaverage views of the selected networks."""
import os
from pathlib import Path
import numpy as np
from plots.common import NET, OUT, selected, plt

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


def render(side,network,g):
    mesh,regions,gray=meshes[side]
    rgb=np.repeat(gray[:,None],3,axis=1)
    rgb[regions==network]=np.round(np.array(plt.cm.turbo((g+.8)/1.6)[:3])*255)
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
    folder = OUT / "Main" / "Fig4_surfaces"
    folder.mkdir(parents=True, exist_ok=True)
    for row in selected().itertuples():
        views = render("lh", row.network, row.g) + render("rh", row.network, row.g)[::-1]
        name = f"{row.measure}_{row.network}_{row.band}.png"
        plt.imsave(folder / name, np.hstack(views))
