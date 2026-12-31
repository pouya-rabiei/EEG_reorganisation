"""Pass the study root (T_NT directory) and optionally the fsaverage folder."""
from pre_panels import *
import nibabel.freesurfer as fs
import pyvista as pv

template = Path(sys.argv[2]) if len(sys.argv)>2 else Path.home()/"mne_data/MNE-fsaverage-data/fsaverage"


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


def render(side,values):
    mesh,regions,gray=meshes[side]
    rgb=np.repeat(gray[:,None],3,axis=1)
    for net,value in values.items():
        rgb[regions==net]=32 if value is None else np.array(plt.cm.turbo((value+.8)/1.6)[:3])*255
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


def brains():
    fig,axes=plt.subplots(2,4,figsize=(13,7))
    fig.subplots_adjust(left=.01,right=.99,top=.93,bottom=.14,wspace=.03,hspace=.25)
    for i,(c,label) in enumerate(CON.items()):
        fig.text(.012,.966-i*.44,label+" · Within-network efficiency",size=13)
        for ax,b in zip(axes[i],BANDS):
            vals=hits[(hits.measure==c)&(hits.band==b)].set_index("network").g.to_dict()
            left,right=render("lh",vals),render("rh",vals)
            ax.imshow(np.vstack([np.hstack(pair) for pair in zip(left,right)]))
            ax.axis("off")
            ax.set_title(b)
    scale(fig,.085).set_label("Hedges’ g (T − NT)     ·     BF$_{10}$ ≥ 3")
    save(fig,"topology/brain_efficiency")
    nets=hits.network.unique()
    fig,axes=plt.subplots(len(nets),1,figsize=(6,1.15*len(nets)),squeeze=False)
    for ax,net in zip(axes[:,0],nets):
        ax.imshow(np.hstack(render("lh",{net:None})+render("rh",{net:None})[::-1]))
        ax.text(-.03,.5,net,transform=ax.transAxes,ha="right",va="center",weight="bold")
        ax.axis("off")
    save(fig,"topology/network_locations")


if __name__=="__main__":
    meshes={side:surface(side) for side in ["lh","rh"]}
    brains()
