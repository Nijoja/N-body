import numpy as np
from quadtree import QuadTree

def _bounds(p):
    mn,mx=p.min(0),p.max(0); s=max(mx[0]-mn[0],mx[1]-mn[1]); s=1.0 if s==0 else float(s); pad=0.1*s+1.0; size=s+2.0*pad; c=(mn+mx)/2.0
    return (float(c[0]-size/2.0),float(c[1]-size/2.0),float(size),float(size))
def _build_tree(pos,mass,rad,cap=4,boundary=None):
    boundary=_bounds(pos) if boundary is None else boundary
    while True:
        qt=QuadTree(boundary,cap,pos_ref=pos,rad_ref=rad); ok=True
        for i in range(len(pos)):
            if not qt.insert(i,pos,mass): ok=False; break
        if ok: return qt
        boundary=_bounds(pos)
def _acc_bh_iter(pos,mass,G,theta,tree,soft2):
    n=len(pos); a=np.zeros((n,2),dtype=np.float64); th=float(theta); GG=float(G); soft2=float(soft2); posA=pos; massA=mass
    for i in range(n):
        bx,by=float(posA[i,0]),float(posA[i,1]); ax=ay=0.0; st=[tree]
        while st:
            node=st.pop(); tm=node.total_mass
            if tm==0.0: continue
            cmx,cmy=node.center_of_mass; dx=cmx-bx; dy=cmy-by; dist2=dx*dx+dy*dy+soft2; dist=dist2**0.5; w=node.boundary[2]
            if node.divided:
                if w/dist < th: invr3=1.0/(dist2*dist); s=GG*tm*invr3; ax+=s*dx; ay+=s*dy
                else: st.append(node.nw); st.append(node.ne); st.append(node.sw); st.append(node.se)
            else:
                for j in node.idxs:
                    if j==i: continue
                    rx=float(posA[j,0])-bx; ry=float(posA[j,1])-by; d2=rx*rx+ry*ry+soft2; d=d2**0.5; invr3=1.0/(d2*d); s=GG*float(massA[j])*invr3; ax+=s*rx; ay+=s*ry
        a[i,0]=ax; a[i,1]=ay
    return a
class Leapfrog:
    __slots__=('G','theta','cap','soft2','pos','vel','mass','rad','acc','tree','boundary','bounds_every','bounds_mode','_step')
    def __init__(self,G,theta,cap=4,soft=1e-9,bounds_every=10,bounds_mode='periodic'):
        self.G=float(G); self.theta=float(theta); self.cap=int(cap); self.soft2=float(soft)*float(soft)
        self.pos=self.vel=self.mass=self.rad=self.acc=self.tree=None; self.boundary=None; self.bounds_every=int(bounds_every); self.bounds_mode=str(bounds_mode); self._step=0
    def _maybe_bounds(self):
        if self.pos is None: return
        if self.boundary is None: self.boundary=_bounds(self.pos); return
        if self.bounds_mode=='fixed': return
        if self.bounds_every>0 and (self._step%self.bounds_every==0): self.boundary=_bounds(self.pos)
    def reset(self,bodies):
        self.pos=np.asarray([b.position for b in bodies],dtype=np.float64); self.vel=np.asarray([b.velocity for b in bodies],dtype=np.float64)
        self.mass=np.asarray([b.mass for b in bodies],dtype=np.float64); self.rad=np.asarray([b.radius for b in bodies],dtype=np.float64)
        self._step=0; self.boundary=_bounds(self.pos)
        self.tree=_build_tree(self.pos,self.mass,self.rad,self.cap,self.boundary); self.acc=_acc_bh_iter(self.pos,self.mass,self.G,self.theta,self.tree,self.soft2)
        return self.acc,self.tree
    def step(self,dt):
        if self.acc is None or self.tree is None: self.reset_from_arrays(self.pos,self.vel,self.mass,self.rad)
        dt=float(dt); self.vel+=0.5*dt*self.acc; self.pos+=dt*self.vel; self._step+=1; self._maybe_bounds()
        self.tree=_build_tree(self.pos,self.mass,self.rad,self.cap,self.boundary)
        a2=_acc_bh_iter(self.pos,self.mass,self.G,self.theta,self.tree,self.soft2); self.vel+=0.5*dt*a2; self.acc=a2
        return a2,self.tree
    def reset_from_arrays(self,pos,vel,mass,rad=None):
        self.pos=np.asarray(pos,dtype=np.float64); self.vel=np.asarray(vel,dtype=np.float64); self.mass=np.asarray(mass,dtype=np.float64)
        self.rad=self.rad if rad is None else np.asarray(rad,dtype=np.float64)
        self._step=0; self.boundary=_bounds(self.pos)
        self.tree=_build_tree(self.pos,self.mass,self.rad,self.cap,self.boundary); self.acc=_acc_bh_iter(self.pos,self.mass,self.G,self.theta,self.tree,self.soft2)
        return self.acc,self.tree
    def sync(self,bodies):
        for i,b in enumerate(bodies): b.position=self.pos[i]; b.velocity=self.vel[i]; b.radius=float(self.rad[i])