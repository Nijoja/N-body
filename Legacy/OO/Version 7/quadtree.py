import numpy as np
class QuadTree:
    __slots__=('boundary','capacity','idxs','divided','total_mass','comx','comy','nw','ne','sw','se','pos_ref','rad_ref')
    def __init__(self,boundary,capacity,pos_ref=None,rad_ref=None):
        self.boundary=boundary; self.capacity=int(capacity); self.idxs=[]; self.divided=False; self.total_mass=0.0; self.comx=0.0; self.comy=0.0
        self.nw=self.ne=self.sw=self.se=None; self.pos_ref=pos_ref; self.rad_ref=rad_ref
    @property
    def center_of_mass(self): return (self.comx,self.comy)
    def contains_idx(self,i,pos=None):
        pos=self.pos_ref if pos is None else pos; x,y,w,h=self.boundary; px,py=float(pos[i,0]),float(pos[i,1]); return x<=px<x+w and y<=py<y+h
    def subdivide_with_data(self,pos,mass):
        x,y,w,h=self.boundary; hw,hh=w/2.0,h/2.0; pr,rr=self.pos_ref,self.rad_ref
        self.nw=QuadTree((x,y,hw,hh),self.capacity,pr,rr); self.ne=QuadTree((x+hw,y,hw,hh),self.capacity,pr,rr)
        self.sw=QuadTree((x,y+hh,hw,hh),self.capacity,pr,rr); self.se=QuadTree((x+hw,y+hh,hw,hh),self.capacity,pr,rr); self.divided=True
        old=self.idxs; self.idxs=[]
        for i in old:
            if not (self.nw.insert(i,pos,mass) or self.ne.insert(i,pos,mass) or self.sw.insert(i,pos,mass) or self.se.insert(i,pos,mass)): self.idxs.append(i)
    def insert(self,i,pos,mass):
        if self.pos_ref is None: self.pos_ref=pos
        if not self.contains_idx(i,pos): return False
        m=float(mass[i]); px,py=float(pos[i,0]),float(pos[i,1]); tm=self.total_mass; ntm=tm+m
        if ntm>0.0: inv=1.0/ntm; self.comx=(self.comx*tm+px*m)*inv; self.comy=(self.comy*tm+py*m)*inv
        self.total_mass=ntm
        if (not self.divided) and len(self.idxs)<self.capacity: self.idxs.append(i); return True
        if not self.divided: self.subdivide_with_data(pos,mass)
        return (self.nw.insert(i,pos,mass) or self.ne.insert(i,pos,mass) or self.sw.insert(i,pos,mass) or self.se.insert(i,pos,mass))
    def intersects(self,r):
        x,y,w,h=self.boundary; rx,ry,rw,rh=r; return not (rx>x+w or rx+rw<x or ry>y+h or ry+rh<y)
    def query(self,r):
        if not self.intersects(r): return []
        pos=self.pos_ref; rx,ry,rw,rh=r; out=[]
        for i in self.idxs:
            px,py=float(pos[i,0]),float(pos[i,1])
            if rx<=px<rx+rw and ry<=py<ry+rh: out.append(i)
        if self.divided: out.extend(self.nw.query(r)); out.extend(self.ne.query(r)); out.extend(self.sw.query(r)); out.extend(self.se.query(r))
        return out
    def draw(self,screen,camera_offset,zoom):
        import pygame
        x,y,w,h=self.boundary; tl=((np.array([x,y])-camera_offset)*zoom).astype(int); sz=(np.array([w,h])*zoom).astype(int)
        pygame.draw.rect(screen,(5,5,5),(*tl,*sz),1)
        if self.divided: self.nw.draw(screen,camera_offset,zoom); self.ne.draw(screen,camera_offset,zoom); self.sw.draw(screen,camera_offset,zoom); self.se.draw(screen,camera_offset,zoom)
    def clear(self):
        self.idxs=[]; self.total_mass=0.0; self.comx=0.0; self.comy=0.0
        if self.divided:
            self.nw.clear(); self.ne.clear(); self.sw.clear(); self.se.clear(); self.nw=self.ne=self.sw=self.se=None; self.divided=False