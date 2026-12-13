#!/usr/bin/env python3
"""Fifth probe: the firmware's fast 3 x 3 routine (8 in, 8 out). One impulse in one input channel; every returned value names
the weight used. Prints, for the raw returned buffer, where each weight (ky,kx,c_in,c_out) landed, read both as [y][channel][x] and [y][x][channel]."""
import struct,subprocess,collections
def wr(p,v): open(p,"wb").write(struct.pack("<%df"%len(v),*v))
def rd(p): b=open(p,"rb").read(); return list(struct.unpack("<%df"%(len(b)//4),b))
W=H=24; K=3; ci=8; co=8; n=K*K*ci*co; y0,x0=12,12
w=[(i+1)/64.0 for i in range(n)]; dec=lambda i:(i//(K*ci*co)-1,(i//(ci*co))%K-1,(i//co)%ci,i%co)
for c in (0,1,5):
    x=[0.0]*(W*H*ci); x[(y0*W+x0)*ci+c]=1.0; wr("in.f32",x); wr("w.f32",w)
    r=subprocess.run(["sudo","-n","./movidius-rust","glint","-i","in.f32","--width",str(W),"--height",str(H),"-k",str(K),"-o","out.f32","--selftest","--c-in",str(ci),"--c-out",str(co),"--weights","w.f32"],capture_output=True,text=True,timeout=120)
    if r.returncode!=0: print("impulse in channel",c,"FAILED"); continue
    s=rd("out.f32"); raw=[0.0]*len(s)
    for y in range(H):
        for k in range(co):
            for xx in range(W): raw[(y*co+k)*W+xx]=s[(y*W+xx)*co+k]
    nz=[(i,round(v*64)-1) for i,v in enumerate(raw) if abs(v)>1e-4]
    print("impulse in input channel %d: %d non-zero values (expect %d); all name a real weight: %s"%(c,len(nz),K*K*co,all(0<=j<n for _,j in nz)))
    cin=collections.Counter(dec(j)[2] for _,j in nz if 0<=j<n); print("   weights' c_in seen:",dict(cin))
    print("   raw offset in its row -> weight (ky,kx,c_in,c_out); rows are dy from the impulse")
    rows=collections.defaultdict(list)
    for i,j in nz: rows[i//(W*co)-y0].append((i%(W*co),dec(j) if 0<=j<n else j))
    for dy in sorted(rows):
        r_=sorted(rows[dy]); print("   dy %+d: %d values; first 10:"%(dy,len(r_)),[(o,t) for o,t in r_[:10]])
    # fit both readings
    for name,f in (("[y][channel][x]",lambda o:(o//W,o%W)),("[y][x][channel]",lambda o:(o%co,o//co))):
        good=0
        for i,j in nz:
            if not 0<=j<n: continue
            ky,kx,cc,oo=dec(j); ch,xx=f(i%(W*co)); dy=i//(W*co)-y0
            if cc==c and ch==oo and dy==-ky and xx-x0==-kx: good+=1
        print("   read as %s with our tap rule: %d of %d agree"%(name,good,len(nz)))
