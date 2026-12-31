#!/usr/bin/env python3
"""Second probe: K x K taps. One impulse per input channel, weights (i+1)/64 so each returned value names its weight.
The tool re-orders what the stick returns assuming [y][channel][x]; this script undoes that to get the raw order back."""
import struct,subprocess,re,sys
def wr(p,v): open(p,"wb").write(struct.pack("<%df"%len(v),*v))
def rd(p): b=open(p,"rb").read(); return list(struct.unpack("<%df"%(len(b)//4),b))
def run(tag,W,H,K,ci,co,x,w):
    wr("in.f32",x); wr("w.f32",w)
    r=subprocess.run(["sudo","-n","./movidius-rust","glint","-i","in.f32","--width",str(W),"--height",str(H),"-k",str(K),"-o","out.f32","--selftest","--c-in",str(ci),"--c-out",str(co),"--weights","w.f32"],capture_output=True,text=True,timeout=120)
    txt=r.stdout+r.stderr; m=re.search(r"device ([0-9.]+) ms",txt)
    print("== %s: W %d H %d K %d c_in %d c_out %d | exit %d | device %s ms"%(tag,W,H,K,ci,co,r.returncode,m.group(1) if m else "?"),flush=True)
    if r.returncode!=0: print("   ",[l for l in txt.splitlines() if "Error" in l or "Caused" in l or "No such" in l][:3]); return None
    s=rd("out.f32"); raw=[0.0]*len(s)
    for y in range(H):
        for c in range(co):
            for xx in range(W): raw[(y*co+c)*W+xx]=s[(y*W+xx)*co+c]
    return raw
def probe(K,ci,co,W=24,H=24):
    y0,x0=H//2,W//2; pad=K//2; n=K*K*ci*co
    w=[(i+1)/64 for i in range(n)]
    for c in range(ci):
        x=[0.0]*(W*H*ci); x[(y0*W+x0)*ci+c]=1.0
        raw=run("K %d impulse in channel %d"%(K,c),W,H,K,ci,co,x,w)
        if raw is None: return
        # hypothesis A: raw is [y][x][channel] (interleaved, as for K = 1)
        nz=[(i//(W*co),(i//co)%W,i%co,round(v*64)-1) for i,v in enumerate(raw) if abs(v)>1e-4]
        dec=lambda i:(i//(K*ci*co),(i//(ci*co))%K,(i//co)%ci,i%co)      # our index -> (ky,kx,c_in,c_out)
        good=0; bad=[]
        for (y,xx,o,i) in nz:
            ky,kx,cc,oo=dec(i) if 0<=i<n else (-1,-1,-1,-1)
            # our CPU rule: out[y][x] uses tap (ky,kx) with y = y0-(ky-pad), x = x0-(kx-pad)
            if (y,xx,o)==(y0-(ky-pad),x0-(kx-pad),oo) and cc==c: good+=1
            else: bad.append(((y-y0,xx-x0,o),(ky-pad,kx-pad,cc,oo)))
        print("   non-zero outputs %d (expect %d); agree with our rule read as [y][x][channel]: %d"%(len(nz),K*K*co,good))
        if bad:
            print("   first disagreements (output offset dy,dx,channel) <- weight that the stick used (ky-pad,kx-pad,c_in,c_out):")
            for b in bad[:10]: print("     ",b)
            # try the mirror: y = y0+(ky-pad), x = x0+(kx-pad)
            g2=sum(1 for (y,xx,o,i) in nz if 0<=i<n and (y,xx,o)==(y0+(dec(i)[0]-pad),x0+(dec(i)[1]-pad),dec(i)[3]) and dec(i)[2]==c)
            g3=sum(1 for (y,xx,o,i) in nz if 0<=i<n and (y,xx,o)==(y0-(dec(i)[1]-pad),x0-(dec(i)[0]-pad),dec(i)[3]) and dec(i)[2]==c)
            print("   agree if the kernel is flipped both ways: %d; if ky and kx are swapped: %d"%(g2,g3))
for K,ci,co in ((5,4,6),(3,4,6),(7,4,6)): probe(K,ci,co)
