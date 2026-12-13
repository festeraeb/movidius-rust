#!/usr/bin/env python3
"""Find how the NCS1 firmware reads a hand-built convolution: input layout, output layout, tap order.
Runs ./movidius-rust glint with chosen inputs and weights (each run: load, one tensor, reset, boot) and decodes the result.
Weights are (i+1)/64 for our index i, so every value the stick returns names the weight it used (exact in half precision)."""
import struct,subprocess,sys,re,itertools
def wr(p,v): open(p,"wb").write(struct.pack("<%df"%len(v),*v))
def rd(p): b=open(p,"rb").read(); return list(struct.unpack("<%df"%(len(b)//4),b))
def run(tag,W,H,K,ci,co,x,w):
    wr("in.f32",x); wr("w.f32",w)
    r=subprocess.run(["./movidius-rust","glint","-i","in.f32","--width",str(W),"--height",str(H),"-k",str(K),"-o","out.f32","--selftest","--c-in",str(ci),"--c-out",str(co),"--weights","w.f32"],capture_output=True,text=True,timeout=120)
    txt=(r.stdout+r.stderr)
    m=re.search(r"max abs difference: ([0-9.]+) inside, ([0-9.]+) with",txt)
    print("== %s: W %d H %d K %d c_in %d c_out %d | exit %d | CPU-vs-stick max difference inside %s, all %s"%(tag,W,H,K,ci,co,r.returncode,m.group(1) if m else "?",m.group(2) if m else "?"),flush=True)
    if r.returncode!=0: print(txt[-600:]); return None
    return rd("out.f32")   # the tool has re-ordered what came back, assuming [y][channel][x], into [y][x][channel]
# P1: K = 1, identity, a ramp in: where does each input value come out?
W,H,ci,co=5,3,2,2
x=[float(i+1) for i in range(W*H*ci)]; w=[1.0,0.0,0.0,1.0]
o=run("P1 identity",W,H,1,ci,co,x,w)
if o:
    ok=sum(abs(a-b)<1e-3 for a,b in zip(o,x)); print("   values in place: %d of %d"%(ok,len(x)))
    if ok!=len(x):
        pos={round(v):i for i,v in enumerate(x)}
        for i,v in enumerate(o[:W*H*co]):
            j=pos.get(round(v)); 
            if j is not None and j!=i and i<24: print("   out[y %d x %d c %d] holds in[y %d x %d c %d]"%(i//(W*co),(i//co)%W,i%co,j//(W*ci),(j//ci)%W,j%ci))
# P2: K = 1, c_in 2, c_out 3, unique weights, one-hot channel inputs: which weight joins which channels?
W,H,ci,co=5,3,2,3
w=[(i+1)/64 for i in range(ci*co)]
for c in range(ci):
    x=[0.0]*(W*H*ci)
    for p in range(W*H): x[p*ci+c]=1.0
    o=run("P2 channel %d on"%c,W,H,1,ci,co,x,w)
    if o:
        got=[round(o[(1*W+2)*co+k]*64)-1 for k in range(co)]
        print("   our order says out channels use weights",[c*co+k for k in range(co)],"| stick used",got,"(index = c_in*%d + c_out)"%co)
# P3: K = 3, one channel, one impulse: spatial order
W,H,K=7,5,3; y0,x0=2,3
w=[(i+1)/64 for i in range(K*K)]; x=[0.0]*(W*H); x[y0*W+x0]=1.0
o=run("P3 impulse, K 3",W,H,K,1,1,x,w)
if o:
    print("   output around the impulse (weight index used, -1 = nothing); rows y = %d..%d, columns x = %d..%d"%(y0-1,y0+1,x0-1,x0+1))
    for y in range(y0-1,y0+2): print("    ",[round(o[y*W+xx]*64)-1 for xx in range(x0-1,x0+2)])
    print("   our CPU rule would give rows",[[ (2-(y-(y0-1)))*K+(2-(xx-(x0-1))) for xx in range(x0-1,x0+2)] for y in range(y0-1,y0+2)])
    nz=[(i//W,i%W,round(v*64)-1) for i,v in enumerate(o) if abs(v)>1e-4]; print("   every non-zero output (y, x, weight index):",nz)
# P4: K = 3, c_in 2, c_out 3, impulse in each input channel
W,H,K,ci,co=7,5,3,2,3
w=[(i+1)/64 for i in range(K*K*ci*co)]
for c in range(ci):
    x=[0.0]*(W*H*ci); x[(y0*W+x0)*ci+c]=1.0
    o=run("P4 impulse in channel %d"%c,W,H,K,ci,co,x,w)
    if o:
        for k in range(co):
            print("   out channel %d:"%k,[[round(o[(y*W+xx)*co+k]*64)-1 for xx in range(x0-1,x0+2)] for y in range(y0-1,y0+2)])
        print("   our rule, out channel 0:",[[((2-(y-(y0-1)))*K+(2-(xx-(x0-1))))*ci*co+c*co for xx in range(x0-1,x0+2)] for y in range(y0-1,y0+2)])
