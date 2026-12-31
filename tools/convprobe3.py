#!/usr/bin/env python3
"""Third probe, K = 3, 4 in, 6 out: do the other input channels add in when the last one is present, and with what weights?"""
import struct,subprocess,re,itertools
def wr(p,v): open(p,"wb").write(struct.pack("<%df"%len(v),*v))
def rd(p): b=open(p,"rb").read(); return list(struct.unpack("<%df"%(len(b)//4),b))
W=H=24; K=3; ci=4; co=6; pad=1; n=K*K*ci*co
def run(tag,x,w,ci=ci,co=co,K=K):
    wr("in.f32",x); wr("w.f32",w)
    r=subprocess.run(["sudo","-n","./movidius-rust","glint","-i","in.f32","--width",str(W),"--height",str(H),"-k",str(K),"-o","out.f32","--selftest","--c-in",str(ci),"--c-out",str(co),"--weights","w.f32"],capture_output=True,text=True,timeout=120)
    print("== %s | exit %d"%(tag,r.returncode),flush=True)
    if r.returncode!=0: print("   ",[l for l in (r.stdout+r.stderr).splitlines() if "Error" in l or "No such" in l][:2]); return None
    return rd("out.f32")     # the tool's order [y][x][channel] after its re-ordering from [y][channel][x]: right for K > 1
w=[(i+1)/64 for i in range(n)]; wi=lambda ky,kx,c,o: ((ky*K+kx)*ci+c)*co+o
# T1: channel 0 at x = 6 and channel 3 at x = 18, same row
x=[0.0]*(W*H*ci); x[(12*W+6)*ci+0]=1.0; x[(12*W+18)*ci+3]=1.0
s=run("T1 channel 0 at x 6, channel 3 at x 18",x,w)
if s:
    for x0 in (6,18):
        print("   around x %d, out channel 0, weight index used (rows y 11..13):"%x0,[[round(s[(y*W+xx)*co]*64)-1 for xx in range(x0-1,x0+2)] for y in (11,12,13)])
# T2: one pixel, channels carry 1, 2, 4, 8
x=[0.0]*(W*H*ci)
for c in range(ci): x[(12*W+12)*ci+c]=float(2**c)
s=run("T2 one pixel with 1, 2, 4, 8 in channels 0..3",x,w)
if s:
    got=s[(12*W+12)*co+0]      # centre tap, out channel 0
    print("   centre output, out channel 0: %.5f"%got)
    for r in range(1,ci+1):
        for sub in itertools.combinations(range(ci),r):
            e=sum(2**c*w[wi(1,1,c,0)] for c in sub)
            if abs(e-got)<2e-3: print("   equals the sum over input channels",sub,"with our weights")
    for perm in itertools.permutations(range(ci)):
        e=sum(2**c*w[wi(1,1,perm[c],0)] for c in range(ci))
        if abs(e-got)<2e-3: print("   equals all four channels if channel c uses the weights of channel",perm)
# T3: constant field in one channel at a time: interior value / sum of that channel's weights
for c in range(ci):
    x=[0.0]*(W*H*ci)
    for p in range(W*H): x[p*ci+c]=1.0
    s=run("T3 channel %d = 1 everywhere"%c,x,w)
    if s:
        got=[s[(12*W+12)*co+o] for o in range(co)]; exp=[sum(w[wi(ky,kx,c,o)] for ky in range(K) for kx in range(K)) for o in range(co)]
        print("   interior out:",["%.3f"%v for v in got]); print("   ours expect: ",["%.3f"%v for v in exp])
