#!/usr/bin/env python3
"""Fourth probe: does a K x K convolution use every input channel when the channel counts are multiples of 8 (or 2, 16)?
For each case, every input channel in turn is set to 1 everywhere; the interior output must equal the sum of that channel's weights."""
import struct,subprocess
def wr(p,v): open(p,"wb").write(struct.pack("<%df"%len(v),*v))
def rd(p): b=open(p,"rb").read(); return list(struct.unpack("<%df"%(len(b)//4),b))
W=H=24
def case(K,ci,co):
    n=K*K*ci*co; sc=2048//n if n<2048 else 1
    w=[((i%2040)+1)/64.0 for i in range(n)]; wi=lambda ky,kx,c,o: ((ky*K+kx)*ci+c)*co+o
    res=[]
    for c in list(range(min(ci,3)))+[ci-1]:
        x=[0.0]*(W*H*ci)
        for p in range(W*H): x[p*ci+c]=1.0
        wr("in.f32",x); wr("w.f32",w)
        r=subprocess.run(["sudo","-n","./movidius-rust","glint","-i","in.f32","--width",str(W),"--height",str(H),"-k",str(K),"-o","out.f32","--selftest","--c-in",str(ci),"--c-out",str(co),"--weights","w.f32"],capture_output=True,text=True,timeout=120)
        if r.returncode!=0: res.append("ch %d: FAILED (%s)"%(c,[l for l in (r.stdout+r.stderr).splitlines() if "Error" in l or "No such" in l][:1])); continue
        s=rd("out.f32"); got=[s[(12*W+12)*co+o] for o in (0,co-1)]; exp=[sum(w[wi(ky,kx,c,o)] for ky in range(K) for kx in range(K)) for o in (0,co-1)]
        ok=all(abs(a-b)<=0.02*max(1,abs(b)) for a,b in zip(got,exp)); res.append("ch %d: %s (got %.2f, %.2f; expect %.2f, %.2f)"%(c,"OK" if ok else "WRONG",got[0],got[1],exp[0],exp[1]))
    print("K %d, %d in, %d out:"%(K,ci,co)); [print("   ",r) for r in res]
    import sys; sys.stdout.flush()
for K,ci,co in ((3,8,8),(3,8,6),(3,2,6),(3,16,8),(5,8,8)): case(K,ci,co)
