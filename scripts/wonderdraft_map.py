"""Read and write .wonderdraft_map files (compressed Godot 3 variants)."""
import struct, zlib
import numpy as np
def fastlz(src):
    lvl=(src[0]>>5)+1; op=bytearray(); ip=1; n=len(src); ctrl=src[0]&31
    while True:
        if ctrl>=32:
            ln=(ctrl>>5)-1; ofs=(ctrl&31)<<8
            if ln==6:
                if lvl==1: ln+=src[ip]; ip+=1
                else:
                    while True:
                        c=src[ip]; ip+=1; ln+=c
                        if c!=255: break
            c=src[ip]; ip+=1; ofs+=c
            if lvl==2 and c==255 and ofs==(31<<8)+255:
                ofs=((src[ip]<<8)|src[ip+1])+8191; ip+=2
            ref=len(op)-ofs-1
            for k in range(ln+3): op.append(op[ref+k])
        else:
            op+=src[ip:ip+ctrl+1]; ip+=ctrl+1
        if ip>=n: return bytes(op)
        ctrl=src[ip]; ip+=1
def load(path):
    d=open(path,'rb').read(); assert d[:4]==b'GCPF'
    mode,bs,size=struct.unpack('<III',d[4:16]); nb=size//bs+1
    # the file may or may not carry a trailing empty block; only read what is needed
    need=(size+bs-1)//bs; p=None
    for n in (need,nb):
        sz=struct.unpack('<%dI'%n,d[16:16+4*n])
        if 16+4*n+sum(sz) in (len(d),len(d)-4): p=16+4*n; break
    assert p, 'block table'
    out=bytearray()
    for s in sz:
        c=d[p:p+s]; p+=s; out+=zlib.decompress(c) if mode==1 else fastlz(c)
    return bytes(out[:size])
def save(raw,path):
    bs=4096; bl=[zlib.compress(raw[i:i+bs],9) for i in range(0,len(raw),bs)]
    with open(path,'wb') as f:
        f.write(b'GCPF'+struct.pack('<III',1,bs,len(raw))+struct.pack('<%dI'%len(bl),*map(len,bl))); f.writelines(bl)
class R:
    def __init__(s,b,p=4): s.b=b; s.p=p
    def get(s,f):
        v=struct.unpack_from('<'+f,s.b,s.p); s.p+=struct.calcsize('<'+f); return v
    def u32(s): return s.get('I')[0]
    def string(s):
        n=s.u32(); v=s.b[s.p:s.p+n].decode('utf8'); s.p+=n+(-n%4); return v
def var(r):
    h=r.u32(); t=h&0xff; big=h&65536
    if t==0: return None
    if t==1: return bool(r.u32())
    if t==2: return r.get('q' if big else 'i')[0]
    if t==3: return r.get('d' if big else 'f')[0]
    if t==4: return r.string()
    if t in (5,6,7,8,14): return r.get('%df'%{5:2,6:4,7:3,8:6,14:4}[t])
    if t==17:
        assert not big; c=r.string()
        if not c: return None
        return {'__class__':c,**{r.string():var(r) for _ in range(r.u32())}}
    if t==18:
        d={}
        for _ in range(r.u32()&0x7fffffff): k=var(r); d[k]=var(r)
        return d
    if t==19: return [var(r) for _ in range(r.u32()&0x7fffffff)]
    if t==20:
        n=r.u32(); o=r.p; r.p+=n+(-n%4); return ('Bytes',o,n)
    if t==23: return [r.string() for _ in range(r.u32())]
    w={21:('i',1),22:('f',1),24:('f',2),25:('f',3),26:('f',4)}[t]; n=r.u32()
    return r.get('%d%s'%(n*w[1],w[0]))
def parse(b):
    r=R(b); v=var(r); assert r.p==len(b),(r.p,len(b)); return v
def img(b,v,k):
    d=v[k]['data']; o,n=d['data'][1:]; return np.frombuffer(b[o:o+n],np.uint8).reshape(d['height'],d['width'],4)
