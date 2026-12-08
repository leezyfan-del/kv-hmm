import triton
import triton.language as tl

@triton.jit
def _copy_rows(SK,SV,DK,DV,SRC,DST, N, WORDS:tl.constexpr, TILE:tl.constexpr, ROWS:tl.constexpr):
    layer=tl.program_id(1)
    i=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    j=tl.arange(0,TILE)
    s=tl.load(SRC+i,mask=i<N,other=0)
    d=tl.load(DST+i,mask=i<N,other=0)
    sk=tl.load(SK+layer).to(tl.pointer_type(tl.uint32))
    sv=tl.load(SV+layer).to(tl.pointer_type(tl.uint32))
    dk=tl.load(DK+layer).to(tl.pointer_type(tl.uint32))
    dv=tl.load(DV+layer).to(tl.pointer_type(tl.uint32))
    mask=(i[:,None]<N) & (j[None,:]<WORDS)
    src=s[:,None]*WORDS+j[None,:]
    dst=d[:,None]*WORDS+j[None,:]
    k=tl.load(sk+src,mask,other=0)
    v=tl.load(sv+src,mask,other=0)
    tl.store(dk+dst,k,mask)
    tl.store(dv+dst,v,mask)

def transfer(host, dev, src, dst):
    n=len(src)
    words=host.token_stride_size//4
    _copy_rows[(triton.cdiv(n,4),host.layer_num)](host.k_data_ptrs,host.v_data_ptrs,dev.k_data_ptrs,dev.v_data_ptrs,src,dst,n,words,triton.next_power_of_2(words),4)
