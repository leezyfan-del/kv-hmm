"""Recover the vector coordinates of published NeurIPS Figure 4, 5 and 7 bars."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

try:
    from pypdf import PdfReader
except ImportError:
    sys.path.insert(0,'/tmp/kvflow-poster-pdf-parser')
    from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE=Path(__file__).resolve().parent
PDF=HERE.parents[3]/'references/kvflow-neurips2025.pdf'
SHA='81e68b20aa7d8d1c57cad9ffe8a8906474407c0d079fc37d9560ef149f890650'
URL='https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf'
FORMS=[(8,'/Im5',4,1),(8,'/Im6',4,2),(9,'/Im7',5,None),(9,'/Im9',7,None)]


def parse(stream,reader):
    xy=[];draws=[];texts=[];stack=[];state=dict(pattern=None,clip=None)
    for args,op in ContentStream(stream,reader).operations:
        if op==b'q':stack.append(state.copy())
        elif op==b'Q':state=stack.pop()
        elif op==b'scn':state['pattern']=str(args[0]) if len(args)==1 else None
        elif op in (b'g',b'rg',b'cs'):state['pattern']=None
        elif op==b're':pending_clip=tuple(map(float,args))
        elif op==b'W':state['clip']=pending_clip
        elif op in (b'm',b'l'):
            if op==b'm':assert not xy
            xy.append(tuple(map(float,args)))
        elif op in (b'B',b'S',b'f',b'n'):
            if xy:draws.append(dict(points=xy,op=op.decode(),**state))
            xy=[]
        elif op==b'TJ':
            text=''.join(t for t in args[0] if isinstance(t,str))
            texts.append((text,len(draws)-1))
    return draws,texts


def read_form(reader,page,name,figure,branches):
    obj=reader.pages[page-1]['/Resources']['/XObject'][name].get_object()
    shapes,txt=parse(obj,reader)
    legend={};ticks={};xlabels=[];captions=[]
    for label,idx in txt:
        shape=shapes[idx];pts=shape['points']
        if label in ('SGLang','HiCache','SGLang w/ HiCache','vLLM','KVFlow'):
            assert shape['pattern'] and shape['clip'] is None
            legend[shape['pattern']]='HiCache' if 'HiCache' in label else label
        elif re.fullmatch(r'[0-9]+\.[0-9]+',label):
            (x,y),(x1,y1)=pts;assert abs(x1-x+3.5)<1e-5 and y==y1
            ticks[float(label)]=y
        elif '/' in label:
            (x,y),(x1,y1)=pts;assert x==x1 and abs(y1-y+3.5)<1e-5
            xlabels.append((x,label))
        else:captions.append(label)
    y0=ticks[0.];scale=ticks[1.]-y0;value=lambda y:(y-y0)/scale
    assert 'Speedup over SGLang' in captions and max(abs(v-value(y)) for v,y in ticks.items())<2e-8
    data=[];bygroup=defaultdict(list)
    for shape in shapes:
        pts=shape['points'];h=shape['pattern']
        if not (shape['clip'] and h and shape['op']=='B' and len(pts)==4):continue
        (x0,base),(x1,base1),(x2,top),(x3,top1)=pts
        assert x0==x3 and x1==x2 and base==base1==y0 and top==top1
        mid=(x0+x1)/2
        group=min(xlabels,key=lambda x:abs(x[0]-mid))[1]
        assert abs(mid-min(x for x,label in xlabels if label==group)) < (x1-x0)*2
        if figure==4:
            model='Qwen2.5-32B';fixed,dynamic,output=map(int,group.split('/'));http=1
        elif figure==5:
            fixed,http=map(int,group.removesuffix('-Task').split('/'))
            model='Qwen2.5-32B' if http in (10,20) else 'Llama-3.1-8B';dynamic=output=256
        else:
            model,http=group.removesuffix('-Task').split('/');http=int(http);fixed=dynamic=output=None
            model='Qwen2.5-32B' if model=='Qwen' else 'Llama-3.1-8B'
        if figure==5:assert ('Qwen2.5-32B' in captions and 'Llama3-8B' in captions)
        errs=[s['points'] for s in shapes if s['clip'] and s['op']=='S' and len(s['points'])==2
               and all(abs(x-mid)<2e-6 for x,y in s['points'])]
        assert len(errs)==(1 if figure==4 else 0)
        low=high=sigma=None
        if errs:
            yl,yh=sorted(y for x,y in errs[0])
            assert abs((yl+yh)/2-top)<1.1e-6
            for yy in (yl,yh):
                assert any(s['op']=='B' and len(s['points'])==2 and all(abs(y-yy)<1.1e-6 for x,y in s['points'])
                           and abs(sum(x for x,y in s['points'])/2-mid)<1.1e-6 and abs(abs(s['points'][1][0]-s['points'][0][0])-6)<1.1e-6 for s in shapes)
            low,high=value(yl),value(yh);sigma=(high-low)/2
        row=dict(figure=figure,page=page,form=name,model=model,group_label=group,branches=branches if figure==4 else (1 if figure==5 else None),
            fixed_tokens=fixed,dynamic_tokens=dynamic,output_tokens=output,http_workflows=http,system=legend[h],
            speedup_vs_gpu_sglang=round(value(top),8),error_low=None if low is None else round(low,8),
            error_high=None if high is None else round(high,8),error_halfwidth=None if sigma is None else round(sigma,8),
            hatch=h,x_center=round(mid,6),bar_top_y=top,error_tip_low_y=yl if errs else None,error_tip_high_y=yh if errs else None)
        bygroup[group].append((mid,row))
    systems=['SGLang','HiCache','vLLM','KVFlow'] if figure==4 else ['SGLang','HiCache','KVFlow']
    for _,group in xlabels:
        items=[r for x,r in sorted(bygroup[group],key=lambda item:item[0])]
        assert [r['system'] for r in items]==systems and abs(items[0]['speedup_vs_gpu_sglang']-1)<1e-7
        data.extend(items)
    return data,dict(pdf_page=page,object=name,embedded_filename=str(obj['/PTEX.FileName']),coord_unit='figure coordinate, pt',
        tick_y_position=ticks,zero_y=y0,points_per_unit=scale,hatch_to_legend=legend,
        x_tick_center_and_label=xlabels,bar_count=len(data),figure4_whisker_and_both_caps_verified=figure==4,
        embedded_stream_sha256=hashlib.sha256(obj.get_data()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pdf',type=Path,default=PDF);args=p.parse_args()
    assert hashlib.sha256(args.pdf.read_bytes()).hexdigest()==SHA
    reader=PdfReader(args.pdf);rows=[];forms=[]
    for pg,name,fig,b in FORMS:
        block,a=read_form(reader,pg,name,fig,b);rows+=block;forms.append(a)
    assert len(rows)==50 and sum(x['error_low'] is not None for x in rows)==32
    result=dict(source_url=URL,source_pdf_sha256=SHA,source_type='PDF vector bar/whisker geometry; no raw author trial latencies',
        roundoff='raw vector coordinates typically 6 decimals; normalized calculations stored to 8 decimals, report to 3. Not statistical precision.',
        forms=forms,bars=rows)
    (HERE/'values.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (HERE/'bars.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for j in (4,5,7):
        groups=defaultdict(dict)
        for r in rows:
            if r['figure']==j:groups[(r['branches'],r['group_label'])][r['system']]=r['speedup_vs_gpu_sglang']
        print(j,dict(groups))


if __name__=='__main__':main()
