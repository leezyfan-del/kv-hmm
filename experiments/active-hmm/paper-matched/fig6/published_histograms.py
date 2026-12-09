"""Recover the three plotted histograms in the proceedings PDF and compare observed lengths."""
import bisect
from collections import Counter
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE = Path(__file__).resolve().parent
PDF = HERE.parents[3]/"references/kvflow-neurips2025.pdf"


def recover():
    reader = PdfReader(PDF)
    form = reader.pages[8]["/Resources"]["/XObject"]["/Im8"]
    paths, ticks, legend = {}, {}, {}
    pen = None
    vertices = []
    last_move = None
    for args, op in ContentStream(form,reader).operations:
        if op == b"RG":
            pen = tuple(float(v) for v in args)
        elif op == b"m":
            last_move = tuple(float(v) for v in args)
            vertices = [last_move]
        elif op == b"l":
            vertices.append(tuple(float(v) for v in args))
        elif op == b"B" and len(vertices) > 100:
            assert pen not in paths
            paths[pen] = vertices
        elif op == b"TJ":
            label = "".join(x for x in args[0] if isinstance(x,str))
            if label in ("Fixed","Dynamic","Output"):
                legend[label.lower()] = pen
            elif label in ("0","200","400","600","0.000","0.001","0.002","0.003","0.004","0.005"):
                ticks[label] = last_move
    assert len(ticks)==10 and len(paths)==len(legend)==3
    x0, y0 = ticks["0"][0], ticks["0.000"][1]
    x_scale = (ticks["200"][0]-x0)/200
    y_scale = (ticks["0.001"][1]-y0)/.001
    for label, (x,y) in ticks.items():
        value=(y-y0)/y_scale if "." in label else (x-x0)/x_scale
        assert abs(value-float(label)) < 1e-5
    distributions = {}
    for name, color in legend.items():
        vertices = [((x-x0)/x_scale,(y-y0)/y_scale) for x,y in paths[color]]
        bins = []
        for (left,density),(right,level) in zip(vertices,vertices[1:]):
            # The top of each rectangular bin goes from left to right. The
            # filled path returns in the opposite direction along the baseline.
            if right > left:
                assert abs(density-level)<1e-10 and density>=0
                bins.append(dict(left=round(left,4),right=round(right,4),mass=density*(right-left)))
        area=sum(b["mass"] for b in bins)
        assert len(bins)==50 and abs(area-1)<3e-5
        assert all(b["right"]==c["left"] for b,c in zip(bins,bins[1:]))
        for b in bins:
            b["mass"] /= area
        median_bin=next(i for i in range(len(bins)) if sum(b["mass"] for b in bins[:i+1])>=.5)
        distributions[name]=dict(bins=bins,integrated_pdf_area=area,
                                 support=[bins[0]["left"],bins[-1]["right"]],
                                 median_bin=[bins[median_bin]["left"],bins[median_bin]["right"]])
    return distributions


def compare(rows, distributions):
    result={}
    for name, d in distributions.items():
        bins=d["bins"]
        edges=[b["left"] for b in bins]+[bins[-1]["right"]]
        counts=Counter()
        for row in rows:
            x=row[name]
            index=len(bins)-1 if x==edges[-1] else bisect.bisect_right(edges,x)-1
            counts[index]+=1
        empirical=[counts[i]/len(rows) for i in range(-1,len(bins)+1)]
        reference=[0]+[b["mass"] for b in bins]+[0]
        result[name]=dict(below_support=counts[-1],above_support=counts[len(bins)],requests=len(rows),
                          total_variation_on_published_bins=.5*sum(abs(x-y) for x,y in zip(empirical,reference,strict=True)),
                          local_counts_including_under_and_overflow=[counts[i] for i in range(-1,len(bins)+1)])
    return result


def main():
    distribution=recover()
    result=dict(pdf_sha256=hashlib.sha256(PDF.read_bytes()).hexdigest(),pdf_page=9,form="/Im8",
                units="x is tokens, y is density per token; mass is density times bin width",
                source="https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=9",
                distributions=distribution,comparisons={})
    for name in ("peer-128","peer-generated"):
        f=HERE/name/"lengths.json"
        if f.exists():
            result["comparisons"][name]=compare(json.loads(f.read_bytes())["rows"],distribution)
    (HERE/"published-histograms.json").write_text(json.dumps(result,indent=2)+"\n")
    for name,d in distribution.items():
        print(name,d["support"],d["median_bin"],d["bins"][-1]["mass"])


if __name__=="__main__":
    main()
