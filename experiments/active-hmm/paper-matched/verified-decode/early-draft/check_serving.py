"""Check every eligible early decision against the independently written online filter."""
import importlib.util
from pathlib import Path
import score

src=score.ROOT/'runtime/kvflow-hmm-early-draft/python/sglang/srt/hmm_shadow/early_draft.py'
spec=importlib.util.spec_from_file_location('serving_early',src);impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(impl)
raw,_=score.inputs();compiled=[score.compile_row(*x) for x in raw];priors=score.fit(compiled)
assert priors==impl.INITIAL_COPY
count=0
for original,r in zip(raw,compiled,strict=True):
    _,_,_,prompt,seq=original;scores=score.score_modes(r,priors)
    for pos,sources in r['opt'].items():
        w=min(63,len(seq)-pos-1);opts=scores[pos];top=max(opts,key=opts.get)
        expected=(sources[top][:8],top) if opts[top]>=.15 else ([],None)
        assert impl.early_block(prompt,seq[:pos],w)==expected,(r['owner'],pos)
        count+=1
print('matched all',count,'training and heldout eligible decode prefixes')
