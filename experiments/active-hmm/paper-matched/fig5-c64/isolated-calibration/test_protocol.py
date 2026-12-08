"""CPU-only guard for a cache-cold formal process after independent role-HMM calibration."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
from unittest.mock import patch

import bench

run=bench.run


def main():
    flows,config=bench.design()
    seen=[]
    order=run.read(bench.FROZEN/'frozen-model.json')['warmup_role_order']
    @contextmanager
    def service(arm,p,device,model,cap,host,source):
        assert source==(bench.CANDIDATE if arm=='hmm' else None)
        assert device==0 and cap==16 and host==132
        target=p/'server.log'
        target.write_text('Capture cuda graph bs [16]\ndevice size: 32768, host size: 1007080\n')
        yield 'in-memory'
    def warm(url,fs,path,roles):
        assert roles==order and fs is flows
        seen.append('warm')
        return 0.0
    def replay(url,arm,fs,ri,path):
        assert ri==1 and fs is flows
        seen.append('heldout')
        with (path/'server.log').open('a') as log:
            log.write('Prefill batch. #new-seq: 1, #new-token: 256, #cached-token: 1024\n')
            log.write('Decode batch. #running-req: 16, cuda graph: True\n')
        return dict(peak_client_inflight=64,inclusive_group_s=1.,last_completion_s=1.)
    with tempfile.TemporaryDirectory() as tmp,patch.object(run,'service',service),patch.object(run,'template_warmup',warm),patch.object(run,'replay',replay),patch.object(run,'fit_model',side_effect=AssertionError('refitted test model')):
        d=Path(tmp)
        for f in ('frozen-model.json','model.json'):(d/f).symlink_to(bench.FROZEN/f)
        for arm in bench.ORDER:
            run.measure(arm,d,0,flows,16,bench.FROZEN,132,False,bench.CANDIDATE if arm=='hmm' else None)
            assert not (d/arm/'calibration.json').exists()
        assert seen==['warm','heldout']*3
    print('All 3 CPU-only mock arms observed only the identical prewarm order and round 1. No HTTP, GPU or trained model created.')


if __name__=='__main__':main()
