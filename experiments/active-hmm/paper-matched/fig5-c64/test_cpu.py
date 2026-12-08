"""No CUDA. Validate the 64-lane client, graph labels, and the independent HMM's training scale."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import threading
import time
from unittest.mock import patch
import run


class Reply:
    def raise_for_status(self):
        pass

    def json(self):
        return dict(status='success')


class Session:
    def __init__(self,roles):
        self.roles=roles

    def __enter__(self):
        return self

    def __exit__(self,*args):
        pass

    def post(self,url,json,timeout):
        assert url=='cpu/v1/update'
        assert set(json['agent_data'])==self.roles
        actual={v:k for k,group in json['timestep_data'].items() for v in group}
        assert actual==json['agent_data']
        return Reply()


def main():
    flows,cfg=run.input_contract()
    roles={a for f in flows for a in f['agents']}
    assert len(roles)==640 and cfg['worst_case_device_reserve_slots']==8192
    for ri in (0,1):
        source=run.schedule(flows,ri)
        started=threading.Barrier(64,timeout=15)
        second=threading.Event()
        def gen(http,url,ids,role,count,rid,owner):
            wid,lane,stage,expected,sha=source[rid]
            assert owner==wid and role==expected and sha==run.fig.digest(ids)
            assert count==(1 if ri==0 else 256)
            if stage==0:
                started.wait()
                if lane==63:assert second.wait(timeout=15)
            if (lane,stage)==(0,1):second.set()
            return dict(rid=rid,agent=role,prompt_sha256=sha,input_tokens=len(ids),cached_tokens=0,
                        output_ids=[1000]*count,finish_reason=dict(type='length'),e2e_s=0.)
        with TemporaryDirectory() as tmp,patch.object(run.fig,'generate',side_effect=gen),patch.object(run.fig,'client',side_effect=lambda:Session(roles)):
            result=run.replay('cpu','kvflow',flows,ri,Path(tmp))
            assert result['graph_updates']==641 and result['requests']==640 and result['peak_client_inflight']==64
            assert result['generated']==(640 if ri==0 else 163840)
            print('CPU-only schedule check',ri,'inflight',result['peak_client_inflight'],'requests',result['requests'],'positions',result['generated'])
    with TemporaryDirectory() as tmp:
        start=time.perf_counter();folder=Path(tmp);t=folder/'toy-training.jsonl';model=folder/'toy-model.json'
        with t.open('w') as out:
            for lane in range(64):
                for j in range(10):
                    out.write(json.dumps(dict(rid=f'dry-{lane}-{j}',owner=f'dry-calibration-{lane}',agent=f'dry-role-{lane}-{j}',stage=j,round_id=0))+'\n')
        run.fit_model(t,model)
        from hmm_shadow.agent_policy import AgentDistanceHMM,AgentReusePlanner
        hm=AgentDistanceHMM.load(model);rp=AgentReusePlanner(hm)
        r=rp.observe('dummy','dry-role-0-0');assert len(r.next_probabilities)==640
        print('CPU-only invented 640-role scale probe',len(hm.initial),'states, tensor',rp._hit.shape,'bytes',rp._hit.nbytes,'seconds',round(time.perf_counter()-start,3))
    print('All checks passed. No measured model was created by these tests.')


if __name__=='__main__':main()
