"""Exercise HTTP client concurrency and payload equality on CPU. No inference or timing claims."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import copy
import json
from pathlib import Path
import tempfile
import threading
import time

from report import report
from replay import HERE, ROLES, load, run_group

def verify(arm):
    manifest,groups=load()
    by_id={r['rid']:r for rows in groups.values() for r in rows}
    seen=set()
    done=set()
    first_wave=threading.Barrier(16,timeout=45)
    lock=threading.Lock()
    graph=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path=='/v1/update':
                assert arm=='kvflow'
                assert set(payload['agent_data'])==set(ROLES) and payload['timestep_cnt']==len(graph)
                graph.append(payload['agent_data'])
                reply={'status':'success'}
            else:
                assert self.path=='/generate'
                row=by_id[payload['rid']]
                assert payload['agent_id']==row['agent'] and payload['input_ids']==row['input_ids']
                assert payload['sampling_params']==manifest['decoding']
                assert (payload.get('workflow_id')==row['workflow_id'] if arm=='hmm' else 'workflow_id' not in payload)
                with lock:
                    assert row['rid'] not in seen
                    if row['stage']:
                        assert groups[row['workflow_id']][row['stage']-1]['rid'] in done
                    seen.add(row['rid'])
                if row['stage']==0:
                    first_wave.wait()
                time.sleep(.002)
                reply=dict(output_ids=row['output_ids'],meta_info=dict(id=row['rid'],finish_reason=row['finish_reason'],
                           cached_tokens=0,prompt_tokens=len(row['input_ids']),completion_tokens=len(row['output_ids'])))
                with lock:
                    done.add(row['rid'])
            body=json.dumps(reply).encode()
            self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    class Server(ThreadingHTTPServer):
        request_queue_size=64
        daemon_threads=True
    with Server(('127.0.0.1',0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            result,rows=run_group(f'http://127.0.0.1:{server.server_port}',arm)
        finally:
            server.shutdown();thread.join()
    assert len(seen)==64 and seen==done==set(by_id) and len(rows)==64
    assert result['peak_client_inflight']==16 and result['outputs_equal_archived']==64
    assert bool(graph)==(arm=='kvflow') and result['graph_calls']==len(graph)
    return dict(arm=arm,inflight_verified=16,exact_request_payloads=64,previous_stage_received_before_next=True,
                graph_supplied=(arm=='kvflow'),copy_count=0,workflow_ids_match=True)

def verify_report():
    manifest, groups = load()
    config = dict(model_path="fixture", context_length=1536, dtype="bfloat16", kv_cache_dtype="auto",
                  max_total_tokens=12288, max_running_requests=16, tp_size=1, pp_size=1, dp_size=1,
                  page_size=1, random_seed=2025, disable_cuda_graph=True, attention_backend="triton",
                  hicache_size=2, hicache_ratio=2, hicache_mem_layout="layer_first",
                  hicache_io_backend="kernel", hicache_write_policy="write_through")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, arm, span in (("01-gpu","gpu",2),("02-hmm","hmm",1)):
            folder = root/name
            folder.mkdir()
            rows = [copy.deepcopy(r) for seq in groups.values() for r in seq]
            if arm=="hmm":
                rows[0]["output_ids"][0] += 1
            (folder/"requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            summary = dict(arm=arm,trace_sha256=manifest["measured_16_sha256"],group_makespan_s=span,
                           mean_workflow_completion_s=span,peak_client_inflight=16)
            for filename, doc in (("summary.json",summary),("server-config.json",config),("spec.json",{"device":"fixture"})):
                (folder/filename).write_text(json.dumps(doc))
        result=report(root)
    assert result["arms"]["hmm"]["makespan_speedup_over_gpu"]==2 and not result["arms"]["hmm"]["all_outputs_equal_gpu"]
    assert result["token_and_stop_checks"]["01-gpu/02-hmm"]["exact_sequences_and_stops"]==63
    assert result["measured_series"]["02-hmm"]["requests_whose_prior_lane_outputs_equal_archive"]==61
    assert result["measured_series"]["02-hmm"]["complete_lanes_matching_archived_tokens_and_stops"]==15
    return dict(test="Temporary CPU reporting fixture with one injected early token difference; discarded synthetic timings",
                cross_arm_mismatch_detected=True,earlier_difference_propagated_to_three_downstream_context_checks=True,
                normalized_direction_checked=True)

if __name__=='__main__':
    (HERE/'report-cpu-verification.json').write_text(json.dumps(verify_report(),indent=2)+'\n')
    result=dict(test='CPU loopback HTTP fixture returns archived tokens; verifies transport and scheduling only',
                real_GPU_measurements=0,branches=[verify(arm) for arm in ('gpu','hicache','kvflow','hmm')])
    (HERE/'cpu-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
