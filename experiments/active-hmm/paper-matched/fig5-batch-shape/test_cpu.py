"""Exercise four independent lanes with a CPU-only transport double."""
from collections import Counter
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest.mock import patch
import run as experiment


class Execution(unittest.TestCase):
    def test_real_lane_progress_and_matching_flags(self):
        flows,_=experiment.input_contract()
        all_entered=threading.Barrier(4)
        fast_second=threading.Event()
        lock=threading.Lock()
        stages={i:[] for i in range(4)}
        simultaneous=0
        max_simultaneous=0

        def generate(http,url,ids,role,count,rid,owner):
            nonlocal simultaneous,max_simultaneous
            match=re.search(r"-w(\d+)-r1-s(\d+)$",rid)
            lane,stage=map(int,match.groups())
            assert count==256 and flows[lane]["runs"][1][stage]["agent"]==role
            assert ids==flows[lane]["agents"][role]+flows[lane]["runs"][1][stage]["suffix"]
            with lock:
                simultaneous+=1
                max_simultaneous=max(max_simultaneous,simultaneous)
                stages[lane].append(stage)
            if stage==0:
                all_entered.wait(timeout=10)
                if lane==3:
                    assert fast_second.wait(timeout=10),"Fast lane was forced to wait for slow first stage"
            if (lane,stage)==(0,1):fast_second.set()
            with lock:simultaneous-=1
            return dict(rid=rid,cached_tokens=1024)

        with tempfile.TemporaryDirectory() as dirname,patch.object(experiment.fig,"generate",side_effect=generate):
            report=experiment.fig.replay_round("cpu-only","hmm",flows,1,Path(dirname))
        self.assertEqual(report["observed_peak_client_inflight"],4)
        self.assertEqual(max_simultaneous,4)
        self.assertTrue(fast_second.is_set())
        self.assertTrue(all(s==list(range(10)) for s in stages.values()))
        self.assertEqual(report["cached_tokens"],40*1024)


if __name__=="__main__":
    unittest.main()
