import unittest
from types import SimpleNamespace
import numpy as np
from sglang.srt.hmm_shadow.workflow_starts import WorkflowStartForecaster, estimate_end_probabilities
from sglang.srt.hmm_shadow.agent_policy import AgentDistanceHMM


class TestStarts(unittest.TestCase):
    def setUp(self):
        m=SimpleNamespace(agents=["a","b","end"],clones=1,initial=np.array([.48,.51,.01]),
                          metadata={"workflow_end_probabilities":[.01,.01,.95]})
        self.f=WorkflowStartForecaster(m,10)

    def observe(self,owner,role,t):
        return self.f.observe(owner,role,np.array([1.]),t)

    def test_calibrate_known_complete_workflows(self):
        roles = [["a", "b"], ["a", "b"]]
        model = AgentDistanceHMM.fit(roles, clones=1, iterations=1)
        self.assertEqual(estimate_end_probabilities(model, roles), [0.25, 0.75])
        for invalid in ([], [[]], [["unseen"]], ["ab"]):
            with self.assertRaises(ValueError):
                estimate_end_probabilities(model, invalid)

    def test_two_handoffs_then_same_instance_loop_resets(self):
        for i in range(2):
            self.assertEqual(self.observe(i,'a',2*i),())
            self.assertEqual(self.observe(i,'end',2*i+1),())
        self.assertEqual(self.observe(2,'b',4),())
        self.assertEqual(self.observe(2,'end',5),('b','a'))
        self.assertEqual(self.observe(2,'end',6),())

    def test_idle_or_interleaved_breaks_evidence(self):
        for t,owner,role in [(0,0,'a'),(1,0,'end'),(2,1,'a'),(3,1,'end'),(50,2,'a'),(51,2,'end'),
                             (52,3,'a'),(53,4,'a'),(54,4,'end')]:
            self.assertEqual(self.observe(owner,role,t),())

if __name__=='__main__':
    unittest.main()
