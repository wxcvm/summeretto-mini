import copy
import unittest
from release_gate import evaluate

def fixture():
    def group(output):
        return {"generated_count": 1, "exact": int(output == "4"),
                "outputs": [{"prompt": "2+2", "expected": "4", "output": output, "exact": output == "4"}]}
    def side(output):
        return {"held_numbers": group(output), "new_wording": group(output),
                "guard": {k: {"tokens": 20, "loss": 2.0} for k in ("zh","en","code")}}
    return {"reload": True, "before": side("3"), "after": side("4")}

class GateTests(unittest.TestCase):
    def test_improvement(self):
        self.assertTrue(evaluate(fixture())["candidate_promotable"])
    def test_no_accuracy_gain(self):
        r = fixture()
        r["after"] = copy.deepcopy(r["before"])
        self.assertFalse(evaluate(r)["candidate_promotable"])
    def test_language_regression(self):
        r = fixture()
        r["after"]["guard"]["zh"]["loss"] = 2.2
        self.assertFalse(evaluate(r)["candidate_promotable"])
    def test_missing_report(self):
        self.assertFalse(evaluate({})["candidate_promotable"])
    def test_fabricated_count(self):
        r = fixture()
        r["after"]["held_numbers"]["outputs"][0]["output"] = "5"
        self.assertFalse(evaluate(r)["candidate_promotable"])
    def test_nonfinite(self):
        r = fixture()
        r["after"]["guard"]["code"]["loss"] = float("nan")
        self.assertFalse(evaluate(r)["candidate_promotable"])
