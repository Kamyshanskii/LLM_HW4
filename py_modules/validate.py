"""CPU checks for data integrity, official scoring, format reward and pair/rollout logic."""
import tempfile
import unittest
from pathlib import Path
from common import *
from pairs import make_pairs
from reward import RewardAudit
from score import score, compare, mcnemar_p

class Tests(unittest.TestCase):
    def test_parser(self):
        for text,expected in [("#### 18","18"),("#### -$1,200.5","-1200.5"),("#### .5",".5"),
                              ("#### x\n#### 12","12"),("#### 7\n#### 8","7"),("18",None)]:
            self.assertEqual(extract_answer(text),expected)
        self.assertTrue(is_correct("#### 18.0","18"))
        self.assertFalse(is_correct("#### 17","18"))
    def test_format_reward(self):
        cases=[("2+2=4\n#### 4","4",(1,1)),("#### 3","4",(0,1)),
               ("#### -5.0","-5",(1,1)),("#### 1,200","1200",(1,1)),
               ("#### .5",".5",(1,1)),("answer 4","4",(0,0)),
               ("#### 4\n#### 4","4",(1,0)),("#### 4 dollars","4",(1,0)),
               ("#### $4","4",(1,0)),("x #### 4","4",(1,0)),("#### 4\nnext","4",(1,0)),
               ("#### - 4","-4",(1,0))]
        for text,ref,expect in cases:
            self.assertEqual(reward_parts(text,ref),expect,(text,ref))
    def test_data(self):
        a,b,c=(read_rows(Path("data")/name,"id") for name in ("train.jsonl","dev.jsonl","test_inputs.jsonl"))
        self.assertEqual((len(a),len(b),len(c)),(7173,300,1319))
        q=[{r["question"] for r in rows} for rows in (a,b,c)]
        self.assertFalse(q[0]&q[1] or q[0]&q[2] or q[1]&q[2])
        self.assertTrue(all(is_correct(r["solution"],r["answer"]) for r in a+b))
        self.assertTrue(all(set(r)=={"id","question"} for r in c))
    def test_subset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"subset.jsonl"
            a=prepare_subset("data/train.jsonl",p)
            b=prepare_subset("data/train.jsonl",p)
            self.assertEqual(a,b); self.assertEqual(len(a),500)
            self.assertTrue(all("solution" not in r for r in a))
    def test_pairs(self):
        tasks=[dict(id=str(n),question="fixture",answer="4") for n in range(3)]
        gs=[]
        for t in tasks:
            for i in range(4):
                good=t["id"]=="0" or (t["id"]=="2" and i<2)
                text="2+2=4\n#### 4" if good else "#### 3"
                gs.append(dict(id=t["id"],sample=i,text=text,correct=int(good),tokens=5,
                               truncated=False,token_ids=[1,2,3]))
        pairs,counts=make_pairs(tasks,gs)
        self.assertEqual((counts["all_correct"],counts["all_wrong"],counts["mixed"],counts["pairs"]),(1,1,1,1))
        self.assertEqual(pairs[0]["id"],"2")
        self.assertEqual(counts["generations"],12)
        with self.assertRaises(ValueError): make_pairs(tasks,gs[:-1])
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"rollouts.jsonl"
            ids=["a"]*4+["b"]*4
            audit=RewardAudit(path,["a","b"])
            rewards=audit.score(["#### 4","#### 3","wrong","#### 4"]*2,["4"]*8,ids,[[1]]*8)
            self.assertEqual(rewards,[1.1,.1,0,1.1]*2)
            audit.verify_complete()
            audit2=RewardAudit(path,["a","b"]); audit2.verify_complete()
            with self.assertRaises(RuntimeError): audit2.score(["#### 4"]*8,["4"]*8,ids,[[1]]*8)
    def test_metric(self):
        ref=[{"id":"a","answer":"4"},{"id":"b","answer":"8"}]
        a=score([dict(id="a",text="#### 4",answer="4"),dict(id="b",text="#### 7",answer="7")],ref)
        b=score([dict(id="a",text="#### 3",answer="3"),dict(id="b",text="#### 8",answer="8")],ref)
        self.assertEqual(compare(a,b),dict(only_new=1,only_base=1,p_value=1.0,delta=0.0))
        self.assertAlmostEqual(mcnemar_p(10,0),2/1024)

if __name__=="__main__":
    unittest.main(verbosity=2)
