"""Reward is computed only from completions, with audit data by rollout."""
from collections import Counter, defaultdict
from pathlib import Path
from common import reward_parts, read_rows, write_rows

class RewardAudit:
    def __init__(self,path,task_ids,group=4,batch=8):
        self.path=Path(path)
        self.task_ids=set(task_ids)
        self.group=group
        self.batch=batch
        self.rows=read_rows(path) if self.path.exists() else []
        self.counts=Counter(r["id"] for r in self.rows)
        if any(n != group for n in self.counts.values()):
            raise RuntimeError("Incomplete saved rollout group")
        if not set(self.counts) <= self.task_ids:
            raise RuntimeError("Unknown ID in previous rollout")
        if len(self.rows)%batch:
            raise RuntimeError("Incomplete saved rollout batch")
    def score(self, completions, ground_truth, task_id, completion_ids, trainer_state=None, **kwargs):
        n = len(completions)
        groups = Counter(task_id)
        if n!=self.batch or not (len(ground_truth)==len(task_id)==len(completion_ids)==n):
            raise RuntimeError(f"Unexpected rollout batch size {n}; expected {self.batch}")
        if any(v!=self.group for v in groups.values()) or set(groups)&set(self.counts):
            raise RuntimeError(f"Invalid or repeated rollout group: {groups}")
        if not set(groups)<=self.task_ids:
            raise RuntimeError("Out-of-subset rollout")
        idx = len(self.rows)//self.batch+1
        new = []
        rewards = []
        for text, answer, id_, ids in zip(completions,ground_truth,task_id,completion_ids):
            if not isinstance(text,str):
                raise TypeError("Standard text completion expected")
            if len(ids)>256:
                raise RuntimeError("Completion exceeded cap")
            c,f=reward_parts(text,answer)
            r=c+0.1*f
            rewards.append(r)
            new.append(dict(rollout=idx, id=id_, text=text, correct=c, format=f, reward=r,
                            tokens=len(ids), trainer_step=getattr(trainer_state,"global_step",None)))
        # Save every completed rollout before the optimizer can update.
        write_rows(self.path,self.rows+new)
        self.rows.extend(new)
        self.counts.update(groups)
        return rewards
    def verify_complete(self):
        if self.counts!=Counter({i:self.group for i in self.task_ids}):
            raise RuntimeError(f"Incomplete budget: {len(self.rows)} generations")
