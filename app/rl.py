"""Contextual ε-greedy bandit CHỈ lựa chọn CÁCH TRÌNH BÀY câu trả lời.
Không được dùng RL để quyết định chẩn đoán, thuốc, hành động lâm sàng.
"""
import json
import random
from pathlib import Path
from .config import RESULTS

POLICY_FILE = RESULTS/"rl_policy.json"

class ResponseBandit:
    actions = ("concise", "detailed")

    def __init__(self,path=POLICY_FILE,epsilon=0.10,alpha=.25):
        self.path=Path(path);self.epsilon=epsilon;self.alpha=alpha
        if self.path.exists():
            self.data=json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data={context:{action:{'q':.5,'n':0} for action in self.actions}
                       for context in ('simple','complex')}
            self.save()

    def context(self,question,has_flags):
        return 'complex' if len(question)>90 or has_flags else 'simple'

    def choose(self,context,override="auto",explore=False):
        if override in self.actions:return override
        if explore and random.random()<self.epsilon:return random.choice(self.actions)
        row=self.data[context]
        return sorted(self.actions,key=lambda a:(-row[a]['q'],a!='detailed'))[0]

    def update(self,context,action,reward):
        if context not in self.data or action not in self.actions:raise ValueError('Invalid action/context')
        reward=float(reward)
        if reward not in (0,1):raise ValueError('Reward must be binary')
        rec=self.data[context][action]
        rec['q']=round(rec['q']+self.alpha*(reward-rec['q']),6)
        rec['n']+=1;self.save()
        return rec.copy()

    def save(self):
        self.path.parent.mkdir(exist_ok=True,parents=True)
        self.path.write_text(json.dumps(self.data,ensure_ascii=False,indent=2),encoding='utf-8')

    def summary(self):return self.data
