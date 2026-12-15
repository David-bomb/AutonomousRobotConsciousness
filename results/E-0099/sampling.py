"""Повтор по последней завершённой учебной поездке. Состояние очереди входит в checkpoint."""
from series import Deck


class RetryDeck(Deck):
    def __init__(self,current,prior,seed,near):
        super().__init__(current,prior,seed,near)
        self.by_name={r["name"]:r for r in current}
        self.weak={}
        self.retries=[]

    def observe(self,rides,source):
        for r in rides:
            name=r["name"]
            if name not in self.by_name:
                continue
            if r["success"] and r["steps"]<=r["shortest"]+1:
                self.weak.pop(name,None)
            else:
                self.weak[name]=(source,r["status"],r["steps"],r["shortest"])

    def draw(self,local):
        if self.i%10 in (1,4,7) and self.weak:
            name=self.rng.choice(sorted(self.weak))
            self.retries.append((self.i,name,*self.weak.pop(name)))
            self.i+=1
            return self.by_name[name]
        return super().draw(local)
