"""Подменять только родителя в исходном слоте «семейство × дистанция» онлайн-курса."""
from collections import defaultdict
import random

from frontier_data import BANDS
from retry_course import RetrySchedule


class MatchedSchedule(RetrySchedule):
    def __init__(self,pools,seed):
        super().__init__(pools,seed)
        self.stratum={}
        members=defaultdict(list)
        for k in BANDS:
            for row in pools[k]:
                assert "train" in row["name"]
                key=(k,row["family"])
                tid=row["task_id"]
                assert tid not in self.stratum
                self.stratum[tid]=key
                members[key].append(tid)
        self.all_members={k:sorted(v) for k,v in members.items()}
        self.wide_random={k:random.Random(f"E103/wide39/{seed}/{k[0]}/{k[1]}") for k in members}
        self.wide_decks={}

    def draw(self,kind):
        tid,source=super().draw(kind)
        assert kind==source=="background"
        key=self.stratum[tid]
        if self.native_only and key[0]!="native":
            return tid,source
        if not self.wide_decks.get(key):
            self.wide_decks[key]=self.wide_random[key].sample(self.all_members[key],len(self.all_members[key]))
        return self.wide_decks[key].pop(),source


class NativeOnly(MatchedSchedule):
    native_only=True


class AllStarts(MatchedSchedule):
    native_only=False
