"""Обучаемая поправка на развилках, где расходятся два ранних контроллера."""
if __package__:
    from .sensor_policy import *
else:
    from sensor_policy import *

class CompareNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(n,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,x,legal):
        enc=self.edge(x); shared=enc.masked_fill(~legal[:,:,None],-1e4).amax(1,keepdim=True).expand_as(enc)
        return self.head(torch.cat([enc,shared],dim=2))

def pack_inputs(x,qa,qb,parts):
    _,rel,grad,legal,p=parts
    return np.column_stack([x,np.maximum(qa,-5),np.maximum(qb,-5),rel,grad,p,qa==qa.max(),qb==qb.max()]).astype('f4')

@lru_cache(1)
def induced_library():
    lib=ct.CDLL(str(HERE/'induced.dll'))
    lib.induced.argtypes=[ct.c_char_p,*([ct.c_int]*4),cp.INTS,cp.INTS,cp.INTS,ct.c_int,np.ctypeslib.ndpointer(np.float32)]
    lib.induced.restype=None
    return lib

def induced_paths(v,pair,budget=480):
    w=len(v.memory[0]); x,y=v.position;src=y*w+x;old=src
    if v.moved:
        dx,dy=v.last_move.value;old-=dx+dy*w
    curr=np.asarray([v.fuel_distance,v.repair_distance],np.int32)
    prev=np.asarray([-1 if z is None else z for z in pair],np.int32)
    out=np.empty((8,2,2,2,6),np.float32)
    induced_library().induced(''.join(v.memory).encode('ascii'),w,len(v.memory),src,old,
                              cp.sites(v.memory,sites_for(v)),curr,prev,budget,out)
    return out

def fork_mask(v,pair,legal,budget=480):
    d=np.asarray([v.fuel_distance,v.repair_distance])
    margins=np.array([v.fuel,2*v.health])-d
    k=int(np.where(d>0,margins,10000).argmin())
    if not 0<d[k]<=65 or margins[k]>12 or legal.sum()<2:return None
    raw=induced_paths(v,pair,budget)[:,k]
    possibles=(raw[:,:,:,0].astype(bool)|raw[:,:,:,1].astype(bool)).any(2)&legal[:,None]
    # Complete enumeration in the open completion can rule out a direction.
    # Budget exhaustion retains the direction among the possible choices.
    return int(margins[k]),possibles

def guard(q,mask,limit,lattice_mode):
    if mask is None or mask[0]>limit:return q
    possible=mask[1][:,lattice_mode]
    if possible.any() and not possible[int(q.argmax())]:return np.where(possible,q,-1e6)
    return q

@lru_cache(1)
def mission_library():
    lib=ct.CDLL(str(HERE/'mission_beliefs.dll'))
    lib.mission_beliefs.argtypes=[ct.c_char_p,*([ct.c_int]*4),cp.INTS,cp.INTS,cp.INTS,ct.c_int,cp.INTS,np.ctypeslib.ndpointer(np.float32)]
    lib.mission_beliefs.restype=None
    return lib

def mission_evidence(v,previous):
    w=len(v.memory[0]);x,y=v.position;src=y*w+x;old=src
    if v.moved:
        dx,dy=v.last_move.value;old-=dx+dy*w
    out=np.empty((8,40),np.float32)
    mission_library().mission_beliefs(''.join(v.memory).encode('ascii'),w,len(v.memory),src,old,cp.sites(v.memory,sites_for(v)),
        np.array([v.fuel_distance,v.repair_distance],np.int32),np.array([-1 if z is None else z for z in previous],np.int32),48,
        np.array([v.fuel,2*v.health],np.int32),out)
    return out

def geometric_fork(view,previous,mission=False):
    path_mod=import_module('results.E-0016.prev-two.path_policy')
    # Compare an open completion with a lattice completion that blocks unknown
    # even-even and boundary cells. Known cell types always take precedence.
    paths=path_mod.paths(view,previous,[1.,.5,.5,0.,1.])
    counts=np.sort(paths[:,:,:,:2],axis=-1)
    weights=np.sort(paths[:,:,:,2:4],axis=-1)
    cols=[beliefs(view,previous,36),np.sort(induced_paths(view,previous),axis=3).reshape(8,-1)]
    for arr in (counts,weights):
        maximum=arr.max(0)
        cols.extend([(arr/14).clip(0,4).reshape(8,-1),((arr-maximum)/4).clip(-4,0).reshape(8,-1)])
    cols.append(paths[:,:,:,4:].sum(-1).reshape(8,-1)/2)
    x,y=view.position;w,h=len(view.memory[0]),len(view.memory)
    novelty=[]
    for move in MOVES:
        dx,dy=move.value
        novelty.append(sum(view.memory[Y][X]=='?' for Y in range(max(0,y+dy-1),min(h,y+dy+2))
                           for X in range(max(0,x+dx-1),min(w,x+dx+2)))/3)
    cols.append(np.asarray(novelty)[:,None])
    if mission:cols.append(mission_evidence(view,previous))
    return np.concatenate(cols,axis=1).astype('f4')

class Council:
    """Сеть сравнивает продолжения при расхождении двух ранних контроллеров."""

    def __init__(self, weights=None):
        pack = torch.load(weights or HERE / 'council.pt', weights_only=True, map_location='cpu')
        self.prior = Early(pack['prior'])
        self.a = cp.Controller(pack['a'], False)
        self.b = cp.Controller(pack['b'], False)
        self.net = CompareNet(pack['n'])
        self.net.load_state_dict(pack['state'])
        self.net.eval().requires_grad_(False)
        self.ensemble = [self.net]
        for state in pack.get('extra_states', []):
            member = CompareNet(pack['n'])
            member.load_state_dict(state)
            self.ensemble.append(member.eval().requires_grad_(False))
        self.geometry = pack.get('geometry', False)
        self.mission = pack.get('mission', False)
        self.all_actions = pack.get('all_actions', False)
        self.guard = pack.get('guard')
        self.output = pack.get('output', [.5, .6, .3, .65])
        self.reset()

    def reset(self):
        self.previous = (None, None)

    def references(self, view, previous):
        return Hybrid.reference(self.a, view, previous), Hybrid.reference(self.b, view, previous)

    @torch.inference_mode()
    def learned(self, view, previous, qa, qb):
        base, legal = features(view, previous)
        estimates = self.prior.parts(view, previous, (base, legal))
        x = pack_inputs(base, qa, qb, estimates)
        if self.geometry:
            x = np.concatenate([x, geometric_fork(view, previous, self.mission)], axis=1)
        args = torch.from_numpy(x[None]), torch.from_numpy(legal[None])
        values = [member(*args)[0] for member in self.ensemble]
        z = (torch.stack(values).mean(0) if len(values) > 1 else values[0]).numpy()
        member_values = np.stack([value.numpy() for value in values])
        return z, legal, estimates[1], member_values

    @staticmethod
    def combine(qa, qb, parts, parameters, all_actions=False):
        mix, learned_weight, viability_weight, threshold = parameters[:4]
        value_mode = parameters[4] if len(parameters) > 4 else 0
        reference = (1 - mix) * qa + mix * qb
        original = int(reference.argmax())
        prediction, legal, prior, members = parts
        if value_mode:
            probability = 1 / (1 + np.exp(-members[:, :, :3].clip(-25, 25)))
            member_value = probability[:, :, 0] + viability_weight * probability[:, :, 1] + .15 * probability[:, :, 2]
            difference = member_value - member_value[:, original, None]
            improvement = difference.mean(0)
            if value_mode == 2:
                improvement -= .7 * difference.std(0)
        else:
            value = prediction[:, 0] + viability_weight * prediction[:, 1] + .15 * prediction[:, 2]
            improvement = value - value[original]
        # Эти альтернативы проходили парную физическую проверку на учебных картах.
        candidates = legal.copy() if all_actions else np.zeros(8, bool)
        candidates[[qa.argmax(), qb.argmax(), ((qa + qb) / 2).argmax(), prior.argmax(), original]] = True
        scores = reference - reference[original] + learned_weight * np.clip(improvement, -5, 5)
        considered = np.where(candidates & legal, scores, -1e6)
        winner = int(considered.argmax())
        if improvement[winner] <= threshold:
            return reference
        # Retain the reference score for other legal moves while preserving the
        # measured ranking of the alternatives for which a correction was learned.
        untested = np.minimum(reference - reference[original], considered[winner] - 1e-5)
        return np.where(legal, np.where(candidates, scores, untested), -1e6)

    def scores(self, view, previous=None):
        """Вернуть восемь оценок. Явная пара дальностей делает вызов без изменения регистров."""
        remember = previous is None
        if remember:
            if view.last_move is None:
                self.reset()
            previous = self.previous
        qa, qb = self.references(view, previous)
        if qa.argmax() == qb.argmax() or self.output[1] == 0:
            scores = (1 - self.output[0]) * qa + self.output[0] * qb
        else:
            scores = self.combine(qa, qb, self.learned(view, previous, qa, qb), self.output, self.all_actions)
        if self.guard:
            legal = np.asarray([geo.destination(view.window, (1, 1), move) is not None for move in MOVES])
            scores = guard(scores, fork_mask(view, previous, legal), *self.guard)
        if remember:
            self.previous = view.fuel_distance, view.repair_distance
        return scores

    def choose(self, view):
        return MOVES[int(self.scores(view).argmax())]


def load(weights=None):
    """Load a path or serialized bytes. Output order is tuple(maze.interface.Move)."""
    if isinstance(weights, (bytes, bytearray, memoryview)):
        from io import BytesIO
        weights = BytesIO(weights)
    return Council(weights)
