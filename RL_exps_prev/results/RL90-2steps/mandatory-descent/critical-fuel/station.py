def station_mask(prepared,p,q,prev,now,old,fuel,health):
    _,tiles,legs=prepared
    if q!=p and tiles[q]==66:return 15
    out=0
    for kind,group in enumerate(legs):
        for j,(site,dist,second) in enumerate(group):
            if q!=p and tiles[q] in b"FR" and q!=site:continue
            lower=max(1+dist[q],now[kind],1+old[kind] if prev==q and old[kind] is not None else 0)
            limit=2*health if kind else fuel
            next_limit=fuel if kind else 2*health
            if lower<=limit and lower+second<=next_limit:out|=1<<(2*kind+j)
    return out
