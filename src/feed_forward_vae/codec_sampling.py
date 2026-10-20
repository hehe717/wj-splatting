"""Fixed 50% target / 25% source / 25% numeric-random block mixture."""
def sample_batch(targets,sources,mean,std,step,batch=8192):
    import torch
    assert len(targets)==len(sources)==2 and 1<=step<=1000 and batch%8==0
    n=batch//8
    take=lambda values,count:values[torch.randint(len(values),(count,),device=values.device)]
    target=torch.cat([take(v,2*n) for v in targets])
    source=torch.cat([take(v,n) for v in sources])
    random=.5*torch.randn(2*n,707,device=mean.device)
    values=torch.cat([target,source,random*std+mean])
    normalized=torch.cat([(target-mean)/std,(source-mean)/std,random])
    return values,normalized,{'apartment_target':slice(0,2*n),'street_target':slice(2*n,4*n),
                              'apartment_source':slice(4*n,5*n),'street_source':slice(5*n,6*n),'random':slice(6*n,8*n)}
