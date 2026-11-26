"""Small real sbi runtime check on synthetic arrays; never scientific evidence."""
from common import *
from train import check_environment,make_net,weighted_nll

if __name__=='__main__':
    torch,versions=check_environment();torch.set_num_threads(1);torch.manual_seed(42)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import io
    fig,ax=plt.subplots();ax.plot([0,1],[0,1]);buf=io.BytesIO();fig.savefig(buf,format='png');plt.close(fig)
    if not buf.getvalue().startswith(b'\x89PNG'):raise RuntimeError('Matplotlib cannot render PNG')
    results=[]
    for dim in (4,7):
        theta=torch.rand(32,28);x=torch.randn(32,dim);w=torch.linspace(1,2,32)
        net,record=make_net(torch,dim,theta,x)
        optimizer=torch.optim.Adam(net.parameters(),lr=.0005)
        loss=weighted_nll(net.log_prob(theta,context=x),w);loss.backward();optimizer.step()
        if not any(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in net.parameters()):
            raise RuntimeError('no finite gradient')
        if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite loss')
        # Full training checkpoint restores both predictions and optimizer state.
        saved=io.BytesIO();torch.save({'net':net.state_dict(),'optimizer':optimizer.state_dict()},saved);saved.seek(0)
        state=torch.load(saved,weights_only=False);net.load_state_dict(state['net']);optimizer.load_state_dict(state['optimizer'])
        with torch.no_grad():
            if not torch.isfinite(net.log_prob(theta,context=x)).all():raise RuntimeError('invalid resumed network')
        results.append({'dim':dim,'finite_loss':bool(torch.isfinite(loss)), 'architecture':record,'optimizer_step_and_checkpoint':True})
    print(json.dumps({'synthetic_only':True,'versions':versions,'results':results},indent=2))
