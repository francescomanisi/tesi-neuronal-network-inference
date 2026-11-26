import traceback
from pathlib import Path
from recovery_base import write

class ExceptionRecorder:
    """Trace only the original runner frame; no function replacement or RNG calls."""
    def __init__(self,runner,folder):self.code=runner.__code__;self.folder=Path(folder);self.count=0
    def __call__(self,frame,event,arg):
        if frame.f_code is not self.code:return None
        try:
            if event=='call':
                params=frame.f_locals.get('params_dict',{});net=params.get('params_net',{});sett=params.get('params_settings',{})
                context={k:repr(net.get(k)) for k in ['N_pop','exc_prop','n_clusters','clusters_per_neuron']}
                context.update(record_defs=repr(sett.get('record_defs')),random_seed=repr(sett.get('random_seed')),batch_seed=repr(sett.get('batch_seed')))
                if 'N_pop' in net and 'exc_prop' in net:context.update(N_exc=int(net['N_pop']*net['exc_prop']),N_inh=int(net['N_pop']*(1-net['exc_prop'])))
                write(self.folder/'MONITOR_CONTEXT.json',context)
            if event=='exception':
                self.count+=1;name='SWALLOWED_EXCEPTION_%02d.txt'%self.count
                text=''.join(traceback.format_exception(*arg,chain=True))
                (self.folder/name).write_text(text,encoding='utf-8',newline='\n')
                (self.folder/'SWALLOWED_EXCEPTION.txt').write_text(text,encoding='utf-8',newline='\n')
                write(self.folder/'CAPTURED.json',dict(count=self.count,last_traceback='SWALLOWED_EXCEPTION.txt',event_file=name,type=arg[0].__name__,message=str(arg[1])))
        except Exception:
            (self.folder/'TRACER_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        return self
