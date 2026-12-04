"""Public dependency subset: function bodies copied from the project helper.
Only functions needed by the included replacement study are distributed.
The historical study still requires separate authorized data and provenance.
"""
import torch

def require(ok,message):
    if not ok:raise ValueError(message)


def scaled_update(model,optimizer,scaler,closure,device_ids,max_retries=8):
    """Retry a skipped update with identical input/RNG/buffers and current LR.

    GradScaler.step does not call optimizer.step when nonfinite gradients are
    detected. Only scale is reduced. Restore CPU/CUDA stochastic streams and
    buffers before retrying; successful forward advances them exactly once.
    At most8 retries follow the first attempt. Wall time includes all attempts.
    """
    require(type(max_retries) is int and 0<=max_retries<=8,'At most8 retries required')
    cpu_rng=torch.random.get_rng_state().clone()
    cuda_rng={d:torch.cuda.get_rng_state(d).clone() for d in device_ids}
    buffers={n:b.detach().clone() for n,b in model.named_buffers()}
    scale_events=[]
    def restore():
        torch.random.set_rng_state(cpu_rng)
        for d,state in cuda_rng.items():torch.cuda.set_rng_state(state,d)
        with torch.no_grad():
            for n,b in model.named_buffers():b.copy_(buffers[n])
    for retry in range(max_retries+1):
        if retry:restore()
        optimizer.zero_grad(set_to_none=True)
        loss=closure();require(bool(torch.isfinite(loss)),'Nonfinite objective cannot be repaired by loss scaling')
        old_scale=float(scaler.get_scale())
        scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
        new_scale=float(scaler.get_scale());success=new_scale>=old_scale
        scale_events.append({'attempt':retry,'scale_before':old_scale,'scale_after':new_scale,'success':success})
        if success:return loss.detach(),{'attempts':retry+1,'skipped_attempts':retry,'retries':retry,'scale_events':scale_events}
    restore();optimizer.zero_grad(set_to_none=True)
    raise ValueError('AMP update failed after first attempt plus8 same-batch retries: '+str(scale_events))

