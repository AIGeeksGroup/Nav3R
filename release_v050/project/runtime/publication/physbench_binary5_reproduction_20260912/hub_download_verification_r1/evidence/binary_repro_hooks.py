"""Read-only observers for training provenance; no changed gradients or objectives."""
import hashlib
import json
from pathlib import Path
import time
import torch
from lightning import Callback
from safetensors import safe_open

def tensor_sha(tensor):
    array=tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(array)).hexdigest()

class AuditCallback(Callback):
    def __init__(self,output,expected_steps):
        super().__init__()
        self.output=Path(output)
        self.expected_steps=expected_steps
        self.rows=[]
        self.grad_steps=0
        self.frozen_before={}
        self.trainable_before={}
        self.trainable_names=[]

    def on_fit_start(self,trainer,pl_module):
        self.started=time.monotonic()
        net=pl_module.net
        assert net.in_chans==5 and net.freeze=='backbone'
        assert pl_module.nav3r_hint_confidence_mode=='binary'
        assert pl_module.nav3r_prior_source=='mvsplat'
        assert not pl_module.nav3r_mvsplat_adaptive_depth
        assert pl_module.nav3r_pose_noise_probability==0.0
        assert pl_module.scheduler_warmup_fraction is None
        assert not pl_module.scheduler_preserve_group_ratios
        assert getattr(net.aggregator,'hint_local_gate',None) is None
        self.trainable_names=[k for k,p in net.named_parameters() if p.requires_grad]
        assert self.trainable_names and all(k.startswith(('aggregator.hint_patch_embed.','aggregator.hint_norm.','aggregator.hint_gate')) for k in self.trainable_names)
        trainables=set(self.trainable_names)
        state=net.state_dict()
        with safe_open(pl_module.pretrained,framework='pt',device='cpu') as original:
            keys=set(original.keys())
            # Historical Lightning exports include three scalar training counters.
            # They are not STream3R network tensors, and are never loaded into net.
            prefix=next(p for p in ['net.','','model.','module.net.'] if {p+k for k in state}<=keys)
            extra_keys=keys-{prefix+k for k in state}
            assert extra_keys=={'epoch_fraction','train_total_images','train_total_samples'},extra_keys
            mismatches=[]
            for k,value in state.items():
                initial=original.get_tensor(prefix+k)
                assert value.shape==initial.shape,k
                if k!='aggregator.hint_gate' and not torch.equal(value.detach().cpu(),initial):mismatches.append(k)
                (self.trainable_before if k in trainables else self.frozen_before)[k]=tensor_sha(value)
        assert not mismatches,mismatches
        assert abs(float(net.aggregator.hint_gate)-.005)<1e-8
        self.start={'strict_initial_tensor_count':len(state),'initial_prefix':prefix,'non_network_training_counters':sorted(extra_keys),'initial_weight_exact_except_authorized_gate_override':True,
                    'trainable_names':self.trainable_names,'trainable_parameters':sum(p.numel() for p in net.parameters() if p.requires_grad),
                    'total_parameters':sum(p.numel() for p in net.parameters()),'initial_hint_gate':float(net.aggregator.hint_gate),
                    'effective_steps':self.expected_steps}
        (self.output/'initialization_audit.json').write_text(json.dumps(self.start,indent=2)+'\n')

    def on_train_batch_start(self,trainer,pl_module,batch,batch_idx):
        self.current_labels=[list(v['label']) for v in batch]
        self.current_shapes=[list(v['img'].shape) for v in batch]
        assert len(batch)==8 and all(v['img'].shape[0]==1 for v in batch)

    def on_before_backward(self,trainer,pl_module,loss):
        assert torch.isfinite(loss.detach()).all(),'Nonfinite training loss'

    def on_after_backward(self,trainer,pl_module):
        gradients=[p.grad.detach() for p in pl_module.net.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(torch.isfinite(x).all() for x in gradients)
        self.current_grad_norm=float(torch.stack([x.float().norm() for x in gradients]).norm())
        self.grad_steps+=int(self.current_grad_norm>0)

    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        loss=outputs['loss'] if isinstance(outputs,dict) else outputs
        row={'step':trainer.global_step,'batch_index':batch_idx,'loss':float(loss.detach()),
             'grad_norm':self.current_grad_norm,'lr_after_scheduler':trainer.optimizers[0].param_groups[0]['lr'],
             'hint_gate':float(pl_module.net.aggregator.hint_gate),'labels':self.current_labels,'shapes':self.current_shapes}
        self.rows.append(row)
        with (self.output/'training_trace.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

    def on_fit_end(self,trainer,pl_module):
        state=pl_module.net.state_dict()
        changed_frozen=[k for k,h in self.frozen_before.items() if tensor_sha(state[k])!=h]
        changed_trainable=[k for k,h in self.trainable_before.items() if tensor_sha(state[k])!=h]
        out={**self.start,'completed_steps':trainer.global_step,'nonzero_gradient_steps':self.grad_steps,
             'frozen_tensors_changed':changed_frozen,'trainable_tensors_changed':changed_trainable,
             'final_hint_gate':float(pl_module.net.aggregator.hint_gate),
             'max_gpu_memory_mib':torch.cuda.max_memory_allocated()/2**20,
             'elapsed_fit_seconds':time.monotonic()-self.started,
             'checkpoint_path':trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else None}
        out['passed']=not changed_frozen and bool(changed_trainable) and trainer.global_step==self.expected_steps and self.grad_steps>0
        (self.output/'training_integrity_audit.json').write_text(json.dumps(out,indent=2)+'\n')
        assert out['passed'],out
