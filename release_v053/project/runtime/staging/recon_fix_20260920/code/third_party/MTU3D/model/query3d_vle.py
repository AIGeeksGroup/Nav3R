from copy import copy
from enum import IntEnum
from functools import partial
import torch
import torch.nn as nn

from modules.build import build_module_by_name
from modules.utils import calc_pairwise_locs
from model.build import MODEL_REGISTRY, BaseModel
from optim.utils import no_decay_param_group
from nav3r.integration.mtu3d_ptv3_bridge import append_to_mtu3d_visual_memory


class PromptType(IntEnum):
    """Numerically identical to ``data.datasets.constant.PromptType``."""

    TXT = 1
    IMAGE = 2
    LOC = 3


def pad_sequence(sequence_list, max_len=None, pad=0):
    """Lightweight local copy used by the stage-2 inference-only path."""

    lengths = [tensor.shape[0] for tensor in sequence_list]
    max_len = max(lengths) if max_len is None else max_len
    shape = [len(sequence_list), max_len] + list(sequence_list[0].shape[1:])
    output = torch.full(
        shape,
        fill_value=pad,
        dtype=sequence_list[0].dtype,
        device=sequence_list[0].device,
    )
    for index, tensor in enumerate(sequence_list):
        output[index, : tensor.shape[0]] = tensor
    return output
        
@MODEL_REGISTRY.register()
class Query3DVLE(BaseModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        # record parameters
        self.cfg = cfg
        self.memories = cfg.model.memories
        self.heads = cfg.model.heads
        self.inputs = self.memories[:]
        self.pairwise_rel_type = self.cfg.model.obj_loc.pairwise_rel_type
        self.spatial_dim = self.cfg.model.obj_loc.spatial_dim
        self.num_heads = self.cfg.model.unified_encoder.args.num_attention_heads
        # build prompt type
        self.prompt_types = ['txt', 'loc', 'image']
        # build feature encoder
        for input in self.inputs:
            if input == 'prompt':
                for prompt_type in self.prompt_types: # only text prompt for now
                    if prompt_type == 'loc':
                        continue
                    encoder = prompt_type + '_encoder'
                    setattr(self, encoder, build_module_by_name(cfg.model.get(encoder)))
            else:
                encoder = input + '_encoder'
                setattr(self, encoder, build_module_by_name(cfg.model.get(encoder)))
        # build location encoder
        dim_loc = self.cfg.model.obj_loc.dim_loc
        hidden_size = self.cfg.model.hidden_size
        self.dim_loc = dim_loc
        self.hidden_size = hidden_size
        self.coord_encoder = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.box_encoder = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        # build unified encoder    
        self.unified_encoder = build_module_by_name(self.cfg.model.unified_encoder)
        # build task head
        for head in self.heads:
            head = head + '_head'
            setattr(self, head, build_module_by_name(cfg.model.get(head)))
        # build obj frontier embedding
        self.frontier_embedding = nn.Embedding(2, self.hidden_size)
        
    def prompt_encoder(self, data_dict):
        prompt = data_dict['prompt']
        prompt_pad_masks = data_dict['prompt_pad_masks']
        prompt_type = data_dict['prompt_type']
        prompt_feat = torch.zeros(prompt_pad_masks.shape + (self.hidden_size,), device=prompt_pad_masks.device)
        for type in self.prompt_types:
            # get idx
            idx = prompt_type == getattr(PromptType, type.upper())
            if idx.sum() == 0:
                continue
            input = []
            for i in range(len(prompt)):
                if idx[i]:
                    input.append(prompt[i])
            mask = prompt_pad_masks[idx]
            # encode
            if type == 'txt':
                input = pad_sequence(input, pad=0)
                encoder = self.txt_encoder
                feat = encoder(input.long(), mask)
            elif type == 'loc':
                loc_prompts = input[:, :self.dim_loc]
                if self.dim_loc > 3:
                    feat = self.coord_encoder(loc_prompts[:, :3]).unsqueeze(1) + self.box_encoder(loc_prompts[:, 3:6]).unsqueeze(1)
                else:
                    feat = self.coord_encoder(loc_prompts[:, :3].unsqueeze(1), input_range=[data_dict['coord_min'][idx], data_dict['coord_max'][idx]])
                mask[:, 1:] = False
            elif type == 'image':
                img_prompts = torch.stack(input).unsqueeze(1)
                feat = self.image_encoder(img_prompts)
                mask[:, 1:] = False
            else:
                raise NotImplementedError(f'{type} is not implemented')
            # put back to orignal prompt
            prompt_feat[idx] = feat
            prompt_pad_masks[idx] = mask
        return prompt_feat, prompt_pad_masks.logical_not()
        
    def forward(self, data_dict):
        input_dict = {}
        point_memory_adapter = data_dict.get('nav3r_point_memory_adapter')
        point_memory = data_dict.get('nav3r_point_memory')
        if (point_memory_adapter is None) != (point_memory is None):
            raise ValueError(
                'Nav3R independent point-memory adapter and payload must be supplied together'
            )
        # build query
        mask = data_dict['query_pad_masks'].logical_not()
        query_locs = data_dict['query_locs'][:, :, :self.dim_loc]
        query_pos  = self.coord_encoder(query_locs[:, :, :3]) + self.box_encoder(query_locs[:, :, 3:6])
        feat = torch.zeros_like(query_pos)
        real_obj_pad_masks = data_dict['real_obj_pad_masks']
        frontier_emb = self.frontier_embedding(real_obj_pad_masks.long())
        feat += frontier_emb
        pos = query_pos
        input_dict['query'] = (feat, mask, pos)
        # encode fts including point, voxel, image, and prompt
        # the semantics of the attention mask in pytorch (True as masked) is the opposite as Huggingface Transformers (False as masked)  
        fts_locs = data_dict['seg_center']
        fts_pos = self.coord_encoder(fts_locs[:, :, :3]) + self.box_encoder(fts_locs[:, :,  3:6])
        for input in self.inputs:
            feat, mask, pos = None, None, None
            if input == 'prompt':
                feat, mask = self.prompt_encoder(data_dict)
            elif input == 'mv':
                feat = self.mv_encoder(obj_feats = data_dict['mv_seg_fts'])
                mask = data_dict['mv_seg_pad_masks'].logical_not()
                pos = fts_pos
                # Nav3R extension: append PTv3 scene tokens to the existing
                # visual cross-attention memory.  This deliberately reuses the
                # pretrained ``mv`` attention weights, so every original MTU3D
                # checkpoint tensor remains load-compatible and the added
                # projector can be trained independently.
                if 'ptv3_tokens' in data_dict:
                    feat, mask, pos = append_to_mtu3d_visual_memory(
                        feat,
                        mask,
                        pos,
                        point_feat=data_dict['ptv3_tokens'],
                        point_valid=data_dict['ptv3_token_mask'].bool(),
                        point_locs=data_dict['ptv3_token_locs'],
                        coord_encoder=self.coord_encoder,
                        box_encoder=self.box_encoder,
                    )
            elif input == 'vocab':
                feat = self.vocab_encoder(data_dict['vocab_seg_fts'])
                mask = data_dict['vocab_seg_pad_masks'].logical_not()
                pos = fts_pos
            else:
                raise NotImplementedError(f'{input} is not implemented')
            input_dict[input] = [feat, mask, pos]
        # Expose the exact frozen MTU3D prompt representation for causal cache
        # capture and instruction-conditioned point fusion.  These tensors are
        # forward activations, not checkpoint state, and the original query
        # path below consumes the same ``input_dict`` unchanged.  Prompt masks
        # use PyTorch semantics (True is padding), hence the inverse validity.
        data_dict['mtu3d_goal_tokens'] = input_dict['prompt'][0]
        data_dict['mtu3d_goal_valid'] = input_dict['prompt'][1].logical_not()
        if point_memory_adapter is not None:
            # Independent memory: these private entries are consumed only by
            # QueryMaskEncoder at explicitly configured layers. They are never
            # appended to ``mv`` and are ignored by the original memory loop.
            # The encoded prompt is attached here, after the ordinary frozen
            # MTU3D prompt encoder.  Candidate-local PTv3 attention can therefore
            # be goal conditioned without a second language model or target
            # coordinates.  The payload is per-forward and is not checkpoint
            # state, so original MTU3D weights remain strictly load-compatible.
            point_memory = dict(point_memory)
            point_memory['goal_tokens'] = data_dict['mtu3d_goal_tokens']
            point_memory['goal_valid'] = data_dict['mtu3d_goal_valid']
            input_dict['_nav3r_point_memory_adapter'] = point_memory_adapter
            input_dict['_nav3r_point_memory'] = point_memory
        mask_head_partial = None
        # generate features for spatial attention
        if self.unified_encoder.spatial_selfattn:
            pairwise_locs = calc_pairwise_locs(query_locs[:, :, :3], None, 
                                           pairwise_rel_type=self.pairwise_rel_type, spatial_dist_norm=True,
                                           spatial_dim=self.spatial_dim)
        else:
            pairwise_locs = None
            
        # unified encoding                           
        query, predictions_score, predictions_class, predictions_mask, predictions_box = self.unified_encoder(input_dict, pairwise_locs, mask_head_partial)
        # Expose the frozen, prompt-conditioned candidate representation to
        # Nav3R's external point adapter.  This is an auxiliary output only;
        # no original MTU3D parameter or checkpoint tensor is changed.
        data_dict['mtu3d_query_features'] = query
        
        # task head
        for head in self.heads:
            if head == 'ground':
                inputs = [query, data_dict['query_pad_masks']]
                label = data_dict["tgt_object_id"]
                logits = getattr(self, head + '_head')(*inputs)
                data_dict[head + '_logits'] = logits
                data_dict['og3d_logits'] = logits
                data_dict[head + '_label'] = label
            elif head == 'query_cls':
                label = data_dict["obj_labels"]
                logits = getattr(self, head + '_head')(query)
                data_dict[head + '_logits'] = logits
                data_dict[head + '_label'] = label
            elif head == 'decision':
                label = data_dict['decision_label']
                logits = getattr(self, head + '_head')(query, data_dict['query_pad_masks'])
                data_dict[head + '_logits'] = logits
                data_dict[head + '_label'] = label
            else:
                raise NotImplementedError(f"Unknow head type: {head}")
       
        return data_dict

    def get_opt_params(self):
        def get_lr(cfg, default_lr):
            return default_lr if cfg is None or cfg.get("lr") is None else cfg.get("lr")

        optimizer_grouped_parameters = []
        for name, module in self._modules.items():
            module_cfg = self.cfg.model.get(name)
            lr = get_lr(module_cfg, self.cfg.solver.lr)
            if lr != self.cfg.solver.lr:
                print(f"Change lr from default {self.cfg.solver.lr} to {lr} for {name} module.")
            optimizer_grouped_parameters += no_decay_param_group(module.named_parameters(), lr, name=name)

        optimized_parameters = [p for group in optimizer_grouped_parameters for p in group['params']]
        assert len(optimized_parameters) == len(list(self.parameters())), "Some parameters are not optimized!"
        return optimizer_grouped_parameters
        
