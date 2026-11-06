

import gc
import os
import numpy as np
import torch
from torch_scatter import scatter_mean
from transformers import AutoModel, AutoImageProcessor, AutoTokenizer
import cv2
try:
    from ultralytics import FastSAM
except ModuleNotFoundError as ultralytics_error:
    if ultralytics_error.name != "ultralytics":
        raise
    try:
        from fastsam import FastSAM
    except ModuleNotFoundError as fastsam_error:
        if fastsam_error.name != "fastsam":
            raise
        from FastSAM.fastsam import FastSAM
from data.datasets.constant import PromptType
from model.embodied_pq3d_instseg import EmbodiedPQ3DInstSegModel
from model.query3d_vle import Query3DVLE
import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
import torch.nn.functional as F
import MinkowskiEngine as ME
from data.data_utils import pad_sequence
from torch.utils.data import default_collate
from merge_utils import RepresentationManager
import time

from model.query3d_vle import Query3DVLE


def rotation_matrix(rotation):
    """Return a 3x3 matrix for either Habitat quaternions or matrices."""
    value = np.asarray(rotation)
    if value.shape == (3, 3):
        return value.astype(np.float64, copy=False)
    real = float(rotation.real)
    imag = np.asarray(rotation.imag, dtype=np.float64)
    x, y, z = imag
    norm = real * real + float(imag @ imag)
    if norm <= np.finfo(np.float64).eps:
        return np.eye(3, dtype=np.float64)
    scale = 2.0 / norm
    return np.asarray(
        [
            [1.0 - scale * (y * y + z * z), scale * (x * y - z * real), scale * (x * z + y * real)],
            [scale * (x * y + z * real), 1.0 - scale * (x * x + z * z), scale * (y * z - x * real)],
            [scale * (x * z - y * real), scale * (y * z + x * real), 1.0 - scale * (x * x + y * y)],
        ],
        dtype=np.float64,
    )

def timeit(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()  # 记录开始时间
        result = func(*args, **kwargs)
        end_time = time.time()  # 记录结束时间
        print(f"Function {func.__name__} took {end_time - start_time:.4f} seconds")
        return result
    return wrapper

def make_intrinsic_hfov(hfov, height_over_width):
    """Build MTU3D's normalized intrinsic from horizontal FOV.

    ``convert_from_uvd`` uses independently normalized ``[-1, 1]`` pixel
    coordinates.  The vertical focal term is therefore ``fx * width/height``;
    the upstream helper expresses that as ``fx / (height/width)``.
    """
    intrinsic = np.eye(4)
    hfov = np.radians(hfov)
    intrinsic[0][0] = 1 / np.tan(hfov / 2.0)
    intrinsic[1][1] = 1 / np.tan(hfov / 2.0) / height_over_width
    return intrinsic

def format_result(result):
    annotations = []
    # FastSAM legitimately returns ``masks=None`` for frames in which it does
    # not find a region.  Treat that as an empty observation instead of
    # crashing the whole online episode.  The caller already supports empty
    # per-view masks and can reuse the accumulated MTU3D memory.
    masks = getattr(result, 'masks', None)
    boxes = getattr(result, 'boxes', None)
    if masks is None or getattr(masks, 'data', None) is None:
        return annotations
    if boxes is None or getattr(boxes, 'data', None) is None:
        return annotations
    n = min(len(masks.data), len(boxes.data))
    for i in range(n):
        annotation = {}
        mask = masks.data[i] == 1.0

        annotation['id'] = i
        annotation['segmentation'] = mask.cpu().numpy()
        annotation['bbox'] = boxes.data[i]
        annotation['score'] = boxes.conf[i]
        annotation['area'] = annotation['segmentation'].sum()
        annotations.append(annotation)
    return annotations

def random_sampling(pc, num_sample, replace=None, return_choices=False):
    """ Input is NxC, output is num_samplexC
    """
    if replace is None: replace = (pc.shape[0]<num_sample)
    choices = np.random.choice(pc.shape[0], num_sample, replace=replace)
    if return_choices:
        return pc[choices], choices
    else:
        return pc[choices]
    
def convert_from_uvd(u, v, depth, intr, pose):
    z = depth / 1000.0

    u = np.expand_dims(u, axis=0)
    v = np.expand_dims(v, axis=0)
    padding = np.ones_like(u)
    # padding = -padding
    
    uv = np.concatenate([u,v,-padding], axis=0) * np.expand_dims(z,axis=0)
    xyz = (np.linalg.inv(intr[:3,:3]) @ uv) 
    xyz = np.concatenate([xyz,padding], axis=0)
    xyz = pose @ xyz
    xyz[:3,:] /= xyz[3,:] 
    # import pdb; pdb.set_trace()
    return xyz[:3, :].T

def average_pooling_by_group(img_feat, idxs, grid_idxs, valid_cnt):
    # Get max group ids
    group_ids = torch.from_numpy(idxs).cuda()
    grid = torch.from_numpy(grid_idxs).to(img_feat.dtype).cuda()
    num_groups = torch.max(group_ids) + 1

    img_feat = img_feat.unsqueeze(0)
    feat = F.grid_sample(img_feat, grid[:valid_cnt].unsqueeze(1).unsqueeze(0), mode='bilinear', align_corners=True)
    feat = feat.squeeze(0).squeeze(-1).transpose(0, 1).contiguous()

    # Create a tensor to accumulate the sum of values for each group
    pooled_matrix = torch.zeros(num_groups, feat.size(1), device=feat.device, dtype=feat.dtype)

    # Scatter the matrix rows into the pooled matrix based on group ids
    pooled_matrix.index_add_(0, group_ids, feat)

    # Count the number of elements in each group
    group_counts = torch.bincount(group_ids, minlength=num_groups).float()

    group_counts = torch.where(group_counts == 0, torch.ones_like(group_counts), group_counts)

    # Compute the average by dividing by the counts
    pooled_matrix /= group_counts.unsqueeze(1)

    return pooled_matrix.cpu().numpy()

def stage1_collote_fn(batch):
    new_batch = {}

    # sparse collate voxel features
    input_dict = {
        "coords": [sample.pop('voxel_coordinates') for sample in batch], 
        "feats": [sample.pop('voxel_features') for sample in batch],
    }
    voxel_coordinates, voxel_features = ME.utils.sparse_collate(**input_dict, dtype=torch.int32)
    new_batch['voxel_coordinates'] = voxel_coordinates
    new_batch['voxel_features'] = voxel_features
            
    # list collate
    list_keys = ['voxel2segment', 'coordinates', 'voxel_to_full_maps', 'segment_to_full_maps', 'raw_coordinates', 'instance_ids', 'instance_labels', 'instance_boxes', 'instance_ids_ori', 'full_masks', 'segment_masks', 'scan_id', 'segment_labels', 'query_selection_ids', 'instance_hm3d_labels', 'instance_hm3d_text_embeds']
    list_keys = [k for k in list_keys if k in batch[0].keys()]
    for k in list_keys:
        new_batch[k] = [sample.pop(k) for sample in batch]
        
    # pad collate
    padding_keys = ['coord_min', 'coord_max', 'obj_center', 'obj_pad_masks', 'seg_center', 'seg_pad_masks', 'seg_point_count', 'query_locs', 'query_pad_masks',
                    'voxel_seg_pad_masks', 'mv_seg_fts', 'mv_seg_pad_masks', 'pc_seg_fts', 'pc_seg_pad_masks', 'prompt', 'prompt_pad_masks']
    padding_keys =  [k for k in padding_keys if k in batch[0].keys()]
    for k in padding_keys:
        tensors = [sample.pop(k) for sample in batch]
        padded_tensor = pad_sequence(tensors)
        new_batch[k] = padded_tensor
    
    # default collate
    new_batch.update(default_collate(batch))
    return new_batch

def batch_to_cuda(batch):
    for key in batch:
        if isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].cuda()  # Query3DSingleFrame inference
        elif isinstance(batch[key], list) and isinstance(batch[key][0], torch.Tensor):
            batch[key] = [tensor.cuda() for tensor in batch[key]]  # Handle list of tensors  with torch.no_grad():
    return batch

def run_stage1_inference(model, samples):
    """Run Query3D stage 1, or preserve memory when no RGB-D view is valid.

    A Habitat observation window can legitimately contain no view with the
    upstream minimum depth coverage.  MinkowskiEngine cannot collate an empty
    sparse batch.  Returning no new predictions makes the subsequent merge a
    no-op, while stage 2 can still reason over the accumulated object memory
    and the current sensor-derived frontiers.
    """
    if not samples:
        return []
    batch = stage1_collote_fn(samples)
    batch = batch_to_cuda(batch)
    with torch.no_grad():
        stage1_output_data_dict = model(batch)
    pred_dict_list = []
    pred_masks = stage1_output_data_dict['predictions_mask'][-1]
    pred_logits = torch.functional.F.softmax(
        stage1_output_data_dict['predictions_class'][-1], dim=-1
    )
    pred_boxes = stage1_output_data_dict['predictions_box'][-1]
    pred_scores = torch.functional.F.softmax(
        stage1_output_data_dict['predictions_score'][-1], dim=-1
    )[:, :, 1]
    pred_query = stage1_output_data_dict['query_feat']
    pred_embeds = stage1_output_data_dict['openvocab_query_feat']
    query_pad_masks = batch['query_pad_masks']
    voxel2segment = batch['voxel2segment']
    voxel_to_full_maps = batch['voxel_to_full_maps']
    segment_to_full_maps = batch['segment_to_full_maps']
    raw_coordinates = batch['raw_coordinates']
    for bid in range(len(pred_masks)):
        masks = pred_masks[bid].detach().cpu()[
            voxel2segment[bid].cpu()
        ][:, query_pad_masks[bid].cpu()]
        logits = pred_logits[bid].detach().cpu()[
            query_pad_masks[bid].cpu()
        ]
        boxes = pred_boxes[bid].detach().cpu()[
            query_pad_masks[bid].cpu()
        ]
        scores = pred_scores[bid].detach().cpu()[
            query_pad_masks[bid].cpu()
        ]
        query = pred_query[bid].detach().cpu()[
            query_pad_masks[bid].cpu()
        ]
        embeds = pred_embeds[bid].detach().cpu()[
            query_pad_masks[bid].cpu()
        ]
        valid_query_mask = ~torch.isin(
            torch.argmax(logits, dim=-1), torch.tensor([0, 2, 35])
        )
        masks = masks[:, valid_query_mask]
        logits = logits[valid_query_mask][..., :-1]
        boxes = boxes[valid_query_mask]
        scores = scores[valid_query_mask]
        query = query[valid_query_mask]
        embeds = embeds[valid_query_mask]
        if masks.shape[1] == 0:
            continue
        heatmap = masks.float().sigmoid()
        masks = (masks > 0).float()
        mask_scores = (heatmap * masks).sum(0) / (
            masks.sum(0) + 1e-6
        )
        classes = torch.argmax(logits, dim=1)
        masks = masks.detach().cpu()[voxel_to_full_maps[bid].cpu()]
        masks = scatter_mean(
            masks, segment_to_full_maps[bid].cpu(), dim=0
        )
        masks = (masks > 0.5).float()
        masks = masks.detach().cpu()[
            segment_to_full_maps[bid].cpu()
        ]
        pred_dict_list.append(
            {
                'point_cloud': raw_coordinates[bid],
                'pred_masks': masks.numpy(),
                'pred_classes': classes.numpy(),
                'pred_boxes': boxes.numpy(),
                'pred_scores': scores.numpy(),
                'pred_mask_scores': mask_scores.numpy(),
                'pred_feats': query.numpy(),
                'open_vocab_feats': embeds.numpy(),
            }
        )
    return pred_dict_list

class PQ3DModel:
    def __init__(
        self,
        stage1_dir,
        stage2_dir,
        min_decision_num=None,
        fastsam_checkpoint=None,
        stage2_runner=None,
    ):
        # get four models, sam, dino, pq3d stage1, pq3d stage2
        # dino
        processor = AutoImageProcessor.from_pretrained('facebook/dinov2-large')
        model = AutoModel.from_pretrained('facebook/dinov2-large').cuda()
        model.eval()
        img_backbone = [processor, model]
        self.image_backbone = img_backbone
        # sam
        fastsam_checkpoint = (
            fastsam_checkpoint
            if fastsam_checkpoint is not None
            else './hm3d-online/FastSAM/FastSAM-x.pt'
        )
        mask_generator = FastSAM(fastsam_checkpoint)
        self.mask_generator = mask_generator
        # pq3d stage1
        config_path = "../configs/embodied-pq3d-final"
        config_name = "embodied_scan_instseg.yaml"
        GlobalHydra.instance().clear() 
        hydra.initialize(config_path=config_path)
        cfg = hydra.compose(config_name=config_name)
        self.pq3d_stage1 = EmbodiedPQ3DInstSegModel(cfg)
        self.pq3d_stage1.load_state_dict(torch.load(os.path.join(stage1_dir, 'pytorch_model.bin'), map_location='cpu'))
        self.pq3d_stage1.eval()
        self.pq3d_stage1.cuda()
        # merge manager
        self.representation_manager = RepresentationManager()
        # pq3d stage2
        config_path = "../configs/embodied-pq3d-final"
        config_name = "embodied_vle.yaml"
        GlobalHydra.instance().clear() 
        hydra.initialize(config_path=config_path)
        cfg = hydra.compose(config_name=config_name)
        self.pq3d_stage2 = Query3DVLE(cfg)
        self.pq3d_stage2.load_state_dict(torch.load(os.path.join(stage2_dir, 'pytorch_model.bin'), map_location='cpu'), strict=False)
        self.pq3d_stage2.eval()
        self.pq3d_stage2.cuda()
        self.tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        # decision params
        self.frontier_selection_mode = 'model'
        self.min_decision_num = min_decision_num if min_decision_num is not None else 3
        # Optional Nav3R hook. With no hook this remains the frozen MTU3D
        # baseline; with a hook the exact online stage-2 batch can be fused
        # with the released zplusm/Sonata adapter.
        self.stage2_runner = stage2_runner
    
    def reset(self):
        self.representation_manager.reset()
        
    def decision(
        self,
        color_list,
        depth_list,
        agent_state_list,
        frontier_waypoints,
        sentence,
        decision_num,
        image_feat=None,
        return_details=False,
    ):
        torch.cuda.empty_cache()
        gc.collect()  
        torch.cuda.ipc_collect()
        batch_size = 6
        # get image feature
        FEAT_DIM = 1024
        processer = self.image_backbone[0]
        image_backbone = self.image_backbone[1]
        img_feats_list = []
        for i in range(0, len(color_list), batch_size):
            batch_colors = color_list[i:i + batch_size]
            image_inputs = processer(batch_colors, return_tensors="pt").to(image_backbone.device)
            with torch.no_grad():
                outputs = image_backbone(**image_inputs)
            img_feats = outputs.last_hidden_state.detach()
            img_feats = img_feats[:, 1:, :]
            img_feats = img_feats.reshape(-1, 16, 16, FEAT_DIM)
            img_feats = img_feats.permute(0, 3, 1, 2)
            img_feats_list.append(img_feats)
        img_feats = torch.cat(img_feats_list, dim=0)
        torch.cuda.empty_cache()
        # get sam result
        everything_result = self.mask_generator(color_list, device='cuda', retina_masks=True, imgsz=640, conf=0.1, iou=0.9,)
        # process to esam format, points, superpoints, img_feat
        points_list = []
        super_points_list = []
        img_feat_list = []
        for idx, (color, depth, agent_state) in enumerate(zip(color_list, depth_list, agent_state_list)):
            # get image feat
            img_feat = img_feats[idx]
            # get sam result, group_ids
            try:
                masks = format_result(everything_result[idx])
            except:
                everything_result = self.mask_generator(color, device='cuda', retina_masks=True, imgsz=640, conf=0.1, iou=0.7,)
                masks = format_result(everything_result[0])
            masks = sorted(masks, key=(lambda x: x['area']), reverse=True)
            depth_height, depth_width = depth.shape[:2]
            point_color = color
            if color.shape[:2] != (depth_height, depth_width):
                point_color = cv2.resize(
                    color,
                    (depth_width, depth_height),
                    interpolation=cv2.INTER_LINEAR,
                )
            group_ids = np.full((depth_height, depth_width), -1, dtype=int)
            num_masks = len(masks)
            group_counter = 0
            for i in range(num_masks):
                mask_now = masks[i]["segmentation"]
                if mask_now.shape != group_ids.shape:
                    mask_now = cv2.resize(
                        mask_now.astype(np.uint8),
                        (depth_width, depth_height),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                group_ids[mask_now] = group_counter
                group_counter += 1
            # get pose and intrinsic
            sensor_state = agent_state.sensor_states['color_sensor']
            sensor_rot = rotation_matrix(sensor_state.rotation)
            sensor_pos = sensor_state.position
            pose_mat = np.eye(4)
            pose_mat[:3, :3] = sensor_rot
            pose_mat[:3, 3] = sensor_pos
            # convert depth to point cloud
            depth = depth * 1000
            # get grid_idx, and ww_ind, hh_ind
            height, width = depth.shape[:2]
            # The online bridge is shared by ObjectNav (42-degree HFOV) and
            # VLN-CE (90-degree HFOV).  Keep ObjectNav as the backwards-
            # compatible default while letting the worker declare the actual
            # simulator sensor contract.  The aspect term is derived from the
            # observation itself, so square and portrait cameras are both
            # reconstructed without a hard-coded legacy ratio.
            sensor_hfov = float(os.environ.get("MTU3D_SENSOR_HFOV_DEGREES", "42"))
            intrinsic = make_intrinsic_hfov(sensor_hfov, height / width)
            grid_idx = np.stack(np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height)), axis=-1)
            w_ind = np.linspace(-1, 1, width)
            h_ind = np.linspace(1, -1, height)
            ww_ind, hh_ind = np.meshgrid(w_ind, h_ind)
            # reshape
            ww_ind = ww_ind.reshape(-1)
            hh_ind = hh_ind.reshape(-1)
            depth = depth.reshape(-1)
            group_ids = group_ids.reshape(-1)
            color = point_color.reshape(-1, 3)
            grid_idx = grid_idx.reshape(-1, 2)
            # filter out invalid depth
            valid = np.where(depth > 0)[0]
            invalid_ratio = round((1 - 1.0 * len(valid) / (width * height)) * 100, 2)
            if invalid_ratio > 50:
                continue
            ww_ind = ww_ind[valid]
            hh_ind = hh_ind[valid]
            depth = depth[valid]
            group_ids = group_ids[valid]
            rgb = color[valid]
            grid_idx = grid_idx[valid]
            # get point cloud
            xyz = convert_from_uvd(ww_ind, hh_ind, depth, intrinsic, pose_mat)
            xyz = np.concatenate([xyz, rgb], axis=-1)
            xyz_all = np.concatenate([xyz, group_ids.reshape(-1,1), grid_idx], axis=-1)
            valid_cnt = len(xyz_all)
            # downsample
            if len(xyz_all) >= 20000:
                xyz_all = random_sampling(xyz_all, 20000)
                valid_cnt = 20000
            assert valid_cnt > 1000
            xyz, group_ids, grid_idx = xyz_all[:, :6], xyz_all[:, 6], xyz_all[:, 7:]
            # assign points without group
            points_without_seg = xyz[group_ids == -1]
            if len(points_without_seg) > 0:
                if len(points_without_seg) < 20:
                    other_ins = np.zeros(len(points_without_seg), dtype=np.int64) + group_ids.max() + 1
                else:
                    # Deterministic spatial grouping for pixels FastSAM leaves
                    # unassigned.  This avoids a heavyweight sklearn runtime
                    # dependency without changing any learned MTU3D weights.
                    spatial_bins = np.floor(points_without_seg[:, :3] / 0.25).astype(np.int64)
                    _, other_ins = np.unique(spatial_bins, axis=0, return_inverse=True)
                    other_ins = (other_ins % 20) + int(group_ids.max()) + 1
                group_ids[group_ids == -1] = other_ins
            # make group ids continuous
            unique_ids = np.unique(group_ids)
            new_group_ids = np.zeros_like(group_ids)
            for i, ids in enumerate(unique_ids):
                new_group_ids[group_ids == ids] = i
            group_ids = new_group_ids
            group_ids = group_ids.astype(np.int64)
            # pool image feature
            pooled_feat = average_pooling_by_group(img_feat, group_ids, grid_idx, valid_cnt)
            # add to list
            points_list.append(xyz.astype(np.float32))
            super_points_list.append(group_ids.astype(np.int64))
            img_feat_list.append(pooled_feat)
        torch.cuda.empty_cache()
        # pq3d stage1
        # Process img_feat_list, points_list, super_points_list to batched input for Query3DSingleFrame inference
        batch = []
        for points, super_points, img_feat in zip(points_list, super_points_list, img_feat_list):
            # process points
            coordinates = points[:, :3]
            coordinates[:, [1,2]] = coordinates[:, [2,1]] # swap y,z
            # process colors
            color = points[:, 3:]
            color_mean = np.asarray(
                [0.47793125906962, 0.4303257521323044, 0.3749598901421883],
                dtype=np.float32,
            )
            color_std = np.asarray(
                [0.2834475483823543, 0.27566157565723015, 0.27018971370874995],
                dtype=np.float32,
            )
            color = (color.astype(np.float32) / 255.0 - color_mean) / color_std
            # put points and colors to features
            features = np.hstack((color, coordinates))
            features = torch.from_numpy(features).float()
            coordinates = torch.from_numpy(coordinates).float()
            # process segment
            point2seg_id = super_points
            point2seg_id = torch.from_numpy(point2seg_id).long()
            seg_center = scatter_mean(coordinates, point2seg_id, dim=0)
            # voxelize
            voxel_size= 0.02
            voxel_coordinates = np.floor(coordinates / voxel_size)
            _, unique_map, inverse_map = ME.utils.sparse_quantize(coordinates=voxel_coordinates, return_index=True, return_inverse=True)
            voxel_coordinates = voxel_coordinates[unique_map]
            voxel_features = features[unique_map]
            voxel2seg_id = point2seg_id[unique_map]
            # process image feat
            img_feat = torch.from_numpy(img_feat).float()
            data_dict = {
                # for voxel encoder
                'voxel_coordinates': voxel_coordinates,
                'voxel_features': voxel_features,
                "voxel2segment": voxel2seg_id, # list collate
                'coordinates': voxel_features[:, -3:],
                # raw and mapping
                "raw_coordinates":  np.concatenate([coordinates.numpy(), points[:, 3:6]], axis=1), # list collate, numpy
                "coord_min": coordinates.min(0)[0],
                "coord_max": coordinates.max(0)[0],
                "voxel_to_full_maps": inverse_map, # list collate
                "segment_to_full_maps": point2seg_id, # list collate
                # segment info
                "seg_center": seg_center,
                "seg_pad_masks": torch.ones(len(seg_center), dtype=torch.bool),
                # query info
                'query_locs': seg_center.clone(),
                'query_pad_masks': torch.ones(len(seg_center), dtype=torch.bool),
                'query_selection_ids': torch.arange(len(seg_center)), # list collate
                # image feat
                'mv_seg_fts': img_feat,
                'mv_seg_pad_masks': torch.ones(len(seg_center), dtype=torch.bool),  
            }
            batch.append(data_dict)
        valid_stage1_view_count = len(batch)
        pred_dict_list = run_stage1_inference(self.pq3d_stage1, batch)
        # start to merge
        cumulative_object_count_before_merge = int(
            len(self.representation_manager.object_box)
        )
        self.representation_manager.merge(pred_dict_list)
        torch.cuda.empty_cache()
        # pq3d stage2
        batch = []
        query_feat = self.representation_manager.object_feat
        query_box = self.representation_manager.object_box
        query_scores = self.representation_manager.object_score
        obj_openvocab_feat = self.representation_manager.open_vocab_feat
        frontier_list = [[fw[0], fw[2], fw[1]] for fw in frontier_waypoints]
        # build object
        obj_boxes = torch.from_numpy(query_box).float()
        obj_locs = obj_boxes.clone()
        obj_scores = torch.from_numpy(query_scores).float()
        obj_pad_masks = torch.ones(len(obj_locs), dtype=torch.bool) # N
        real_obj_pad_masks = torch.ones(len(obj_locs), dtype=torch.bool) # N
        # build segment
        seg_center = obj_locs.clone()
        seg_pad_masks = obj_pad_masks.clone()
        mv_seg_fts = torch.from_numpy(query_feat).float()
        mv_seg_pad_masks = obj_pad_masks.clone()
        vocab_seg_fts = torch.from_numpy(obj_openvocab_feat).float()
        vocab_seg_pad_masks = obj_pad_masks.clone()
        # extend object with frontier
        num_frontiers = len(frontier_list)
        if num_frontiers > 0: 
            frontier_centers = torch.tensor([frontier[:3] for frontier in frontier_list])
            frontier_boxes = torch.cat((frontier_centers, torch.zeros(num_frontiers, 3)), dim=1)
            obj_boxes = torch.cat((obj_boxes, frontier_boxes), dim=0)
            obj_scores = torch.cat((obj_scores, torch.ones(num_frontiers)), dim=0)
            obj_locs = torch.cat((obj_locs, frontier_boxes), dim=0)
            obj_pad_masks = torch.cat((obj_pad_masks, torch.ones(num_frontiers, dtype=torch.bool)), dim=0)
            real_obj_pad_masks = torch.cat((real_obj_pad_masks, torch.zeros(num_frontiers, dtype=torch.bool)), dim=0)
        if len(obj_locs) == 0:
            raise RuntimeError(
                "MTU3D produced neither an accumulated object candidate nor "
                "an unvisited sensor-derived frontier"
            )
        # build query
        query_locs = obj_locs.clone()
        query_pad_masks = obj_pad_masks.clone()
        query_scores = obj_scores.clone()
        # build pseudu tgt_object_id and obj_labels
        obj_labels = torch.zeros(len(obj_locs), dtype=torch.long)
        tgt_object_id = torch.LongTensor([])
        # build prompt
        encoded_input = self.tokenizer([sentence], add_special_tokens=True, truncation=True)
        tokenized_txt = encoded_input.input_ids[0]
        prompt = torch.FloatTensor(tokenized_txt)
        prompt_pad_masks = torch.ones((len(tokenized_txt))).bool()
        prompt_type = PromptType.TXT
        # build data_dict
        data_dict = {
            # query
            'query_pad_masks': query_pad_masks,
            'query_locs': query_locs,
            "query_scores": query_scores,
            'real_obj_pad_masks': real_obj_pad_masks,
            # segment
            'seg_center': seg_center,
            'seg_pad_masks': seg_pad_masks,
            'mv_seg_fts': mv_seg_fts,
            'mv_seg_pad_masks': mv_seg_pad_masks,
            'vocab_seg_fts': vocab_seg_fts,
            'vocab_seg_pad_masks': vocab_seg_pad_masks,
            # label
            'obj_labels': obj_labels,
            'tgt_object_id': tgt_object_id,
            'decision_label': 1,
            # prompt
            'prompt': prompt,
            'prompt_pad_masks': prompt_pad_masks,
            'prompt_type': prompt_type,
        }
        # replace with image feat
        if image_feat is not None:
            data_dict['prompt'] = image_feat
            data_dict['prompt_pad_masks'] = torch.ones((1)).bool()
            data_dict['prompt_type'] = PromptType.IMAGE
        # collate
        batch.append(data_dict)
        batch = default_collate(batch)
        batch = batch_to_cuda(batch)
        # stage2 forward
        with torch.no_grad():
            if self.stage2_runner is None:
                stage2_output_data_dict = self.pq3d_stage2(batch)
            else:
                stage2_output_data_dict = self.stage2_runner(
                    batch, agent_state_list[-1]
                )
        # convert output to decision
        decision_logits = stage2_output_data_dict['og3d_logits'].detach().cpu()[0]
        real_obj_pad_masks = stage2_output_data_dict['real_obj_pad_masks'].bool().detach().cpu()[0]
        query_locs = stage2_output_data_dict['query_locs'].detach().cpu()[0]
        obj_frontier_decision_logits = stage2_output_data_dict['decision_logits'][0]
        goto_frontier_probability = obj_frontier_decision_logits.softmax(dim=-1).detach().cpu()[0].item()
        # get real and frontier
        real_object_decision_logits = decision_logits[real_obj_pad_masks]
        frontier_decision_logits = decision_logits[~real_obj_pad_masks]
        real_object_decision_idx = (
            torch.argmax(real_object_decision_logits).item()
            if len(real_object_decision_logits) > 0
            else 0
        )
        if len(frontier_list) > 0:
            frontier_decision_idx = torch.argmax(frontier_decision_logits).item()
        else:
            frontier_decision_idx = 0
        # real_object_decision_prob = real_object_decision_logits[real_object_decision_idx].sigmoid().item()
        # frontier_decision_prob = frontier_decision_logits[frontier_decision_idx].sigmoid().item()
        real_object_locs = query_locs[real_obj_pad_masks]
        frontier_locs = query_locs[~real_obj_pad_masks]
        # get decision
        choose_object = (
            len(real_object_locs) > 0
            and (
                (goto_frontier_probability <= 0.5 and decision_num > self.min_decision_num)
                or len(frontier_list) == 0
            )
        )
        if choose_object:
            is_object_decision = True
            target_position = real_object_locs[real_object_decision_idx].numpy()[:3]
        else:
            is_object_decision = False
            # select frontier with highest probability
            if self.frontier_selection_mode == 'model':
                target_position = frontier_locs[frontier_decision_idx].numpy()[:3]
            # Select frontier closest to agent_state[-1]
            elif self.frontier_selection_mode == 'closest':
                agent_position = np.array([agent_state_list[-1].position[0], agent_state_list[-1].position[2], agent_state_list[-1].position[1]])
                distances = np.linalg.norm(frontier_locs.numpy()[:, :3] - agent_position, axis=1)
                closest_frontier_idx = np.argmin(distances)
                target_position = frontier_locs[closest_frontier_idx].numpy()[:3]
            # Select random frontier
            elif self.frontier_selection_mode == 'random':
                random_frontier_idx = np.random.randint(len(frontier_locs))
                target_position = frontier_locs[random_frontier_idx].numpy()[:3]
        output_agent_frame = bool(
            stage2_output_data_dict.get('_nav3r_agent_frame_output', False)
        )
        if output_agent_frame:
            # Candidate coordinates are model outputs, not official goal
            # coordinates. Convert the selected current-agent waypoint to
            # Habitat world XYZ for the sensor-only local controller.
            state = agent_state_list[-1].sensor_states['color_sensor']
            rotation = rotation_matrix(state.rotation)
            camera_gl = np.asarray(
                [target_position[0], target_position[2], -target_position[1]],
                dtype=np.float32,
            )
            target_position = rotation @ camera_gl + np.asarray(state.position)
        else:
            target_position[[1, 2]] = target_position[[2, 1]]
        if not return_details:
            return target_position, is_object_decision
        details = {
            'is_object_decision': bool(is_object_decision),
            'object_candidate_count': int(real_obj_pad_masks.sum().item()),
            'frontier_candidate_count': int((~real_obj_pad_masks).sum().item()),
            'selected_object_index': (
                int(real_object_decision_idx) if is_object_decision else None
            ),
            'selected_frontier_index': (
                int(frontier_decision_idx) if not is_object_decision else None
            ),
            'frontier_probability': float(goto_frontier_probability),
            'ground_logits': decision_logits.tolist(),
            'decision_logits': obj_frontier_decision_logits.detach().cpu().tolist(),
            # Expose the exact stage-2 candidates for training-data auditing.
            # The online evaluator still receives only the selected waypoint;
            # these arrays contain model candidates, never ObjectNav goals.
            'candidate_locs_mtu3d_xzy': query_locs.tolist(),
            'candidate_locs_habitat_world_xyz': (
                query_locs[:, [0, 2, 1]].tolist()
                if not output_agent_frame
                else None
            ),
            'candidate_real_object_mask': real_obj_pad_masks.tolist(),
            'output_frame': (
                'current_agent_x_right_y_forward_z_up'
                if output_agent_frame
                else 'habitat_world'
            ),
            'input_view_count': int(len(color_list)),
            'valid_stage1_view_count': int(valid_stage1_view_count),
            'empty_stage1_memory_reuse': bool(valid_stage1_view_count == 0),
            'cumulative_object_count_before_merge': (
                cumulative_object_count_before_merge
            ),
            'cumulative_object_count_after_merge': int(len(query_box)),
        }
        for key in (
            'ptv3_fusion_scale',
            'ptv3_semantic_fusion_scale',
            'ptv3_spatial_fusion_scale',
            'ptv3_point_memory_append_enabled',
            'ptv3_independent_point_memory_enabled',
            'ptv3_point_memory_lora_audit',
            'ptv3_point_decision_residual_enabled',
            'ptv3_global_semantic_decision_residual_enabled',
            'ptv3_spatial_query_locs_source',
            'ptv3_candidate_local_enabled',
            'ptv3_candidate_coverage_rate',
            'ptv3_candidate_memory_audit',
            'ptv3_gate_mode',
            'ptv3_global_pool_used_for_fusion',
            'nav3r_adapter_kind',
            'nav3r_spatial_query_locs_source',
            'nav3r_ground_max_abs_delta',
            'nav3r_ground_argmax_equal',
            'nav3r_decision_max_abs_delta',
            'nav3r_decision_argmax_equal',
        ):
            if key not in stage2_output_data_dict:
                continue
            value = stage2_output_data_dict[key]
            if torch.is_tensor(value):
                value = value.detach().cpu()
                value = value.item() if value.numel() == 1 else value.tolist()
            details[key] = value
        return target_position, is_object_decision, details
