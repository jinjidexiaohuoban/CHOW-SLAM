import torch
import numpy as np
from typing import Dict

class KeyFrameDatabase(object):
    def __init__(self, config, H, W, num_kf, num_rays_to_save, device) -> None:
        self.config = config
        self.keyframes = {}
        self.device = device
        self.rays = torch.zeros((num_kf, num_rays_to_save, 7))
        self.priorities  = torch.zeros((num_kf,),
                                       dtype=torch.float32)
        self.rsdf_loss = torch.zeros((num_kf,), dtype=torch.float32)
        self.tracking_best_loss = torch.full((num_kf,), float('nan'), dtype=torch.float32)
        self.psnr = torch.zeros((num_kf,), dtype=torch.float32)  # PSNR: 越小越有价值
        self.num_rays_to_save = num_rays_to_save
        # self.frame_ids = None
        self.H = H
        self.W = W
        self.frame_ids: list[int] = [] 

        self.id2slot: Dict[int, int] = {}   # frame_id → slot
        self.valid_len: int = 0             # 已使用槽位数量


    def __len__(self):
        return len(self.frame_ids)
    
    def get_length(self):
        return self.__len__()
    
    def _ensure_capacity(self, min_slots: int):
        cur = self.rays.shape[0]
        if min_slots <= cur:
            return
        new_cap = max(cur * 2, min_slots)  # 成倍扩容
        pad = new_cap - cur

        self.rays = torch.cat([
            self.rays,
            torch.zeros((pad, self.num_rays_to_save, 7),
                        device=self.rays.device, dtype=self.rays.dtype)
        ], dim=0)
        self.priorities = torch.cat([
            self.priorities,
            torch.zeros((pad,), device=self.priorities.device,
                        dtype=self.priorities.dtype)
        ], dim=0)
        self.rsdf_loss = torch.cat([
            self.rsdf_loss,
            torch.zeros((pad,), device=self.rsdf_loss.device,
                        dtype=self.rsdf_loss.dtype)
        ], dim=0)
        self.tracking_best_loss = torch.cat([
            self.tracking_best_loss,
            torch.full((pad,), float('nan'), device=self.tracking_best_loss.device,
                       dtype=self.tracking_best_loss.dtype)
        ], dim=0)
        self.psnr = torch.cat([
            self.psnr,
            torch.zeros((pad,), device=self.psnr.device,
                        dtype=self.psnr.dtype)
        ], dim=0)
    
    def sample_single_keyframe_rays(self, rays, option='random'):
        """Uniformly sample rays for a keyframe, with optional depth filtering."""
        rays_img = rays.reshape(-1, 7)
        total = int(self.num_rays_to_save)
        device = rays_img.device

        if option == 'filter_depth':
            depth = rays_img[:, -1]
            valid_indices = torch.nonzero(
                (depth > 0.0) & (depth <= self.config['cam']['depth_trunc']),
                as_tuple=False,
            ).squeeze(-1)
        elif option == 'random':
            valid_indices = torch.arange(rays_img.shape[0], device=device)
        else:
            raise ValueError(f'Unknown option: {option}')

        if valid_indices.numel() == 0:
            valid_indices = torch.arange(rays_img.shape[0], device=device)
        if valid_indices.numel() >= total:
            indices = valid_indices[
                torch.randperm(valid_indices.numel(), device=device)[:total]
            ]
        else:
            indices = valid_indices[
                torch.randint(0, valid_indices.numel(), (total,), device=device)
            ]
        return rays[:, indices.long()]
    
    def attach_ids(self, frame_ids):
        '''
        Attach the frame ids to list
        '''
        if self.frame_ids is None:
            self.frame_ids = frame_ids
        else:
            self.frame_ids = torch.cat([self.frame_ids, frame_ids], dim=0)
    
    def _append_id(self, frame_id):
        """frame_id: int | 0‑D Tensor"""
        if torch.is_tensor(frame_id):
            frame_id = int(frame_id.item())
        self.frame_ids.append(frame_id)
    
    def add_keyframe(
        self,
        batch,
        priority=None,
        rsdf_loss=None,
        psnr=None,
        filter_depth=False,
        seed=None,
        force=False,
        tracking_best_loss=None,
    ):
        '''
        Add keyframe rays to the keyframe database
        '''
        self.seed = seed

        fid = int(batch['frame_id']) if not torch.is_tensor(batch['frame_id']) \
              else int(batch['frame_id'].item())
        valid_len_before = int(self.valid_len)
        last_fid = int(self.frame_ids[-1]) if len(self.frame_ids) > 0 else -1
        already_exists = fid in self.id2slot
        accepted = False
        reject_reason = None

         # 新增判断：新关键帧的ID必须严格大于上一个关键帧ID
        # 已存在的fid视为更新，不受此限制
        # --------------------------------------------------
        if fid not in self.id2slot and len(self.frame_ids) > 0:
            if fid <= last_fid:
                # raise ValueError(
                #     f"New keyframe id must be larger than the last keyframe id, "
                #     f"but got fid={fid}, last_fid={last_fid}"
                # )
                print(f"[KeyframeDB] Skip out-of-order keyframe: fid={fid}, last_fid={last_fid}")
                return False



        if fid in self.id2slot:
            print(f"[KeyframeDB] Skip duplicate keyframe: fid={fid}")
            return False
        else:
            slot = self.valid_len
            self.id2slot[fid] = slot
            self.frame_ids.append(fid)
            self.valid_len += 1
            accepted = True

        # 2) 扩容（关键：避免 index out of bounds）
        self._ensure_capacity(slot + 1)

        rays_all = torch.cat([batch['direction'], batch['rgb'], batch['depth'][..., None]], dim=-1)
        rays_all = rays_all.reshape(1, -1, rays_all.shape[-1])
        rays_sampled = self.sample_single_keyframe_rays(
            rays_all,
            option='filter_depth' if filter_depth else 'random',
        )

        # if not isinstance(batch['frame_id'], torch.Tensor):
        #     batch['frame_id'] = torch.tensor([batch['frame_id']])
        
        # frame_id = batch["frame_id"]

        # # self.attach_ids(batch['frame_id'])
        # self._append_id(frame_id)

        # slot = len(self.frame_ids) - 1 
        
        if priority == None: 
            priority = 0     

        if rsdf_loss == None:
            rsdf_loss = 0
        
        if psnr == None:
            psnr = 100.0  # 默认高PSNR（表示质量好，不需要优先训练）

        if tracking_best_loss is None or not np.isfinite(float(tracking_best_loss)):
            tracking_best_loss = float('nan')

        # # Store the rays
        # self.rays[len(self.frame_ids)-1] = rays
        # 4) 存储
        self.rays[slot]       = rays_sampled
        self.priorities[slot] = float(priority)
        self.rsdf_loss[slot] = float(rsdf_loss)
        self.tracking_best_loss[slot] = float(tracking_best_loss)
        self.psnr[slot] = float(psnr)
        # print("frame_ids:",self.frame_ids)
        return True
    

    def sample_global_rays(self, bs, cur_frame_id, kf_slots=None):
        del cur_frame_id
        num_kf = len(self.frame_ids)
        if num_kf == 0:
            raise RuntimeError('Cannot sample rays from an empty keyframe database.')

        if kf_slots is None:
            active_slots = torch.arange(num_kf, dtype=torch.long)
        else:
            active_slots = torch.as_tensor(kf_slots, dtype=torch.long).detach().cpu()
            active_slots = torch.unique(
                active_slots[(active_slots >= 0) & (active_slots < num_kf)],
                sorted=True,
            )
            if active_slots.numel() == 0:
                active_slots = torch.arange(num_kf, dtype=torch.long)

        rays_flat = self.rays[active_slots].reshape(-1, 7)
        ray_indices = torch.randint(
            0, rays_flat.shape[0], (int(bs),), device=rays_flat.device
        )
        sample_rays = rays_flat[ray_indices]
        local_slots = ray_indices // self.num_rays_to_save
        kf_idx = active_slots.to(ray_indices.device)[local_slots]
        frame_ids = torch.as_tensor(
            self.frame_ids, dtype=torch.long, device=ray_indices.device
        )[kf_idx]
        return sample_rays, kf_idx, frame_ids
