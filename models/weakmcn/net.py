# coding=utf-8
import torch
import torch.nn as nn
from models.language_encoder import language_encoder
from models.visual_encoder import visual_encoder
from models.weakmcn.head import WeakREChead
from models.network_blocks import MultiScaleFusion, SimpleFusion, GaranAttention
from models.weakmcn.seg_head import REShead
from EfficientSAM.efficient_sam.build_efficient_sam import build_efficient_sam_vitt, build_efficient_sam_vits
from utils.utils import clip_boxes_to_image
import math
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np


class PositionEmbeddingSine(nn.Module):

    def __init__(self, num_pos_feats=384, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, positions):
        y_embed = positions[:, :, 1:] * self.scale
        x_embed = positions[:, :, :1] * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=positions.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / self.num_pos_feats)

        pos_x = x_embed[:, :, :] / dim_t
        pos_y = y_embed[:, :, :] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2)
        return pos


fea_cache = {}


def get_self_attention(module, input, output):
    fea_cache['self_attn'] = output


def downsample_qkv_keep_special(q, k, v,
                                nspec=5, grid_hw=None, out_hw=(13, 13)):
    B, Hh, N, Dh = q.shape
    Nsp = N - nspec


    if grid_hw is None:
        Hs = Ws = int(Nsp ** 0.5 + 1e-6)
        assert Hs * Ws == Nsp, f"space token mismatch: {Nsp} 不是完美方阵，请显式传 grid_hw"
    else:
        Hs, Ws = grid_hw
        assert Hs * Ws == Nsp, f"grid_hw 不匹配：Hs*Ws={Hs * Ws} != Nsp={Nsp}"

    Hout, Wout = out_hw


    q_spec, k_spec, v_spec = q[:, :, :nspec], k[:, :, :nspec], v[:, :, :nspec]
    q_sp, k_sp, v_sp = q[:, :, nspec:], k[:, :, nspec:], v[:, :, nspec:]


    def pool_hw(x):

        x = x.reshape(B, Hh, Hs, Ws, Dh)
        x = x.permute(0, 1, 4, 2, 3).reshape(B * Hh * Dh, 1, Hs, Ws)
        x = F.adaptive_avg_pool2d(x, (Hout, Wout))
        x = x.reshape(B, Hh, Dh, Hout, Wout).permute(0, 1, 3, 4, 2)
        return x.reshape(B, Hh, Hout * Wout, Dh)

    q_ds = pool_hw(q_sp)
    k_ds = pool_hw(k_sp)
    v_ds = pool_hw(v_sp)


    q2 = torch.cat([q_spec, q_ds], dim=2)
    k2 = torch.cat([k_spec, k_ds], dim=2)
    v2 = torch.cat([v_spec, v_ds], dim=2)
    return q2, k2, v2


def process_self_attention(output, batch_size, num_tokens, num_attn_heads, embed_dim,
                           scale, num_global_tokens, ret_self_attn_maps=False, type=None):

    qkv = output.reshape(batch_size, num_tokens, 3, num_attn_heads, embed_dim // num_attn_heads) \
        .permute(2, 0, 3, 1, 4)
    q_raw, k_raw, v_raw = qkv[0], qkv[1], qkv[2]

    if type == 'l':


        q2, k2, v2 = downsample_qkv_keep_special(q_raw, k_raw, v_raw,
                                                 nspec=num_global_tokens,
                                                 grid_hw=None, out_hw=(13, 13))

        attn = (q2 * scale) @ k2.transpose(-2, -1)

        self_attn_maps = attn[:, :, 0, num_global_tokens:]
        self_attn = self_attn_maps.mean(dim=1)
        self_attn = self_attn.softmax(dim=-1)
    else:

        attn = (q_raw * scale) @ k_raw.transpose(-2, -1)
        self_attn_maps = attn[:, :, 0, num_global_tokens:]
        self_attn = self_attn_maps.mean(dim=1)
        self_attn = self_attn.softmax(dim=-1)

    if ret_self_attn_maps:
        return self_attn, self_attn_maps
    else:
        return self_attn


class Net(nn.Module):
    def __init__(self, __C, pretrained_emb, token_size):
        super(Net, self).__init__()
        self.select_num = __C.SELECT_NUM
        self.visualize = False
        self.visual_encoder = visual_encoder(__C).eval()
        self.lang_encoder = language_encoder(__C, pretrained_emb, token_size)
        self.scale_factor_h, self.scale_factor_w = __C.INPUT_SHAPE
        self.num_points = __C.NUM_POINTS

        self.linear_vs = nn.Linear(__C.WREC_DIM, __C.HIDDEN_SIZE)
        self.linear_ts = nn.Linear(512, __C.HIDDEN_SIZE)
        self.head = WeakREChead(__C)
        self.seg_head = REShead(__C.WRES_DIM, __C.INPUT_SHAPE, __C.IOU_THRESH)
        self.multi_scale_manner = MultiScaleFusion(v_planes=(256, 512, 1024), hiden_planes=__C.WREC_DIM, scaled=True)
        self.multi_scale_manner_sup = MultiScaleFusion(v_planes=(__C.WRES_DIM, __C.WRES_DIM, __C.WRES_DIM),
                                                       hiden_planes=__C.WRES_DIM,
                                                       scaled=True)
        self.fusion_manner = nn.ModuleList(
            [
                SimpleFusion(v_planes=__C.WREC_DIM, out_planes=__C.WRES_DIM, q_planes=__C.WREC_DIM),
                SimpleFusion(v_planes=__C.WREC_DIM, out_planes=__C.WRES_DIM, q_planes=__C.WREC_DIM),
                SimpleFusion(v_planes=__C.WREC_DIM, out_planes=__C.WRES_DIM, q_planes=__C.WREC_DIM)
            ]
        )
        self.attention_manner = GaranAttention(768, __C.WRES_DIM)


        if __C.USE_VITS:
            self.efficientsam = build_efficient_sam_vits()
        else:
            self.efficientsam = build_efficient_sam_vitt()
        self.linear_sam_rec = nn.Linear(256, __C.WREC_DIM)
        self.linear_sam_res = nn.Linear(256, __C.WREC_DIM)


        self.dino_model = torch.hub.load(
            './Dino/facebookresearch_dinov2_main',
            'dinov2_vitb14_reg',
            source='local'
        )

        self.dino_transforms = T.Compose([
            T.Resize(364, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(364),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.dino_model.blocks[-1].attn.qkv.register_forward_hook(get_self_attention)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.linear_dino_rec = nn.Linear(768, __C.WREC_DIM)
        self.linear_dino_res = nn.Linear(768, __C.WREC_DIM)

        self.linear_router_rec = nn.Linear(__C.WREC_DIM, 2)
        self.linear_router_res = nn.Linear(__C.WREC_DIM, 2)

        self.linear_yolo_rec = nn.Conv2d(512, 768, 1)
        self.linear_yolo_mid = nn.Conv2d(512, 768, 1)
        self.linear_yolo_res = nn.Conv2d(512, 768, 1)

        self.class_num = __C.CLASS_NUM
        self.pixel_mean = torch.tensor(__C.MEAN).view(-1, 1, 1)
        self.pixel_std = torch.tensor(__C.STD).view(-1, 1, 1)
        self.pos_encoder = PositionEmbeddingSine()

        self.disentangleloss = DisentangledObjectMatchingLoss()

        if __C.VIS_FREEZE:
            self.frozen(self.visual_encoder)
            self.frozen(self.efficientsam)
            self.frozen(self.dino_model)

    def frozen(self, module):
        if getattr(module, 'module', False):
            for child in module.module():
                for param in child.parameters():
                    param.requires_grad = False
        else:
            for param in module.parameters():
                param.requires_grad = False

    def reverse_normalization(self, x):

        original_mean = self.pixel_mean.view(1, 3, 1, 1).to(x.device)
        original_std = self.pixel_std.view(1, 3, 1, 1).to(x.device)

        x_unnormalized = x * original_std + original_mean
        return x_unnormalized

    def generate_masks(self, batched_images, pts_sampled, pts_labels, model):
        batch_size, num_channels, img_H, img_W = batched_images.size()
        pts_sampled = torch.reshape(pts_sampled, [batch_size, 1, -1, 2])
        pts_labels = torch.reshape(pts_labels, [batch_size, 1, -1])
        predicted_logits, predicted_iou = model(
            batched_images,
            pts_sampled,
            pts_labels,
        )

        sorted_ids = torch.argsort(predicted_iou, dim=-1, descending=True)
        predicted_iou = torch.take_along_dim(predicted_iou, sorted_ids, dim=2)
        predicted_logits = torch.take_along_dim(
            predicted_logits, sorted_ids[..., None, None], dim=2
        )

        predict_mask = torch.ge(predicted_logits[:, :, 0, :, :], 0).int()
        return predict_mask.detach()

    def generate_prompts(self, boxes, using_gt=False, point_prompt=False):

        if using_gt:
            boxes[..., 0] = boxes[..., 0] * self.scale_factor_h
            boxes[..., 1] = boxes[..., 1] * self.scale_factor_w
            boxes[..., 2] = boxes[..., 2] * self.scale_factor_h
            boxes[..., 3] = boxes[..., 3] * self.scale_factor_w

        if point_prompt:

            prompt = self.sample_points_in_boxes(boxes, self.num_points)


            pts_labels = torch.ones(boxes.size(0), self.num_points).to(point_prompt.device)

        else:
            boxes_top_left = torch.cat([boxes[..., None, 0], boxes[..., None, 1]], dim=-1)
            boxes_bottom_right = torch.cat([boxes[..., None, 2], boxes[..., None, 3]], dim=-1)
            prompt = torch.stack([boxes_top_left, boxes_bottom_right], dim=-2)
            pts_labels = torch.tensor([[2, 3]]).to(boxes.device)
            pts_labels = pts_labels[None, :].repeat(boxes.size(0), 1, 1)
        return prompt, pts_labels

    def get_position_embedding(self, yolov3_output):
        bbox = yolov3_output[..., :2].mean(2)
        scaled_bbox = bbox / self.scale_factor_h
        position_embeddings = self.pos_encoder(scaled_bbox)
        return position_embeddings

    def compute_contrastive_loss(self, scores):

        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * scores
        logits_per_text = logits_per_image.t()


        num_logits = logits_per_image.shape[0]
        labels = torch.arange(num_logits, device=logits_per_image.device, dtype=torch.long)
        loss = (
                       F.cross_entropy(logits_per_image, labels) +
                       F.cross_entropy(logits_per_text, labels)
               ) / 2



        return loss / scores.shape[0]

    def forward(self, x, y, box_gt=None, mask_gt=None, info_iter=None, gpu_tracker=None, epoch=None, ref_mask=None,
                subject_mask=None):

        with torch.no_grad():
            boxes_all, x_, boxes_sml = self.visual_encoder(x)


            resized_image_feature_dino = self.reverse_normalization(x)
            resized_image_feature_dino = F.interpolate(resized_image_feature_dino, size=(364, 364), mode='bilinear',
                                                       align_corners=False)
            resized_image_feature_dino = self.dino_transforms(resized_image_feature_dino)


            dino_output = self.dino_model(resized_image_feature_dino, is_training=True)
            dino_feature = dino_output['x_norm_patchtokens'].to(x.device)

            resized_image_feature_sam = self.reverse_normalization(x)
            sam_feature = self.efficientsam.get_image_embeddings(resized_image_feature_sam).to(x.device)

        y_ = self.lang_encoder(y, subject_mask)


        s, m, l = x_
        x_input = [l, m, s]
        l_new, m_new, s_new = self.multi_scale_manner(x_input)


        rec_feature = F.adaptive_avg_pool2d(s_new, (1, 1)).permute(0, 2, 3, 1).squeeze(1)
        res_feature = F.adaptive_avg_pool2d(l_new, (1, 1)).permute(0, 2, 3, 1).squeeze(1)


        dino_feature = dino_feature.transpose(1, 2).contiguous().view(dino_feature.size(0), dino_feature.size(2), 26,
                                                                      26)

        dino_feature_rec = F.avg_pool2d(dino_feature, kernel_size=2, stride=2)
        dino_feature_res = F.interpolate(dino_feature, size=(52, 52), mode='bilinear', align_corners=False)
        dino_feature_rec = dino_feature_rec.permute(0, 2, 3, 1).permute(0, 3, 1, 2)
        dino_feature_res = dino_feature_res.permute(0, 2, 3, 1).permute(0, 3, 1, 2)


        sam_feature_rec = self.linear_sam_rec(sam_feature.permute(0, 2, 3, 1))
        sam_feature_rec = sam_feature_rec.permute(0, 3, 1, 2)
        sam_feature_rec = F.avg_pool2d(sam_feature_rec, kernel_size=2, stride=2)
        sam_feature_res = self.linear_sam_res(sam_feature.permute(0, 2, 3, 1))
        sam_feature_res = sam_feature_res.permute(0, 3, 1, 2)
        sam_feature_res = F.interpolate(sam_feature_res, size=(52, 52), mode='bilinear', align_corners=False)


        router_logits = self.linear_router_rec(rec_feature.detach()).squeeze(1)
        router_logits = torch.softmax(router_logits, dim=-1)
        s_new = s_new + dino_feature_rec * router_logits[:, 0][:, None, None, None] + sam_feature_rec * router_logits[:,
                                                                                                        1][:, None,
                                                                                                        None, None]

        router_logits = self.linear_router_res(res_feature.detach()).squeeze(1)
        router_logits = torch.softmax(router_logits, dim=-1)
        l_new = l_new + dino_feature_res * router_logits[:, 0][:, None, None, None] + sam_feature_res * router_logits[:,
                                                                                                        1][:, None,
                                                                                                        None, None]

        x_ = [s_new, m_new, l_new]


        boxes_sml_new = []
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True)
        mean_i = mean_i.squeeze(2)[:, :, 4]
        vals, indices = mean_i.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        bs_, selnum = indices.shape
        box_sml_new = boxes_sml[0].masked_select(
            torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
                3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
        boxes_sml_new.append(box_sml_new)

        batchsize, dim, h, w = x_[0].size()
        i_new = x_[0].view(batchsize, dim, h * w).permute(0, 2, 1)
        bs, gridnum, ch = i_new.shape
        i_new = i_new.masked_select(
            torch.zeros(bs, gridnum).to(i_new.device).scatter(1, indices, 1).
            bool().unsqueeze(2).expand(bs, gridnum, ch)).contiguous().view(bs, selnum, ch)


        x_new = i_new

        position_embedding = self.get_position_embedding(boxes_sml_new[0])
        x_new = x_new + position_embedding
        y_new = y_['flat_lang_feat'].unsqueeze(1)

        x_sup = [l_new, m_new, s_new]
        for i in range(len(self.fusion_manner)):
            x_sup[i] = self.fusion_manner[i](x_sup[i], y_['flat_lang_feat'])
        x_sup = self.multi_scale_manner_sup(x_sup)
        seg_emb, _, _ = self.attention_manner(y_['flat_lang_feat'], x_sup[0])

        if self.training:
            loss_det = self.head(x_new, y_new)
            predictions_s = self.head.getPrediction(x_new, y_new)


            self_attn_s, self_attn_maps_s = process_self_attention(
                fea_cache['self_attn'], rec_feature.size(0), 681,
                12, 768, 0.125, 5,
                ret_self_attn_maps=True, type='l'
            )
            self_attn_maps_s = self_attn_maps_s.softmax(dim=-1)


            s_new_ds = F.adaptive_avg_pool2d(s_new, (13, 13))
            s_new_ds_flat = s_new_ds.reshape(s_new.shape[0], s_new.shape[1], -1).permute(0, 2, 1)


            disentangled_self_attn_s = (
                    s_new_ds_flat.unsqueeze(1) * self_attn_maps_s.unsqueeze(-1)
            ).mean(dim=2)

            sims = torch.einsum('ik,ijk->ij', y_['flat_lang_feat'], disentangled_self_attn_s)
            sims = sims.softmax(dim=-1)
            index = sims.argmax(dim=-1)
            index_reshaped = sims.argmax(dim=-1).view(-1, 1, 1).expand(-1, 1, disentangled_self_attn_s.shape[-1])
            visual_embedding = torch.gather(disentangled_self_attn_s, 1, index_reshaped).squeeze(1)
            sims = y_['flat_lang_feat'] @ visual_embedding.transpose(1, 0)


            loss_head = self.compute_contrastive_loss(sims)


            loss_context = torch.zeros((), device=x.device, dtype=torch.float32)



            loss_disentange = self.disentangleloss(disentangled_self_attn_s, y_['lang_feat'], ref_mask)



            loss_spatial_anchor = self.compute_spatial_anchor_contrastive_loss(
                i_new=i_new,
                s_new=s_new,
                indices=indices,
                box_sml_new=boxes_sml_new[0],
                self_attn_maps_s=self_attn_maps_s.detach(),
                disentangled_self_attn_s=disentangled_self_attn_s.detach(),
                lan_emb=y_['flat_lang_feat'],
                temperature=0.07,
                top_k=5
            )


            loss_seg = torch.zeros((), device=x.device, dtype=torch.float32)

            return loss_det, loss_seg, loss_head, loss_disentange, loss_context, loss_spatial_anchor
        else:
            predictions_s = self.head(x_new, y_new)
            predictions_list = [predictions_s]
            box_pred = self.get_boxes(boxes_sml_new, predictions_list, self.class_num)

            mask_pred = None
            return box_pred, mask_pred

    def compute_spatial_anchor_contrastive_loss(self, i_new, s_new, indices, box_sml_new,
                                                self_attn_maps_s, disentangled_self_attn_s,
                                                lan_emb,
                                                temperature=0.07, top_k=10):
        B, num_anchors, _ = i_new.shape
        _, num_heads, attn_spatial = self_attn_maps_s.shape

        attn_H = attn_W = int(np.sqrt(attn_spatial))
        img_H = img_W = self.scale_factor_h


        anchors_norm = F.normalize(i_new, dim=-1)
        lan_norm = F.normalize(lan_emb, dim=-1)


        text_sim = torch.einsum('bnd,bd->bn', anchors_norm, lan_norm)
        best_anchor_idx = text_sim.argmax(dim=-1)


        batch_idx = torch.arange(B, device=i_new.device)
        anchors_selected = i_new[batch_idx, best_anchor_idx]
        anchors_selected_norm = F.normalize(anchors_selected, dim=-1)


        objectness_scores = box_sml_new[batch_idx, best_anchor_idx, :, 4]
        best_box_idx = objectness_scores.argmax(dim=-1)

        best_boxes = box_sml_new[batch_idx, best_anchor_idx, best_box_idx, :4]


        best_boxes_norm = best_boxes.clone()
        best_boxes_norm[..., [0, 2]] /= img_W
        best_boxes_norm[..., [1, 3]] /= img_H

        heads_norm = F.normalize(disentangled_self_attn_s, dim=-1)
        attn_maps = self_attn_maps_s.reshape(B, num_heads, attn_H, attn_W)


        cx_norm, cy_norm, w_norm, h_norm = best_boxes_norm.unbind(dim=-1)
        cx_feat = cx_norm * attn_W
        cy_feat = cy_norm * attn_H
        w_feat = w_norm * attn_W
        h_feat = h_norm * attn_H

        x1 = torch.clamp(cx_feat - w_feat / 2, 0, attn_W - 1)
        y1 = torch.clamp(cy_feat - h_feat / 2, 0, attn_H - 1)
        x2 = torch.clamp(cx_feat + w_feat / 2, 0, attn_W - 1)
        y2 = torch.clamp(cy_feat + h_feat / 2, 0, attn_H - 1)


        y_coords = torch.arange(attn_H, device=s_new.device, dtype=torch.float32).view(1, attn_H, 1)
        x_coords = torch.arange(attn_W, device=s_new.device, dtype=torch.float32).view(1, 1, attn_W)

        x1_exp = x1.view(B, 1, 1)
        y1_exp = y1.view(B, 1, 1)
        x2_exp = x2.view(B, 1, 1)
        y2_exp = y2.view(B, 1, 1)

        bbox_masks = ((x_coords >= x1_exp) & (x_coords <= x2_exp) &
                      (y_coords >= y1_exp) & (y_coords <= y2_exp)).float()
        bbox_masks_flat = bbox_masks.reshape(B, -1)


        attn_maps_flat = attn_maps.reshape(B, num_heads, -1)
        attn_maps_norm = attn_maps_flat / (attn_maps_flat.sum(dim=-1, keepdim=True) + 1e-8)

        overlaps = torch.einsum('bhi,bi->bh', attn_maps_norm, bbox_masks_flat)


        top2_overlap_values, top2_overlap_indices = overlaps.topk(k=2, dim=-1, largest=True, sorted=True)


        top1_head_feats = heads_norm[batch_idx, top2_overlap_indices[:, 0]]
        top2_head_feats = heads_norm[batch_idx, top2_overlap_indices[:, 1]]







        sim_top1 = torch.einsum('ad,bd->ab', anchors_selected_norm, top1_head_feats) / temperature


        sim_top2 = torch.einsum('ad,bd->ab', anchors_selected_norm, top2_head_feats) / temperature





        pos_sims = torch.diag(sim_top1)



        eye_mask = ~torch.eye(B, dtype=torch.bool, device=sim_top1.device)


        neg_sims_top1 = sim_top1.masked_select(eye_mask).view(B, B - 1)


        neg_sims_top2 = sim_top2


        new_logits = torch.cat([
            pos_sims.unsqueeze(1),
            neg_sims_top1,
            neg_sims_top2
        ], dim=1)


        target = torch.zeros(B, dtype=torch.long, device=sim_top1.device)

        loss = nn.CrossEntropyLoss(reduction="mean")(new_logits, target)


        valid_mask = bbox_masks_flat.sum(dim=-1) >= 1
        if valid_mask.sum() > 0:
            return loss
        else:
            return torch.tensor(0.0, device=s_new.device, requires_grad=True)

    def ensure_float32(self, tensor):
        if tensor.dtype != torch.float32:
            tensor = tensor.to(torch.float32)
        return tensor

    def sample_points_in_boxes(self, boxes, num_points=5):
        x1 = boxes[..., 0]
        y1 = boxes[..., 1]
        x2 = boxes[..., 2]
        y2 = boxes[..., 3]

        random_x = x1 + (x2 - x1) * torch.rand(boxes.size(0), num_points).to(boxes.device)
        random_y = y1 + (y2 - y1) * torch.rand(boxes.size(0), num_points).to(boxes.device)

        sampled_points = torch.stack((random_x, random_y), dim=-1)
        return sampled_points

    def get_boxes(self, boxes_sml, predictionslist, class_num):
        batchsize = predictionslist[0].size()[0]
        pred = []
        for i in range(len(predictionslist)):
            mask = predictionslist[i].squeeze(1)
            masked_pred = boxes_sml[i][mask]
            refined_pred = masked_pred.view(batchsize, -1, class_num + 5)
            refined_pred[:, :, 0] = refined_pred[:, :, 0] - refined_pred[:, :, 2] / 2
            refined_pred[:, :, 1] = refined_pred[:, :, 1] - refined_pred[:, :, 3] / 2
            refined_pred[:, :, 2] = refined_pred[:, :, 0] + refined_pred[:, :, 2]
            refined_pred[:, :, 3] = refined_pred[:, :, 1] + refined_pred[:, :, 3]
            pred.append(refined_pred.data)
        boxes = torch.cat(pred, 1)
        score = boxes[:, :, 4]
        max_score, ind = torch.max(score, -1)
        ind_new = ind.unsqueeze(1).unsqueeze(1).repeat(1, 1, 5)
        box_new = torch.gather(boxes, 1, ind_new)
        if self.training:
            box_new = box_new[..., :4]
        return box_new


def l2norm(x, dim=-1, eps=1e-8):
    norm = torch.norm(x, p=2, dim=dim, keepdim=True).clamp(min=eps)
    return x / norm


class DisentangledObjectMatchingLoss(nn.Module):

    def __init__(self, embed_dim=768, temperature=0.1):
        super(DisentangledObjectMatchingLoss, self).__init__()
        self.embed_dim = embed_dim
        self.temperature = temperature

    def forward(self, img_obj_feats, lang_feats, ref_mask):
        batch_size = img_obj_feats.size(0)


        if ref_mask.dtype in [torch.float32, torch.float16]:
            ref_mask = (ref_mask > 0.5).long()


        img_obj_feats_norm = l2norm(img_obj_feats, dim=-1)
        lang_feats_norm = l2norm(lang_feats, dim=-1)


        obj_counts = ref_mask.sum(dim=1)
        valid_samples = obj_counts >= 2

        if not valid_samples.any():
            return torch.tensor(0.0, device=img_obj_feats.device, requires_grad=True)

        total_loss = 0.0
        valid_count = 0
        valid_indices = torch.where(valid_samples)[0]

        for b in valid_indices:

            obj_indices = torch.where(ref_mask[b] > 0)[0]
            n_obj = obj_indices.size(0)


            lang_obj_feats = lang_feats_norm[b, obj_indices]
            img_feats = img_obj_feats_norm[b]



            similarity = torch.matmul(lang_obj_feats, img_feats.t())
            similarity = F.leaky_relu(similarity, negative_slope=0.1)
            similarity = l2norm(similarity, dim=-1)


            matched_img_indices = similarity.argmax(dim=-1)


            matched_img_feats = img_feats[matched_img_indices]



            lang_sim = torch.matmul(lang_obj_feats, lang_obj_feats.t()) / self.temperature
            lang_sim = F.softmax(lang_sim, dim=-1)


            img_sim = torch.matmul(matched_img_feats, matched_img_feats.t()) / self.temperature
            img_sim = F.softmax(img_sim, dim=-1)


            loss = F.mse_loss(lang_sim, img_sim)

            total_loss += loss
            valid_count += 1

        if valid_count > 0:
            return total_loss / valid_count
        else:
            return torch.tensor(0.0, device=img_obj_feats.device, requires_grad=True)
