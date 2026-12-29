import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['OPENCV_LOG_LEVEL']='FATAL'

import argparse
import functools

import torch
import torch as th
from omegaconf import OmegaConf
import tqdm
import cv2
import colorsys

from layout_diffusion.layout_diffusion_unet import build_model
from layout_diffusion.util import fix_seed, refine_binary_fire_mask
from layout_diffusion.dataset.data_loader import build_loaders
from scripts.get_gradio_demo import get_demo
from layout_diffusion.dataset.util import image_unnormalize_batch
import numpy as np

from layout_diffusion.dataset.data_loader import build_loaders

from layout_diffusion.gaussian_diffusion import get_named_beta_schedule
from layout_diffusion.resample import build_schedule_sampler
from layout_diffusion.respace import build_diffusion
from layout_diffusion import dist_util

object_name_to_idx = {'__none__': 0, 'fire':1, 'smoke': 2, '__image__': 3}
object_idx_to_name = {x2:x1 for (x1,x2) in zip(object_name_to_idx.keys(), object_name_to_idx.values())}



def draw_layout(label, bbox, size, input_img=None, D_class_score=None, topleft_name=None):
    if input_img is None:
        temp_img = np.zeros([size[0]+50,size[1]+50,3]) + 255
    else:
        try:
            num_c = input_img.shape[2]
        except:
            num_c = 1
        temp_img = np.zeros([size[0]+50,size[1]+50,num_c]) + 127
        input_img = np.expand_dims(cv2.resize(input_img, size), axis=-1) if num_c==1 else cv2.resize(input_img, size)
        temp_img[25:25+size[0], 25:25+size[1],:] = input_img
        temp_img = np.repeat(temp_img, repeats=3, axis=2) if num_c==1 else temp_img
     
    bbox = (bbox[0]*(size[0])).numpy()
    label = label[0]
    num_classes = len(object_name_to_idx)

    rectangle_hsv_tuples     = [(1.0 * x / num_classes, 1., 1.) for x in range(num_classes)]
    label_hsv_tuples         = [(1.0 * x / num_classes, 1., 1.) for x in range(int(num_classes/2), num_classes)] 
    label_hsv_tuples        += [(1.0 * x / num_classes, 1., 1.) for x in range(0, int(num_classes/2))]                                
    rand_rectangle_colors    = list(map(lambda x: colorsys.hsv_to_rgb(*x), rectangle_hsv_tuples))
    rand_rectangle_colors    = list(map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)), rand_rectangle_colors))
    rand_text_colors         = list(map(lambda x: colorsys.hsv_to_rgb(*x), label_hsv_tuples))
    rand_text_colors         = list(map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)), rand_text_colors))
    
    for i in range(len(bbox)):
        label_color = rand_text_colors[object_name_to_idx[label[i]]]
        if num_classes < 10:
            if label[i] == 'fire':
                label_color = (255, 0, 0)
            elif label[i] == 'smoke':
                label_color = (0, 0, 255)
            else:
                label_color = (0, 255, 0)
        
        xmin, ymin, xmax, ymax = bbox[i]
        xmin, ymin, xmax, ymax = int(xmin), int(ymin), int(xmax), int(ymax)
        x, y, width, height = int(xmin), int(ymin), int(xmax - xmin +1), int(ymax - ymin +1)

        x,y = x+25, y+25
        class_name = label[i]
        cv2.rectangle(temp_img, (x, y), (x + width, y + height), label_color, 1)  # (0, 255, 0) is the color (green), 2 is the thickness
        cv2.putText(temp_img, class_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 1)

    if D_class_score is not None:
        if D_class_score>=0:
            D_class_text = "Real: {:.2f}%".format(D_class_score*100)
        else:
            D_class_text = "Fake: {:.2f}%".format(-D_class_score*100)
        cv2.putText(temp_img, D_class_text, (25,size[1]+50 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
    
    cv2.rectangle(temp_img, (25, 25), (25 + size[1], 25 + size[0]), (255,255,255), 1)
        
    if topleft_name is not None:
        cv2.putText(temp_img,"| "+topleft_name, (int(size[0]/2)+25, size[1]+50 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

    return temp_img





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default='./configs/Fire_256x256/LayoutDiffusion_large.yaml')
    parser.add_argument("--share", action='store_true')

    known_args, unknown_args = parser.parse_known_args()

    known_args = OmegaConf.create(known_args.__dict__)
    cfg = OmegaConf.merge(OmegaConf.load(known_args.config_file), known_args)
    if unknown_args:
        unknown_args = OmegaConf.from_dotlist(unknown_args)
        cfg = OmegaConf.merge(cfg, unknown_args)


    print("creating model...")
    model = build_model(cfg)
    model.cuda()
    # print(model)
    if cfg.sample.pretrained_model_path:
        print("loading model from {}".format(cfg.sample.pretrained_model_path))
        checkpoint = torch.load(cfg.sample.pretrained_model_path, map_location="cpu")

        try:
            model.load_state_dict(checkpoint, strict=True)
            print('successfully load the entire model')
        except:
            print('not successfully load the entire model, try to load part of model')
            model.load_state_dict(checkpoint, strict=False)

    model.cuda()
    if cfg.sample.use_fp16:
        model.convert_to_fp16()
    model.eval()

    #diffusion
    print("creating diffusion...")
    diffusion = build_diffusion(cfg, timestep_respacing=[50])

    #dataloader
    test_loader = build_loaders(cfg, mode='val')

    #output folder
    if not os.path.exists("./outputs/images"):
        os.makedirs("./outputs/images")
    elif os.path.exists("./outputs/images") and len(os.listdir("./outputs/images")) == 0:
        pass
    else:
        max_id = max([int(x.split("_")[-1]) for x in os.listdir("./outputs") if "_" in x] if len(os.listdir("./outputs")) > 1 else [0] if len(os.listdir("./outputs"))==1 else [-1])
        os.rename("./outputs/images", "./outputs/images_{}".format(max_id+1))
        os.makedirs("./outputs/images")


    for i, [batch, cond] in enumerate(test_loader):
        nir_images = cond['nir_images'][0,3:4]
        cond = {k:v.cuda() for k,v in cond.items() if k in model.layout_encoder.used_condition_types}
        noise = torch.randn_like(batch).cuda()

        fire_bbox_hard_mask = cond['fire_bbox_hard_mask'][0]

        bbox = cond['obj_bbox'][0].cpu()[1]
        if (bbox[3]-bbox[1])*(bbox[2]-bbox[0]) < 0.02 or (bbox[3]-bbox[1])*(bbox[2]-bbox[0]) > 0.75:
            continue
        
        # obj_class = cond['obj_class'][0].cpu().numpy()
        # if not (obj_class[1] == 1 and obj_class[2] == 1):
        #     continue
        # cond['obj_class'][0,2] = torch.tensor(1).cuda()
        # cond['obj_bbox'][0,2] = torch.tensor([0.6, 0.7, 0.8, 0.9]).cuda()
        
        rgbnir_pred_data = diffusion.ddim_sample_loop(
            model,
            shape=(batch.shape[0], batch.shape[1], batch.shape[2], batch.shape[3]),
            noise=noise,
            clip_denoised=cfg.sample.clip_denoised,
            model_kwargs=cond,
            progress=True,
        )

        mask = cond['bbox_soft_mask']
        bbox_hard_mask = cond['bbox_hard_mask']
        rgbnir_pred_data[0]['sample'] = torch.concat([rgbnir_pred_data[0]['sample'][:,0:3]*mask+cond['bkg_image']*(1-mask), rgbnir_pred_data[0]['sample'][:,3:4]], dim=1)

        rgb_pred_data = rgbnir_pred_data[0]['sample'][:,0:3]
        fake_rgb_fire_img = np.array(rgb_pred_data[0].cpu().permute(1,2,0) * 127.5 + 127.5, dtype=np.uint8)
        
        nir_pred_data = rgbnir_pred_data[0]['sample'][:,3:4]
        fake_nir_fire_img = np.array(nir_pred_data[0].cpu().permute(1,2,0) * 127.5 + 127.5, dtype=np.uint8)
        fake_nir_ratio = 80.24/fake_nir_fire_img.mean()
        fake_nir_fire_img = fake_nir_fire_img*fake_nir_ratio if fake_nir_fire_img.mean() < 80.24 else fake_nir_fire_img
        if fake_nir_fire_img.max() > 255:
            fake_nir_fire_img = fake_nir_fire_img * (255/fake_nir_fire_img.max())
        fake_nir_fire_img = np.clip(fake_nir_fire_img, 0, 255).astype(np.uint8)
        
        cv2.imwrite("./outputs/images/{}_fake_rgb_fire_img.png".format(i),fake_rgb_fire_img)# cv2.cvtColor(fake_rgb_fire_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite("./outputs/images/{}_fake_nir_fire_img.png".format(i),fake_nir_fire_img)# cv2.cvtColor(fake_nir_fire_img, cv2.COLOR_RGB2BGR))

        
        #mask from attn_soft_mask and argmax()
        for t in range(0,99, 100):
                    seg_hard_mask = np.array(rgbnir_pred_data[0]['seg_hard_mask']['seg_hard_mask{}'.format(t)][0].cpu().permute(1,2,0) * 255, dtype=np.uint8)
                    seg_hard_mask = np.repeat(seg_hard_mask, repeats=3, axis=2)
                    cv2.imwrite("./outputs/images/{}_seg_mask_only_attn.png".format(i),seg_hard_mask)

        
        #mask from attn_soft_mask + nir_scaling
        attn_soft_masks = rgbnir_pred_data[0]['attn_soft_masks']
        fire_heatmap = (attn_soft_masks[:,1:2]).cpu().numpy().astype(np.float32)
        fire_heatmap = cv2.normalize(fire_heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        fire_heatmap = cv2.applyColorMap(fire_heatmap[0,0], cv2.COLORMAP_JET)
        fire_heatmap = cv2.cvtColor(fire_heatmap, cv2.COLOR_BGR2RGB)
        alpha = 0.6
        overlay_fake_rgb_fire_img = cv2.addWeighted(fake_rgb_fire_img, 1 - alpha, fire_heatmap, alpha, 0)
        cv2.imwrite("./outputs/images/{}_heatmap_overlay_fake_rgb.png".format(i),overlay_fake_rgb_fire_img)


        nir_scaled = nir_pred_data*0.5+0.5
        nir_scaled = (nir_scaled - nir_scaled.min()) / (nir_scaled.max() - nir_scaled.min() + 1e-8)
        attn_soft_mask = torch.concat([attn_soft_masks[:,0:1]*(1-nir_scaled)*1.75, attn_soft_masks[:,1:2]*nir_scaled], dim=1)
        attn_hard_mask = torch.argmax(attn_soft_mask,dim=1, keepdim=True) * bbox_hard_mask  #[batch,1,H,W]
        attn_soft_mask_2 = torch.concat([attn_soft_masks[:,0:1]*(1-nir_scaled)*1.75, attn_soft_masks[:,2:3]*nir_scaled], dim=1)
        attn_soft_mask_2 = torch.argmax(attn_soft_mask_2,dim=1, keepdim=True) * bbox_hard_mask  #[batch,1,H,W]
        attn_soft_mask = attn_soft_mask + attn_soft_mask_2
    
        seg_hard_mask = np.array(attn_hard_mask[0].cpu().permute(1,2,0) * 255, dtype=np.uint8)
        seg_hard_mask = np.repeat(seg_hard_mask, repeats=3, axis=2)
        cv2.imwrite("./outputs/images/{}_seg_mask_unrefined.png".format(i),seg_hard_mask)

        #mask from attn_soft_mask + nir_scaling + rgb_refinement
        attn_hard_mask = refine_binary_fire_mask(fire_mask=attn_hard_mask.cpu().numpy(), rgb_image=rgb_pred_data.cpu().numpy()) * bbox_hard_mask.cpu()
        seg_hard_mask = np.array(attn_hard_mask[0].cpu().permute(1,2,0) * 255, dtype=np.uint8)
        seg_hard_mask = np.repeat(seg_hard_mask, repeats=3, axis=2)
        cv2.imwrite("./outputs/images/{}_seg_mask_refined.png".format(i),seg_hard_mask)

        
        real_rgb_image = np.array(batch[0,0:3].cpu().permute(1,2,0) * 127.5 + 127.5, dtype=np.uint8)
        real_nir_image = np.array(nir_images.cpu().permute(1,2,0) * 127.5 + 127.5, dtype=np.uint8)
        cv2.imwrite("./outputs/images/{}_real_rgb_img.png".format(i),real_rgb_image)# cv2.cvtColor(real_rgb_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite("./outputs/images/{}_real_nir_img.png".format(i),real_nir_image)# cv2.cvtColor(real_nir_image, cv2.COLOR_RGB2BGR))
        
        
        bkg_img = np.array((cond['bkg_image']*(1-cond['bbox_hard_mask']))[0].cpu().permute(1,2,0) * 127.5 + 127.5, dtype=np.uint8)
        cv2.imwrite("./outputs/images/{}_bkg_img.png".format(i),bkg_img)# cv2.cvtColor(bkg_img, cv2.COLOR_RGB2BGR))


        flag = torch.logical_or(cond['obj_class']==1,cond['obj_class']==2)
        
        obj_bbox = cond['obj_bbox'][flag].cpu()[None]
        obj_class = cond['obj_class'][flag].cpu().flatten().numpy()
        obj_class = [[object_idx_to_name[i] for i in obj_class]]

        layout = np.zeros((256, 256, 3), np.uint8) + 150
        layout = draw_layout(obj_class, obj_bbox, [256,256], layout)
        cv2.imwrite("./outputs/images/{}_layout.png".format(i), cv2.cvtColor(layout.astype(np.uint8), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()