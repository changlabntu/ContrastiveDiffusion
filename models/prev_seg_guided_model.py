import torch
import tqdm
import numpy as np
from scipy import ndimage
from core.base_model import BaseModel
from core.logger import LogTracker
import copy


def feather_mask(mask, clip=0.3):
    """Distance-transform-feathered soft mask (model #4 'division'), applied to the (already
    ROI-cropped) binary mask so the feather tapers to ~0 at the box edge -> the pasted ROI
    blends continuously into the surrounding frame. Operates per-sample on [B,1,H,W]; the
    zero-pad makes pixels touching the crop boundary feather toward 0 (continuous ROI edge)."""
    arr = (mask.detach().cpu().numpy() > 0).astype(np.float32)   # [B,1,H,W]
    out = np.zeros_like(arr)
    for b in range(arr.shape[0]):
        m = arr[b, 0]
        if m.max() == 0:
            continue
        d = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * m
        d = (d - d.min()) / (d.max() - d.min())   # 0..1 (background is the min, =0)
        d[d > clip] = clip                        # clip the interior plateau, then renormalize
        d = (d - d.min()) / (d.max() - d.min())
        out[b, 0] = d
    return torch.from_numpy(out).to(mask.device, mask.dtype)


class EMA():
    def __init__(self, beta=0.9999):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


class Palette(BaseModel):
    def __init__(self, networks, losses, sample_num, task, optimizers, ema_scheduler=None, **kwargs):
        ''' must to init BaseModel with kwargs '''
        super(Palette, self).__init__(**kwargs)

        ''' networks, dataloder, optimizers, losses, etc. '''
        self.loss_fn = losses[0]
        self.netG = networks[0]
        if ema_scheduler is not None:
            self.ema_scheduler = ema_scheduler
            self.netG_EMA = copy.deepcopy(self.netG)
            self.EMA = EMA(beta=self.ema_scheduler['ema_decay'])
        else:
            self.ema_scheduler = None

        ''' networks can be a list, and must convert by self.set_device function if using multiple GPU. '''
        self.netG = self.set_device(self.netG, distributed=self.opt['distributed'])
        if self.ema_scheduler is not None:
            self.netG_EMA = self.set_device(self.netG_EMA, distributed=self.opt['distributed'])
        self.load_networks()

        self.optG = torch.optim.Adam(list(filter(lambda p: p.requires_grad, self.netG.parameters())), **optimizers[0])
        self.optimizers.append(self.optG)
        self.resume_training()

        if self.opt['distributed']:
            self.netG.module.set_loss(self.loss_fn)
            self.netG.module.set_new_noise_schedule(phase=self.phase)
        else:
            self.netG.set_loss(self.loss_fn)
            self.netG.set_new_noise_schedule(phase=self.phase)

        ''' can rewrite in inherited class for more informations logging '''
        self.train_metrics = LogTracker(*[m.__name__ for m in losses], phase='train')
        self.val_metrics = LogTracker(*[m.__name__ for m in self.metrics], phase='val')
        self.test_metrics = LogTracker(*[m.__name__ for m in self.metrics], phase='test')

        self.sample_num = sample_num
        self.task = task

    def set_input(self, data):
        ''' must use set_device in tensor '''
        self.prev_image = self.set_device(data.get('prev_image'))
        self.cond_image = self.set_device(data.get('cond_image'))
        self.gt_image = self.set_device(data.get('gt_image'))
        self.mask = self.set_device(data.get('mask'))
        self.mask_image = data.get('mask_image')
        self.path = data['path']
        self.slice = data['slice']
        self.batch_size = len(data['path'])
        self.one_hot_seg = self.set_device(data['one_hot_seg'])

    def _restoration(self, net):
        """ run restoration, optionally cropped to opt['roi'] for speed, pasted back into the full
            frame. Option A soft edge: the diffusion ALWAYS samples with the BINARY mask (a soft
            mask in the per-step blend injects clean y_0 at the wrong noise level -> dark/noisy band);
            when opt['mask_edge']=='soft', the feathered mask is applied ONLY to the final composite,
            so the patch is hard-quality and the ROI/lesion edge blends continuously. """
        roi = self.opt['roi']
        soft = self.opt['mask_edge'] == 'soft'
        prev_init = self.opt['prev_init'] if self.opt['prev_init'] is not None else 0.0  # first-slice null value

        if roi is None:
            out, vis = net.restoration(self.cond_image, y_t=self.cond_image, y_0=self.gt_image,
                                       mask=self.mask, sample_num=self.sample_num, y_prev=self.prev_image,
                                       slice=self.slice, seg=self.one_hot_seg, prev_init=prev_init)
            self.used_mask = self.mask
            if soft and self.mask is not None:
                m_soft = feather_mask(self.mask)               # feather only the final composite
                out = (1.0 - m_soft) * self.gt_image + m_soft * out
                self.used_mask = m_soft
            return out, vis

        r0, r1, c0, c1 = roi
        h, w = self.gt_image.shape[-2:]
        assert 0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w, \
            'roi {} out of bounds for {}x{} frame'.format(roi, h, w)
        assert (r1 - r0) % 8 == 0 and (c1 - c0) % 8 == 0, \
            'roi side lengths must be divisible by 8, got {}x{}'.format(r1 - r0, c1 - c0)

        crop = lambda x: None if x is None else x[..., r0:r1, c0:c1].contiguous()
        mask_c = crop(self.mask)                                # BINARY mask for sampling (hard)
        out_c, vis = net.restoration(crop(self.cond_image), y_t=crop(self.cond_image),
                                     y_0=crop(self.gt_image), mask=mask_c,
                                     sample_num=self.sample_num, y_prev=crop(self.prev_image),
                                     slice=self.slice, seg=crop(self.one_hot_seg), prev_init=prev_init)
        ''' composite into the full frame; soft -> feather the patch into gt at this final blend only '''
        blend_c = mask_c
        if soft and mask_c is not None:
            blend_c = feather_mask(mask_c)                      # 0 at lesion + box edge -> continuous
        output = self.gt_image.clone()
        if blend_c is None:
            output[..., r0:r1, c0:c1] = out_c
        else:
            output[..., r0:r1, c0:c1] = (1.0 - blend_c) * crop(self.gt_image) + blend_c * out_c
        ''' exact mask used in the final composite: 0 outside the ROI '''
        self.used_mask = None
        if blend_c is not None:
            self.used_mask = torch.zeros_like(self.mask)
            self.used_mask[..., r0:r1, c0:c1] = blend_c
        return output, vis

    def get_current_visuals(self, phase='train'):
        dict = {
            'gt_image': (self.gt_image.detach()[:].float().cpu() + 1) / 2,
            # 'cond_image': (self.cond_image.detach()[:].float().cpu() + 1) / 2,
        }
        if self.task in ['inpainting', 'uncropping']:
            dict.update({
                'mask': self.mask.detach()[:].float().cpu(),
                'mask_image': (self.mask_image + 1) / 2,
            })
        if phase != 'train':
            dict.update({
                'output': (self.output.detach()[:].float().cpu() + 1) / 2
            })
        return dict

    def save_current_results(self):
        ret_path = []
        ret_result = []
        for idx in range(self.batch_size):

            ret_path.append('GT_{}'.format(self.path[idx]))
            ret_result.append(self.gt_image[idx].detach().float().cpu())

            #ret_path.append('Process_{}'.format(self.path[idx]))
            #ret_result.append(self.visuals[idx:-1:23].detach().float().cpu())
            #print(self.visuals[idx:25:self.batch_size].detach().float().cpu().shape)

            ret_path.append('Out_{}'.format(self.path[idx]))
            ret_result.append(self.output[idx].detach().float().cpu())
            #print(self.visuals[idx - self.batch_size].detach().float().cpu().shape)

        if self.task in ['inpainting', 'uncropping']:
            ret_path.extend(['Mask_{}'.format(name) for name in self.path])
            ''' save the EXACT mask used in the blend (cropped + edge-softened, 0 outside the ROI),
                not the pre-processing masked image. mask is in [0,1]; map to [-1,1] so it round-trips
                back to true [0,1] values through tensor2img's (x+1)/2 normalization. '''
            used = self.used_mask if getattr(self, 'used_mask', None) is not None else self.mask
            ret_result.extend([(used[idx].detach().float().cpu() * 2.0 - 1.0) for idx in range(self.batch_size)])

        self.results_dict = self.results_dict._replace(name=ret_path, result=ret_result)
        return self.results_dict._asdict()

    def train_step(self):
        self.netG.train()
        self.train_metrics.reset()
        for train_data in tqdm.tqdm(self.phase_loader):
            self.set_input(train_data)
            self.optG.zero_grad()
            loss = self.netG(self.gt_image, self.cond_image, mask=self.mask, y_prev=self.prev_image, seg=self.one_hot_seg)
            loss.backward()
            self.optG.step()

            self.iter += self.batch_size
            self.writer.set_iter(self.epoch, self.iter, phase='train')
            self.train_metrics.update(self.loss_fn.__name__, loss.item())
            if self.iter % self.opt['train']['log_iter'] == 0:
                for key, value in self.train_metrics.result().items():
                    self.logger.info('{:5s}: {}\t'.format(str(key), value))
                    self.writer.add_scalar(key, value)
                for key, value in self.get_current_visuals().items():
                    self.writer.add_images(key, value)
            if self.ema_scheduler is not None:
                if self.iter > self.ema_scheduler['ema_start'] and self.iter % self.ema_scheduler['ema_iter'] == 0:
                    self.EMA.update_model_average(self.netG_EMA, self.netG)

        for scheduler in self.schedulers:
            scheduler.step()
        for _, value in self.train_metrics.result().items():
            print(value)
        return self.train_metrics.result()

    def val_step(self):
        self.netG.eval()
        self.val_metrics.reset()
        with torch.no_grad():
            for val_data in tqdm.tqdm(self.val_loader):
                self.set_input(val_data)
                net = self.netG.module if self.opt['distributed'] else self.netG
                if self.task in ['inpainting', 'uncropping']:
                    self.output, self.visuals = self._restoration(net)
                else:
                    self.output, self.visuals = net.restoration(self.cond_image, sample_num=self.sample_num)

                self.iter += self.batch_size
                self.writer.set_iter(self.epoch, self.iter, phase='val')

                for met in self.metrics:
                    key = met.__name__
                    value = met(self.gt_image, self.output)
                    self.val_metrics.update(key, value)
                    self.writer.add_scalar(key, value)
                for key, value in self.get_current_visuals(phase='val').items():
                    self.writer.add_images(key, value)
                self.writer.save_images(self.save_current_results())

        return self.val_metrics.result()

    def test(self, running_time=1):
        self.netG.eval()
        self.test_metrics.reset()
        with torch.no_grad():
            print(len(self.phase_loader))
            for phase_data in tqdm.tqdm(self.phase_loader):
                self.set_input(phase_data)
                print(self.task)
                net = self.netG.module if self.opt['distributed'] else self.netG
                if self.task in ['inpainting', 'uncropping']:
                    self.output, self.visuals = self._restoration(net)
                else:
                    self.output, self.visuals = net.restoration(self.cond_image, sample_num=self.sample_num)

                self.iter += self.batch_size
                self.writer.set_iter(self.epoch, self.iter, phase='test')
                for met in self.metrics:
                    key = met.__name__
                    value = met(self.gt_image, self.output)
                    self.test_metrics.update(key, value)
                    self.writer.add_scalar(key, value)
                for key, value in self.get_current_visuals(phase='test').items():
                    self.writer.add_images(key, value)
                self.writer.save_images(self.save_current_results(), running_time)

        test_log = self.test_metrics.result()
        ''' save logged informations into log dict '''
        test_log.update({'epoch': self.epoch, 'iters': self.iter})

        ''' print logged informations to the screen and tensorboard '''
        for key, value in test_log.items():
            self.logger.info('{:5s}: {}\t'.format(str(key), value))

    def get_test_result(self, phase_data):
        self.netG.eval()
        with torch.no_grad():
            self.set_input(phase_data)
            net = self.netG.module if self.opt['distributed'] else self.netG
            if self.task in ['inpainting', 'uncropping']:
                self.output, self.visuals = self._restoration(net)
        return self.output

    def load_networks(self):
        """ save pretrained model and training state, which only do on GPU 0. """
        if self.opt['distributed']:
            netG_label = self.netG.module.__class__.__name__
        else:
            netG_label = self.netG.__class__.__name__
        self.load_network(network=self.netG, network_label=netG_label, strict=False)
        if self.ema_scheduler is not None:
            self.load_network(network=self.netG_EMA, network_label=netG_label + '_ema', strict=False)

    def save_everything(self):
        """ load pretrained model and training state. """
        if self.opt['distributed']:
            netG_label = self.netG.module.__class__.__name__
        else:
            netG_label = self.netG.__class__.__name__
        self.save_network(network=self.netG, network_label=netG_label)
        if self.ema_scheduler is not None:
            self.save_network(network=self.netG_EMA, network_label=netG_label + '_ema')
        self.save_training_state()
