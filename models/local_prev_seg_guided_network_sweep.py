"""
Order-agnostic autoregressive network for center-seeded sweeps.

Identical to models.local_prev_seg_guided_network.Network except for the neighbor
rule in restoration(). The base network hardcodes "slice 0 is the seed, everyone
else reads prev_image_dict[s-1]", which only works for an ascending first->last
sweep.

Here the dataset (data.prev_seg_spade_dataset_sweep) decides the visiting order
(left / right / both) and guarantees the neighbor *toward the center* is generated
before slice s runs. So this network never needs to know the center or the mode: it
simply guides on whichever adjacent slice is already in prev_image_dict.

  - moving toward the end   (s above center): s-1 is ready  -> guide on s-1
  - moving toward the start (s below center): s+1 is ready  -> guide on s+1
  - seed slice (center):    neither ready              -> null guidance (prev_init)

In a single center-seeded sweep the two neighbors are never both ready, so the
s-1-first preference below is unambiguous; it also reproduces the legacy first->last
behavior exactly when fed an ascending order.
"""
import torch
from tqdm import tqdm

from models.local_prev_seg_guided_network import Network as _BaseNetwork, default


class Network(_BaseNetwork):
    @torch.no_grad()
    def restoration(self, y_cond, y_t=None, y_0=None, mask=None, sample_num=8,
                    y_prev=None, seg=None, slice=0, prev_init=0.0):
        b, *_ = y_cond.shape
        s = int(slice.reshape(-1)[0]) if torch.is_tensor(slice) else int(slice)

        assert self.num_timesteps > sample_num, 'num_timesteps must greater than sample_num'
        sample_inter = (self.num_timesteps // sample_num)

        y_t = default(y_cond[:, 0:1, ::], lambda: torch.randn_like(y_cond[:, 0:1, ::]))

        ''' pick the already-generated neighbor toward the center (dataset guarantees it exists);
            fall back to null prev_init guidance for the seed/center slice. '''
        if (s - 1) in self.prev_image_dict:
            guide = self.prev_image_dict[s - 1]
        elif (s + 1) in self.prev_image_dict:
            guide = self.prev_image_dict[s + 1]
        else:
            guide = torch.ones_like(y_t) * prev_init  # seed slice: null guidance

        ret_arr = y_t
        for i in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
            t = torch.full((b,), i, device=y_cond.device, dtype=torch.long)
            y_t = self.p_sample(y_t, t, y_cond=y_cond, y_prev=guide, guided_mask=seg)
            if mask is not None:
                y_t = y_0 * (1. - mask) + mask * y_t
            if i % sample_inter == 0:
                ret_arr = torch.cat([ret_arr, y_t], dim=0)

        # save current slice result for the next slice's guidance (keyed by true slice index)
        self.prev_image_dict[s] = y_t
        return y_t, ret_arr
