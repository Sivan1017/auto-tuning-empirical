import itertools

import torch
import torch.nn as nn
import torch.optim as optim

from .. import DEBUG_METRICS


class Module(nn.Module):

    def __init__(self):
        nn.Module.__init__(self)

    def get(self, name, ctor, *args, **kwargs):
        if not hasattr(self, '_modules'):
            raise Exception("Pytorch Module already has this")
        if name not in self._modules:
            self._modules[name] = ctor(*args, **kwargs)

            if ctor not in [nn.LayerNorm] and hasattr(self._modules[name], "weight"):
                torch.nn.init.xavier_uniform_(self._modules[name].weight)
                if self._modules[name].bias is not None and self._modules[name].bias.data is not None:
                    torch.nn.init.zeros_(self._modules[name].bias)

            if ctor in [nn.Conv2d, nn.ConvTranspose2d]:
                print("setting memory format to channels last")
                self._modules[name] = self._modules[name].to(memory_format=torch.channels_last)

        return self._modules[name]


class EmptyOptimizer():

    def backward(self, loss, retain_graph=False):
        pass

    @property
    def opt(self):
        return None

    @property
    def scaler(self):
        return None

    def step(self, loss, external_scaler=None):
        return {}


class Optimizer():

    def __init__(
            self, name, modules, lr, eps=1e-4, clip=None, wd=None, opt='adam'):
        assert not wd or 0 <= wd < 1
        assert not clip or 1 <= clip
        if isinstance(modules, list):
            modules = itertools.chain(*modules)
        self._name = name
        self._clip = clip
        self._wd = wd
        self._opt = {
            'adam': lambda p: optim.Adam(p, lr, eps=eps, weight_decay=wd),
            'adamw': lambda p: optim.AdamW(p, lr, eps=eps, weight_decay=wd),
            'adamax': lambda p: optim.Adamax(p, lr, eps=eps, weight_decay=wd),
            'sgd': lambda p: optim.SGD(p, lr, weight_decay=wd),
            'momentum': lambda p: optim.SGD(p, lr, momentum=0.9, weight_decay=wd),
        }[opt](modules)
        from .. import ENABLE_FP16
        self._scaler = torch.cuda.amp.GradScaler(enabled=ENABLE_FP16)

        print(f'Init optimizer - {self._name}')

    @property
    def opt(self):
        return self._opt

    @property
    def scaler(self):
        return self._scaler

    def backward(self, loss, retain_graph=False):
        self._scaler.scale(loss).backward(retain_graph=retain_graph)

    def step(self, loss, external_scaler=None):
        current_scaler = external_scaler or self._scaler

        metrics = {}
        metrics[f'{self._name}_loss'] = loss.item()

        if self._clip:
            current_scaler.unscale_(self._opt)

            norm = torch.nn.utils.clip_grad_norm_(self._opt.param_groups[0]['params'], self._clip,
                                                  error_if_nonfinite=False)
            metrics[f'{self._name}_grad_norm'] = norm.item()

        current_scaler.step(self._opt)
        if external_scaler is None:
            self._scaler.update()


        from .. import ENABLE_FP16
        if ENABLE_FP16 and DEBUG_METRICS:
            metrics[f'{self._name}_loss_scale'] = current_scaler.get_scale()

        return metrics


import warnings
from torch.optim.lr_scheduler import _LRScheduler


class ConstantLR(_LRScheduler):

    def __init__(self, optimizer, factor=1.0 / 3, total_iters=5, last_epoch=-1, verbose=False):
        if factor > 1.0 or factor < 0:
            raise ValueError('Constant multiplicative factor expected to be between 0 and 1.')

        self.factor = factor
        self.total_iters = total_iters
        super(ConstantLR, self).__init__(optimizer, last_epoch, verbose)

    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn("To get the last learning rate computed by the scheduler, "
                          "please use `get_last_lr()`.", UserWarning)

        if self.last_epoch == 0:
            self.normal_lr = [group['lr'] for group in self.optimizer.param_groups]
            return [group['lr'] * self.factor for group in self.optimizer.param_groups]

        if (self.last_epoch > self.total_iters or
                (self.last_epoch != self.total_iters)):
            return [group['lr'] for group in self.optimizer.param_groups]

        if (self.last_epoch == self.total_iters):
            return self.normal_lr

    def _get_closed_form_lr(self):
        return [base_lr * (self.factor + (self.last_epoch >= self.total_iters) * (1 - self.factor))
                for base_lr in self.base_lrs]


def dict_to_device(d, device):
    return {k: v.to(device) for k, v in d.items()}


def dict_detach(d):
    return {k: v.detach() for k, v in d.items()}


def dict_apply(d, fn):
    return {k: fn(v) for k, v in d.items()}
