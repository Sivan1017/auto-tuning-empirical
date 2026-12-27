from __future__ import division

import abc
import argparse
import collections
import copy
import hashlib
import inspect
import json
import logging
import math
import os
import pickle
import random
import sys
from builtins import map
from builtins import object
from builtins import range
from builtins import str
from functools import reduce

import numpy
from future.utils import with_metaclass
from past.utils import old_div

log = logging.getLogger(__name__)
argparser = argparse.ArgumentParser(add_help=False)
argparser.add_argument('--list-params', '-lp',
                       help='list available parameter classes')


class ConfigurationManipulatorBase(with_metaclass(abc.ABCMeta, object)):

    FILE_FORMATS = {'default': json, 'json': json,
                    'pickle': pickle, 'pk': pickle}

    def validate(self, config):
        return all(map(lambda x: x.validate(config), self.parameters(config)))

    def normalize(self, config):
        for param in self.parameters(config):
            param.normalize(config)

    def set_search_driver(self, search_driver):
        pass

    def copy(self, config):
        return copy.deepcopy(config)

    def parameters_dict(self, config):
        return dict([(p.name, p) for p in self.parameters(config)])

    def param_names(self, *args):
        return sorted(reduce(set.union,
                             [set(map(lambda x: x.name, self.parameters(cfg)))
                              for cfg in args]))

    def linear_config(self, a, cfg_a, b, cfg_b, c, cfg_c):
        dst = self.copy(cfg_a)
        dst_params = self.proxy(dst)
        for k in self.param_names(dst, cfg_a, cfg_b, cfg_c):
            dst_params[k].op4_set_linear(cfg_a, cfg_b, cfg_c, a, b, c)
        return dst

    def _get_serializer(self, filename, format=None):
        if format is None:
            format = os.path.splitext(filename)[1].lower().replace('.', '')
        if format not in self.FILE_FORMATS:
            serializer = self.FILE_FORMATS['default']
            if len(self.FILE_FORMATS) > 1:
                log.warning('Unknown file format "%s", using "%s" instead', format,
                            serializer.__name__)
        else:
            serializer = self.FILE_FORMATS[format]
        return serializer

    def save_to_file(self, cfg, filename, format=None, mode="w"):
        with open(filename, mode) as fd:
            self._get_serializer(filename, format).dump(cfg, fd)

    def load_from_file(self, filename, format=None):
        with open(filename, 'rb') as fd:
            return self._get_serializer(filename, format).load(fd)

    def proxy(self, cfg):
        return ManipulatorProxy(self, cfg)

    @abc.abstractmethod
    def random(self):
        return

    @abc.abstractmethod
    def parameters(self, config):
        return list()

    @abc.abstractmethod
    def hash_config(self, config):
        return


class ConfigurationManipulator(ConfigurationManipulatorBase):

    def __init__(self, params=None, config_type=dict, seed_config=None, **kwargs):
        if params is None:
            params = []
        self.params = list(params)
        self.config_type = config_type
        self.search_driver = None
        self._seed_config = seed_config
        super(ConfigurationManipulator, self).__init__(**kwargs)
        for p in self.params:
            p.parent = self

    def add_parameter(self, p):
        p.set_parent(self)
        self.params.append(p)

        sub_params = p.sub_parameters()
        for sp in sub_params:
            sp.set_parent(p)
        self.params.extend(sub_params)

    def set_search_driver(self, search_driver):
        self.search_driver = search_driver

    def seed_config(self):
        if self._seed_config:
            cfg = copy.deepcopy(self._seed_config)
        else:
            cfg = self.config_type()
            for p in self.params:
                if not isinstance(p.name, str) or '/' not in p.name:
                    cfg[p.name] = p.seed_value()
        return cfg

    def random(self):
        cfg = self.seed_config()
        for p in self.parameters(cfg):
            p.op1_randomize(cfg)
        return cfg

    def parameters(self, config):
        if type(config) is not self.config_type:
            log.error("wrong type, expected %s got %s",
                      str(self.config_type),
                      str(type(config)))
            raise TypeError()
        return self.params

    def parameters_to_json(self):

        def param_info_to_json(param, sub_parameters):
            sub_parameter_counts = {}
            if isinstance(param, str):
                param_name = param
            else:
                param_name = param.__class__.__name__
            out = ['[', param_name, ',{']

            if len(sub_parameters) > 0:
                for sp in sub_parameters:
                    spout = param_info_to_json(sp, sp.sub_parameters())
                    sub_parameter_counts[spout] = sub_parameter_counts.get(spout, 0) + 1
                for sp in sorted(sub_parameter_counts):
                    out.append(sp)
                    out.append(':')
                    out.append(str(sub_parameter_counts[sp]))
                    out.append(',')
                out.pop()

            out.append('}]')
            return ''.join(out)

        params = [p for p in self.params if p.parent is self]
        return param_info_to_json(self, params)

    def hash_config(self, config):
        m = hashlib.sha256()
        params = list(self.parameters(config))
        params.sort(key = lambda x: x.name)
        for i, p in enumerate(params):
            m.update(str(p.name).encode())
            m.update(p.hash_value(config))
            m.update(str(i).encode())
            m.update(b"|")
        return m.hexdigest()

    def search_space_size(self):
        return reduce(lambda a, b: a * b, [x.search_space_size() for x in self.params])

    def difference(self, cfg1, cfg2):
        cfg = self.copy(cfg1)
        for param in self.parameters(cfg1):
            if param.is_primitive(cfg1):
                param.set_value(cfg, param.get_value(cfg1) - param.get_value(cfg2))
            else:
                pass
        return cfg

    def applySVs(self, cfg, sv_map, args, kwargs):
        param_dict = self.parameters_dict(cfg)
        for pname in self.param_names(cfg):
            param = param_dict[pname]
            getattr(param, sv_map[pname])(cfg, *args[pname], **kwargs[pname])


class Parameter(with_metaclass(abc.ABCMeta, object)):

    def __init__(self, name):
        self.name = name
        self.parent = None
        super(Parameter, self).__init__()

    def _to_storage_type(self, val):
        return val

    def _from_storage_type(self, sval):
        return sval

    def _read_node(self, config):
        node = config
        if not isinstance(self.name, str):
            return node, self.name
        name_parts = self.name.split('/')
        for part in name_parts[:-1]:
            if isinstance(node, list):
                part = int(part)
            node = node[part]
        part = name_parts[-1]
        if isinstance(node, list):
            part = int(part)
        return node, part

    def _get(self, config):
        node, part = self._read_node(config)
        return self._from_storage_type(node[part])

    def _set(self, config, v):
        node, part = self._read_node(config)
        node[part] = self._to_storage_type(v)

    def set_parent(self, manipulator):
        self.parent = manipulator

    def validate(self, config):
        return True

    def is_primitive(self, ignored=None):
        return isinstance(self, PrimitiveParameter)

    def is_permutation(self, ignored=None):
        return isinstance(self, PermutationParameter)

    def manipulators(self, config):
        return [self.op1_randomize]

    def normalize(self, config):
        pass

    def sub_parameters(self):
        return []

    @abc.abstractmethod
    def op1_randomize(self, cfg):
        pass

    @abc.abstractmethod
    def seed_value(self):
        return

    @abc.abstractmethod
    def copy_value(self, src, dst):
        pass

    @abc.abstractmethod
    def same_value(self, cfg1, cfg2):
        return

    @abc.abstractmethod
    def hash_value(self, config):
        return

    @abc.abstractmethod
    def op4_set_linear(self, cfg, cfg_a, cfg_b, cfg_c, a, b, c):
        pass

    def search_space_size(self):
        return 1

    def op1_nop(self, cfg):
        pass

    def op3_swarm(self, cfg, cfg1, cfg2, c, c1, c2, *args, **kwargs):
        self.opn_stochastic_mix(cfg, [cfg, cfg1, cfg2], [c, c1, c2])

    def opn_stochastic_mix(self, cfg, cfgs, ratio, *args, **kwargs):
        assert len(cfgs) == len(ratio)
        r = random.random()
        c = old_div(numpy.array(ratio, dtype=float), sum(ratio))
        for i in range(len(c)):
            if r < sum(c[:i + 1]):
                self.copy_value(cfg, cfgs[i])
                break


class PrimitiveParameter(with_metaclass(abc.ABCMeta, Parameter)):

    def __init__(self, name, value_type=float, **kwargs):
        self.value_type = value_type
        super(PrimitiveParameter, self).__init__(name, **kwargs)

    def hash_value(self, config):
        self.normalize(config)
        return hashlib.sha256(repr(self.get_value(config)).encode('utf-8')).hexdigest().encode('utf-8')

    def copy_value(self, src, dst):
        self.set_value(dst, self.get_value(src))

    def same_value(self, cfg1, cfg2):
        return self.get_value(cfg1) == self.get_value(cfg2)

    def is_integer_type(self):
        return self.value_type(0) == self.value_type(0.1)

    def get_unit_value(self, config):
        low, high = self.legal_range(config)
        if self.is_integer_type():
            low -= 0.4999
            high += 0.4999
        val = self.get_value(config)
        if low < high:
            return old_div(float(val - low), float(high - low))
        else:
            if low > high:
                log.warning('invalid range for parameter %s, %s to %s',
                            self.name, low, high)
            return 0.0

    def set_unit_value(self, config, unit_value):
        assert 0.0 <= unit_value <= 1.0
        low, high = self.legal_range(config)
        if self.is_integer_type():
            low -= 0.4999
            high += 0.4999
        if low < high:
            val = unit_value * float(high - low) + low
            if self.is_integer_type():
                val = round(val)
            val = max(low, min(val, high))
            self.set_value(config, self.value_type(val))

    def op1_normal_mutation(self, cfg, sigma=0.1, *args, **kwargs):
        v = self.get_unit_value(cfg)
        v += random.normalvariate(0.0, sigma)
        if v < 0.0:
            v *= -1.0
        if v > 1.0:
            v = 1.0 - (v % 1)
        self.set_unit_value(cfg, v)

    def op4_set_linear(self, cfg, cfg_a, cfg_b, cfg_c, a, b, c):
        va = self.get_unit_value(cfg_a)
        vb = self.get_unit_value(cfg_b)
        vc = self.get_unit_value(cfg_c)
        v = a * va + b * vb + c * vc
        v = max(0.0, min(v, 1.0))

        self.set_unit_value(cfg, v)

    def manipulators(self, config):
        return [self.op1_randomize, self.op1_normal_mutation]

    @abc.abstractmethod
    def set_value(self, config, value):
        pass

    @abc.abstractmethod
    def get_value(self, config):
        return 0

    @abc.abstractmethod
    def legal_range(self, config):
        return 0, 1


class NumericParameter(PrimitiveParameter):

    def __init__(self, name, min_value, max_value, **kwargs):
        assert min_value <= max_value
        super(NumericParameter, self).__init__(name, **kwargs)
        self.min_value = self.value_type(min_value)
        self.max_value = self.value_type(max_value)

    def seed_value(self):
        return self.min_value

    def set_value(self, config, value):
        assert value >= self.min_value
        assert value <= self.max_value
        self._set(config, value)

    def get_value(self, config):
        return self._get(config)

    def legal_range(self, config):
        return self.min_value, self.max_value

    def op1_randomize(self, config):
        if self.is_integer_type():
            self.set_value(config, random.randint(*self.legal_range(config)))
        else:
            self.set_value(config, random.uniform(*self.legal_range(config)))

    def op1_scale(self, cfg, k):
        v = self.get_value(cfg) * k
        v = max(self.min_value, min(self.max_value, v))
        self.set_value(cfg, v)

    def op3_difference(self, cfg, cfg1, cfg2):
        v = self.get_value(cfg2) - self.get_value(cfg1)
        v = max(self.min_value, min(self.max_value, v))
        self.set_value(cfg, v)

    def opn_sum(self, cfg, *cfgs):
        v = sum([self.get_value(c) for c in cfgs])
        v = max(self.min_value, min(self.max_value, v))
        self.set_value(cfg, v)

    def search_space_size(self):
        if self.value_type is float:
            return 2 ** 32
        else:
            return self.max_value - self.min_value + 1


class IntegerParameter(NumericParameter):

    def __init__(self, name, min_value, max_value, **kwargs):
        kwargs['value_type'] = int
        super(IntegerParameter, self).__init__(name, min_value, max_value, **kwargs)

    def op3_swarm(self, cfg, cfg1, cfg2, c=1, c1=0.5,
                  c2=0.5, velocity=0, sigma=0.2, *args, **kwargs):
        vmin, vmax = self.legal_range(cfg)
        k = vmax - vmin
        v = velocity * c + (self.get_value(cfg1) - self.get_value(
            cfg)) * c1 * random.random() + (self.get_value(
            cfg2) - self.get_value(cfg)) * c2 * random.random()
        s = old_div(k, (1 + numpy.exp(-v))) + vmin
        p = random.gauss(s, sigma * k)
        p = int(min(vmax, max(round(p), vmin)))
        self.set_value(cfg, p)
        return v


class FloatParameter(NumericParameter):
    def __init__(self, name, min_value, max_value, **kwargs):
        kwargs['value_type'] = float
        super(FloatParameter, self).__init__(name, min_value, max_value, **kwargs)

    def op3_swarm(self, cfg, cfg1, cfg2, c=1, c1=0.5,
                  c2=0.5, velocity=0, *args, **kwargs):
        vmin, vmax = self.legal_range(cfg)
        v = velocity * c + (self.get_value(cfg1) - self.get_value(
            cfg)) * c1 * random.random() + (self.get_value(
            cfg2) - self.get_value(cfg)) * c2 * random.random()
        p = self.get_value(cfg) + v
        p = min(vmax, max(p, vmin))
        self.set_value(cfg, p)
        return v


class ScaledNumericParameter(NumericParameter):

    @abc.abstractmethod
    def _scale(self, v):
        return v

    @abc.abstractmethod
    def _unscale(self, v):
        return v

    def set_value(self, config, value):
        NumericParameter.set_value(self, config, self._unscale(value))

    def get_value(self, config):
        return self._scale(NumericParameter.get_value(self, config))

    def legal_range(self, config):
        return list(map(self._scale, NumericParameter.legal_range(self, config)))


class LogIntegerParameter(ScaledNumericParameter, FloatParameter):

    def _scale(self, v):
        return math.log(v + 1.0 - self.min_value, 2.0)

    def _unscale(self, v):
        v = 2.0 ** v - 1.0 + self.min_value
        v = int(round(v))
        return v

    def legal_range(self, config):
        low, high = NumericParameter.legal_range(self, config)
        return self._scale(low - 0.4999), self._scale(high + 0.4999)


class LogFloatParameter(ScaledNumericParameter, FloatParameter):

    def _scale(self, v):
        return math.log(v + 1.0 - self.min_value, 2.0)

    def _unscale(self, v):
        v = 2.0 ** v - 1.0 + self.min_value
        return v


class PowerOfTwoParameter(ScaledNumericParameter, IntegerParameter):

    def __init__(self, name, min_value, max_value, **kwargs):
        kwargs['value_type'] = int
        assert min_value >= 1
        assert math.log(min_value, 2) % 1 == 0
        assert math.log(max_value, 2) % 1 == 0
        super(PowerOfTwoParameter, self).__init__(name, min_value, max_value,
                                                  **kwargs)

    def _scale(self, v):
        return int(math.log(v, 2))

    def _unscale(self, v):
        return 2 ** int(v)

    def legal_range(self, config):
        return int(math.log(self.min_value, 2)), int(math.log(self.max_value, 2))

    def search_space_size(self):
        return int(math.log(self.max_value, 2) - math.log(self.min_value, 2)) + 1


class ComplexParameter(Parameter):

    def copy_value(self, src, dst):
        self._set(dst, copy.deepcopy(self._get(src)))

    def same_value(self, cfg1, cfg2):
        return self._get(cfg1) == self._get(cfg2)

    def hash_value(self, config):
        self.normalize(config)
        return hashlib.sha256(repr(self.get_value(config)).encode('utf-8')).hexdigest().encode('utf-8')

    def get_value(self, config):
        return self._get(config)

    def set_value(self, config, value):
        self._set(config, value)

    def op4_set_linear(self, cfg, cfg_a, cfg_b, cfg_c, a, b, c):
        if a != 1.0 and b == 1.0:
            a, cfg_a, b, cfg_b = b, cfg_b, a, cfg_a
        if a != 1.0 and c == 1.0:
            a, cfg_a, c, cfg_c = c, cfg_c, a, cfg_a

        if b < c:
            b, cfg_b, c, cfg_c = c, cfg_c, b, cfg_b
        if b != -c and a == -c:
            a, cfg_a, c, cfg_c = c, cfg_c, a, cfg_a

        if a == 1.0 and b == -c:
            self.copy_value(cfg_a, cfg)
            self.add_difference(cfg, b, cfg_b, cfg_c)
        else:
            self.op1_randomize(cfg)

    def add_difference(self, cfg_dst, scale, cfg_b, cfg_c):
        if not self.same_value(cfg_b, cfg_c):
            self.op1_randomize(cfg_dst)

    @abc.abstractmethod
    def op1_randomize(self, config):
        pass

    @abc.abstractmethod
    def seed_value(self):
        return


class BooleanParameter(ComplexParameter):
    def manipulators(self, config):
        return [self.op1_flip]

    def get_value(self, config):
        return self._get(config)

    def set_value(self, config, value):
        self._set(config, value)

    def op1_randomize(self, config):
        self._set(config, self.seed_value())

    def seed_value(self):
        return random.choice((True, False))

    def op1_flip(self, config):
        self._set(config, not self._get(config))

    def search_space_size(self):
        return 2

    def op3_swarm(self, cfg, cfg1, cfg2, c=1, c1=0.5,
                  c2=0.5, velocity=0, *args, **kwargs):
        v = velocity * c + (self.get_value(cfg1) - self.get_value(
            cfg)) * c1 * random.random() + (self.get_value(
            cfg2) - self.get_value(cfg)) * c2 * random.random()
        s = old_div(1, (1 + numpy.exp(-v)))
        p = (s - random.random()) > 0
        self.set_value(cfg, p)
        return v


class SwitchParameter(ComplexParameter):

    def __init__(self, name, option_count):
        self.option_count = option_count
        super(SwitchParameter, self).__init__(name)

    def op1_randomize(self, config):
        self._set(config, random.randrange(self.option_count))

    def seed_value(self):
        return random.randrange(self.option_count)

    def search_space_size(self):
        return max(1, self.option_count)


class EnumParameter(ComplexParameter):

    def __init__(self, name, options):
        super(EnumParameter, self).__init__(name)
        self.options = list(options)

    def op1_randomize(self, config):
        self._set(config, random.choice(self.options))

    def seed_value(self):
        return random.choice(self.options)

    def search_space_size(self):
        return max(1, len(self.options))


class PermutationParameter(ComplexParameter):

    def __init__(self, name, items):
        super(PermutationParameter, self).__init__(name)
        self._items = list(items)
        self.size = len(items)

    def op1_randomize(self, config):
        random.shuffle(self._get(config))
        self.normalize(config)

    def op1_small_random_change(self, config, p=0.25):
        cfg_item = self._get(config)
        for i in range(1, len(cfg_item)):
            if random.random() < p:
                cfg_item[i - 1], cfg_item[i] = cfg_item[i], cfg_item[i - 1]
        self.normalize(config)

    def seed_value(self):
        return list(self._items)

    def manipulators(self, config):
        return [self.op1_randomize, self.op1_small_random_change]

    def get_value(self, config):
        return self._get(config)

    def set_value(self, config, value):
        self._set(config, value)

    def search_space_size(self):
        return math.factorial(max(1, len(self._items)))

    def op3_cross(self, cfg, cfg1, cfg2, xchoice='op3_cross_OX1', strength=0.3,
                  *args, **kwargs):
        dd = int(round(self.size * strength))
        if dd < 1:
            log.warning('Crossover length too small. Cannot create new solution.')
        if dd >= self.size:
            log.warning('Crossover length too big. Cannot create new solution.')
        getattr(self, xchoice)(cfg, cfg1, cfg2, d=dd, *args, **kwargs)

    def op3_swarm(self, cfg, cfg1, cfg2, xchoice='op3_cross_OX1', c=0.5,
                  c1=0.5, c2=0.5, strength=0.3, velocity=0, *args, **kwargs):
        if random.uniform(0, 1) > c:
            if random.uniform(0, 1) < c1:
                self.op3_cross(cfg, cfg, cfg1, xchoice, strength)
            else:
                self.op3_cross(cfg, cfg, cfg2, xchoice, strength)

    def op2_random_swap(self, cfg, cfg1, *args, **kwargs):
        p = self.get_value(cfg1)[:]
        r = random.randint(0, len(p) - 1)
        s = random.randint(0, len(p) - 1)
        v1 = p[r]
        v2 = p[s]
        p[r] = v2
        p[s] = v1
        self.set_value(cfg, p)

    def op2_random_invert(self, cfg, cfg1, strength=0.3, *args, **kwargs):
        p = self.get_value(cfg1)[:]
        d = int(round(len(p) * strength))
        r = random.randint(0, len(p) - d)
        subpath = p[r:r + d][:]
        subpath.reverse()
        p[r:r + d] = subpath
        self.set_value(cfg, p)

    def op3_cross_PX(self, cfg, cfg1, cfg2, d=0):
        p1 = self.get_value(cfg1)
        p2 = self.get_value(cfg2)
        c1 = random.randint(2, len(p1))
        self.set_value(cfg, sorted(p1[:c1], key=lambda x: p2.index(x)) + p1[c1:])

    def op3_cross_PMX(self, cfg, cfg1, cfg2, d=0):
        if d == 0:
            d = max(1, int(round(self.size * 0.3)))
        p1 = self.get_value(cfg1)[:]
        p2 = self.get_value(cfg2)[:]

        r = random.randint(0, len(p1) - d)

        c1 = p1[r:r + d]
        c2 = p2[r:r + d]

        pnew = self.get_value(cfg1)[:]
        pnew[r:r + d] = c2

        candidate_indices = set(list(range(r)) + list(range(r + d, len(p1))))
        while c1 != []:
            n = c1[0]
            while c2[0] in c1:
                if n == c2[0]:
                    break
                link_idx = c1.index(c2[0])
                link = c2[link_idx]
                del c2[link_idx]
                del c1[link_idx]
                c2[0] = link

            if n != c2[0]:
                if n in c2:
                    c2[c2.index(n)] = c2[0]
                else:
                    for idx in candidate_indices:
                        if pnew[idx] == c2[0]:
                            pnew[idx] = c1[0]
                            candidate_indices.remove(idx)
                            break
            del c1[0]
            del c2[0]
        self.set_value(cfg, pnew)

    def op3_cross_CX(self, cfg, cfg1, cfg2, d=0):
        p1 = self.get_value(cfg1)
        p2 = self.get_value(cfg2)
        p = p1[:]

        s = random.randint(0, len(p1) - 1)
        i = s
        indices = set()

        while len(indices) < len(p1):
            indices.add(i)
            val = p1[i]
            i = p2.index(val)
            while i in indices:
                if i == s:
                    break
                i = p2[i + 1:].index(val) + i + 1
            if i == s:
                break

        for j in indices:
            p[j] = p2[j]

        self.set_value(cfg, p)

    def op3_cross_OX1(self, cfg, cfg1, cfg2, d=0):
        if d == 0:
            d = max(1, int(round(self.size * 0.3)))
        p1 = self.get_value(cfg1)
        p2 = self.get_value(cfg2)
        c1 = p1[:]
        c2 = p2[:]
        r = random.randint(0, len(
            p1) - d)
        [c1.remove(i) for i in p2[r:int(r + d)]]
        self.set_value(cfg, c1[:r] + p2[r:r + d] + c1[r:])

    def op3_cross_OX3(self, cfg, cfg1, cfg2, d=0):
        if d == 0:
            d = max(1, int(round(self.size * 0.3)))
        p1 = self.get_value(cfg1)
        p2 = self.get_value(cfg2)
        c1 = p1[:]
        c2 = p2[:]
        r1 = random.randint(0, len(p1) - d)
        r2 = random.randint(0, len(p1) - d)
        [c1.remove(i) for i in p2[r2:r2 + d]]
        self.set_value(cfg, c1[:r1] + p2[r2:r2 + d] + c1[r1:])

    def search_space_size(self):
        return math.factorial(max(1, len(self._items)))


class ScheduleParameter(PermutationParameter):
    def __init__(self, name, items, deps):
        super(ScheduleParameter, self).__init__(name, items)
        self.deps = dict((k, set(v)) for k, v in list(deps.items()))
        log.debug("ScheduleParameter(%s, %s, %s)", repr(name), repr(items),
                  repr(deps))
        self._expand_deps()

    def _expand_deps(self):
        fixed_point = False
        while not fixed_point:
            fixed_point = True
            for k in list(self.deps.keys()):
                oldlen = len(self.deps[k])
                for dep in list(self.deps[k]):
                    if dep in self.deps:
                        self.deps[k].update(self.deps[dep])
                if oldlen != len(self.deps[k]):
                    fixed_point = False

        items = set(self._items)
        for k, v in list(self.deps.items()):
            if k in v:
                raise Exception("ScheduleParameter('%s') cycle: %s depends on itself" %
                                (self.name, k))

            if v - items:
                raise Exception("ScheduleParameter('%s'): %s is unknown" %
                                (self.name, v - items))

        if set(self.deps.keys()) - items:
            raise Exception("ScheduleParameter('%s'): %s is unknown" %
                            (self.name, set(self.deps.keys()) - items))

    def is_topologically_sorted(self, values):
        used = set()
        for v in values:
            if v in self.deps and self.deps[v].union(used):
                return False
            used.add(v)
        return True

    def topologically_sorted_depth_first(self, values):
        if self.is_topologically_sorted(values):
            return values
        sorted_values = []
        used = set()
        deps = dict((k, sorted(v, key=values.index, reverse=True))
                    for k, v in list(self.deps.items()))

        def visit(v):
            if v in used:
                return
            if v in deps:
                for dv in deps[v]:
                    visit(dv)
            used.add(v)
            sorted_values.append(v)

        for v in reversed(values):
            visit(v)
        return list(reversed(sorted_values))

    def topologically_sorted(self, values):
        if self.is_topologically_sorted(values):
            return values
        deps = copy.deepcopy(self.deps)
        queue = collections.deque(reversed(values))
        sorted_values = []
        while queue:
            v = queue.popleft()
            if v in deps and deps[v]:
                queue.append(v)
            else:
                for k, d in list(deps.items()):
                    d.discard(v)
                    if not d:
                        del deps[k]
                sorted_values.append(v)

        return list(reversed(sorted_values))

    def normalize(self, cfg):
        self._set(cfg, self.topologically_sorted(self._get(cfg)))


class SelectorParameter(ComplexParameter):
    def __init__(self, name, choices, max_cutoff,
                 order_class=PermutationParameter,
                 offset_class=LogIntegerParameter):
        super(SelectorParameter, self).__init__(name)
        self.choices = choices
        self.max_cutoff = max_cutoff
        self.order_param = order_class('{0}/order'.format(name), choices)
        self.offset_params = [
            offset_class('{0}/offsets/{1}'.format(name, i), 0, max_cutoff)
            for i in range(len(choices) - 1)]

    def sub_parameters(self):
        return [self.order_param] + self.offset_params

    def seed_value(self):
        return {'order': self.order_param.seed_value(),
                'offsets': [co.seed_value() for co in self.offset_params]}

    def op1_randomize(self, config):
        random.choice(self.sub_parameters()).op1_randomize(config)

    def selector_iter(self, config):
        order = config[self.name]['order']
        yield (None, order[0])
        cutoff = 0
        for n, offset in enumerate(config[self.name]['offsets']):
            if offset > 0:
                cutoff += offset
                yield cutoff, order[n + 1]


class ParameterArray(ComplexParameter):

    def __init__(self, name, count, element_type, *args, **kwargs):
        super(ParameterArray, self).__init__(name)
        self.count = count

        self.sub_params = [
            element_type('{0}/{1}'.format(name, i), *args[i], **kwargs[i])
            for i in range(count)]

    def sub_parameters(self):
        return self.sub_params

    def seed_value(self):
        return [p.seed_value() for p in self.sub_params]

    def op1_randomize(self, config):
        random.choice(self.sub_parameters()).op1_randomize(config)


class BooleanParameterArray(ParameterArray):

    def __init__(self, name, count):
        super(BooleanParameterArray, self).__init__(name, count, BooleanParameter)

    def op3_swarm(self, cfg, cfg1, cfg2, *args, **kwargs):
        pass

    def op3_cross(self, cfg, cfg1, cfg2, *args, **kwargs):
        pass


class IntegerParameterArray(ParameterArray):

    def __init__(self, name, min_values, max_values):
        assert len(min_values) == len(max_values)
        super(IntegerParameterArray, self).__init__(name, len(min_values),
                                                    IntegerParameter,
                                                    min_value=min_values,
                                                    max_value=max_values)

    def op3_swarm(self, cfg, cfg1, cfg2, *args, **kwargs):
        pass

    def op3_cross(self, cfg, cfg1, cfg2, *args, **kwargs):
        pass


class Array(ComplexParameter):

    def __init__(self, name, size):
        super(Array, self).__init__(name)
        self.size = size

    def op3_cross(self, cfg, cfg1, cfg2, strength=0.3, *args, **kwargs):
        d = int(round(self.size * strength))
        if d < 1:
            log.debug('Crossover length too small. Cannot create new solution.')
        if d >= self.size:
            log.debug('Crossover length too big. Cannot create new solution.')
        p1 = self.get_value(cfg1)
        p2 = self.get_value(cfg2)
        r = random.randint(0, len(
            p1) - d)
        p = numpy.concatenate([p1[:r], p2[r:r + d], p1[r + d:]])
        self.set_value(cfg, p)

    def op3_swarm(self, cfg, cfg1, cfg2, c=1, c1=0.5,
                  c2=0.5, velocity=0, strength=0.3, *args, **kwargs):
        if random.uniform(0, 1) > c:
            if random.uniform(0, 1) < c1:
                self.op3_cross(cfg, cfg, cfg1, strength)
            else:
                self.op3_cross(cfg, cfg, cfg2, strength)

    def get_value(self, config):
        return self._get(config)

    def set_value(self, config, value):
        self._set(config, value)


class BooleanArray(Array):

    def op3_swarm_parallel(self, cfg, cfg1, cfg2, c=1,
                           c1=0.5, c2=0.5, velocities=0):
        vs = velocities * c + (self.get_value(cfg1) - self.get_value(
            cfg)) * c1 * random.random() + (self.get_value(
            cfg2) - self.get_value(cfg)) * c2 * random.random()
        ss = old_div(1, (1 + numpy.exp(-vs)))
        ps = (ss - numpy.random.rand(1, self.size)) > 0
        self.set_value(cfg, ps)
        return vs

    def op1_randomize(self, config):
        value = numpy.random.rand(1, self.size) > 0.5
        self._set(config, value)

    def seed_value(self):
        return numpy.random.rand(1, self.size) > 0.5


class FloatArray(Array):

    def __init__(self, name, size, fmax, fmin):
        super(FloatArray, self).__init__(name, size)
        self.fmax = fmax
        self.fmin = fmin

    def op1_randomize(self, config):
        value = numpy.random.rand(1, self.size) * (
                self.fmax - self.fmin) + self.fmin
        self._set(config, value)

    def seed_value(self):
        value = numpy.random.rand(1, self.size) * (
                self.fmax - self.fmin) + self.fmin
        return value

    def op3_swarm_parallel(self, cfg, cfg1, cfg2, c=1,
                           c1=0.5, c2=0.5, velocities=0):
        vs = velocities * c + (self.get_value(cfg1) - self.get_value(
            cfg)) * c1 * random.random() + (self.get_value(
            cfg2) - self.get_value(cfg)) * c2 * random.random()
        p = self.get_value(cfg) + vs
        p[p > self.fmax] = self.fmax
        p[p < self.fmin] = self.fmin
        self.set_value(cfg, p)
        return vs


class ManipulatorProxy(object):

    def __init__(self, manipulator, cfg):
        self.cfg = cfg
        self.manipulator = manipulator
        self.params = manipulator.parameters_dict(self.cfg)

    def keys(self):
        return list(self.params.keys())

    def __getitem__(self, k):
        return ParameterProxy(self.params[k], self.cfg)


class ParameterProxy(object):

    def __init__(self, param, cfg):
        self.cfg = cfg
        self.param = param

    def __getattr__(self, key):
        member = getattr(self.param, key)

        def param_method_proxy(*args, **kwargs):
            return member(self.cfg, *args, **kwargs)

        if callable(member):
            return param_method_proxy
        else:
            return member


def operators(param, num_parents):
    ops = []
    methods = inspect.getmembers(param, inspect.ismethod)
    for m in methods:
        name, obj = m
        if is_operator(name, num_parents):
            ops.append(name)
    return ops


def composable_operators(param, min_num_parents):
    if min_num_parents < 1:
        return []

    allowed_num_parents = ['n']
    for i in range(1, 5):
        if i > min_num_parents:
            break
        allowed_num_parents.append(str(i))

    ops = []
    methods = inspect.getmembers(param, inspect.ismethod)
    for m in methods:
        name, obj = m
        argspec = inspect.getargspec(obj)
        numargs = len(argspec.args) - (len(argspec.defaults) if argspec.defaults else 0)
        for num_parents in allowed_num_parents:
            if is_operator(name, num_parents):
                if num_parents == 'n':
                    if numargs == 3:
                        ops.append(name)
                else:
                    if numargs == (1 + int(num_parents)):
                        ops.append(name)
                break
    return ops


def is_operator(name, num_parents):
    return ('op' + num_parents + '_') == name[:4]


def all_operators():
    ops = {}
    for p in all_params():
        name, obj = p
        all_ops = []
        for num in ['1', '2', '3', '4', 'n']:
            all_ops += operators(obj, num)
        ops[name] = all_ops
    return ops


def all_params():
    params = inspect.getmembers(sys.modules[__name__], lambda x: inspect.isclass(
        x) and x.__module__ == __name__ and issubclass(x, Parameter))
    return params
