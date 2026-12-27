from __future__ import division

import abc
import logging
import math
from builtins import filter
from builtins import map
from builtins import object
from builtins import range
from builtins import str
from collections import defaultdict
from functools import cmp_to_key

from past.utils import old_div

from .manipulator import Parameter
from .metatechniques import RecyclingMetaTechnique
from .technique import SequentialSearchTechnique, register

log = logging.getLogger(__name__)


class SimplexTechnique(SequentialSearchTechnique):

    def __init__(self, seed_cfg=None, *args, **kwargs):
        super(SimplexTechnique, self).__init__(*args, **kwargs)
        self.centroid = None
        self.last_simplex_points = None
        self.seed_cfg = seed_cfg
        self.simplex_points = []

    def calculate_centroid(self):
        sums = defaultdict(float)
        counts = defaultdict(int)

        for config in self.simplex_points:
            cfg = config.data
            for param in self.manipulator.parameters(cfg):
                if param.is_primitive():
                    sums[param.name] += param.get_unit_value(cfg)
                    counts[param.name] += 1

        centroid = self.manipulator.copy(self.simplex_points[0].data)
        for param in self.manipulator.parameters(centroid):
            if param.is_primitive():
                param.set_unit_value(centroid,
                                     old_div(sums[param.name], float(counts[param.name])))

        return centroid

    def cfg_to_str(self, cfg):
        params = list(filter(Parameter.is_primitive,
                             self.manipulator.parameters(cfg)))
        params.sort(key = lambda x: x.name)
        return str(tuple([x.get_unit_value(cfg) for x in params]))

    def debug_log(self):
        for i, config in enumerate(self.simplex_points):
            log.debug("simplex_points[%d] = %s", i, self.cfg_to_str(config.data))
        if self.centroid:
            log.debug("centroid = %s", self.cfg_to_str(self.centroid))

    def linear_point(self, p1, p2, scale):
        return self.manipulator.linear_config(1.0, p1, scale, p1, -scale, p2)

    def convergence_criterea(self):
        if self.rounds_since_novel_request > 3 * len(self.simplex_points) + 1:
            return True
        if self.last_simplex_points == self.simplex_points:
            return True
        self.last_simplex_points = list(self.simplex_points)
        return False

    def initial_simplex_seed(self):
        if self.seed_cfg is not None:
            return self.seed_cfg
        return self.manipulator.random()

    @abc.abstractmethod
    def initial_simplex(self):
        return []


class RandomInitialMixin(object):

    def initial_simplex(self):
        cfg0 = self.initial_simplex_seed()
        params = self.manipulator.parameters(cfg0)
        return [cfg0] + [self.manipulator.random()
                         for p in params
                         if p.is_primitive()]


class RightInitialMixin(object):

    def __init__(self, initial_unit_edge_length=0.1, *args, **kwargs):
        assert initial_unit_edge_length <= 0.5
        self.initial_unit_edge_length = initial_unit_edge_length
        super(RightInitialMixin, self).__init__(*args, **kwargs)

    def initial_simplex(self):
        cfg0 = self.initial_simplex_seed()
        simplex = [cfg0]
        params = self.manipulator.parameters(cfg0)
        params = [x for x in params if x.is_primitive()]
        for p in params:
            simplex.append(self.manipulator.copy(cfg0))
            v = p.get_unit_value(simplex[-1])
            if v <= 0.5:
                v += self.initial_unit_edge_length
            else:
                v -= self.initial_unit_edge_length
            p.set_unit_value(simplex[-1], v)
        return simplex


class RegularInitialMixin(object):

    def __init__(self, initial_unit_edge_length=0.1, *args, **kwargs):
        assert initial_unit_edge_length <= 0.5
        self.initial_unit_edge_length = initial_unit_edge_length
        super(RegularInitialMixin, self).__init__(*args, **kwargs)

    def initial_simplex(self):
        cfg0 = self.initial_simplex_seed()
        simplex = [cfg0]
        params = self.manipulator.parameters(cfg0)
        params = list([x for x in params if x.is_primitive()])
        if len(params) == 0:
            return simplex

        q = ((old_div((math.sqrt(len(params) + 1.0) - 1.0), (len(params) * math.sqrt(2.0))))
             * self.initial_unit_edge_length)
        p = q + ((old_div(1.0, math.sqrt(2.0))) * self.initial_unit_edge_length)

        base = [x.get_unit_value(cfg0) for x in params]
        for j in range(len(base)):
            if max(p, q) + base[j] > 1.0:
                base[j] *= -1.0

        for i in range(len(params)):
            simplex.append(self.manipulator.copy(cfg0))
            params[i].set_unit_value(simplex[-1], abs(base[i] + p))
            for j in range(i + 1, len(params)):
                params[j].set_unit_value(simplex[-1], abs(base[i] + q))

        return simplex


class NelderMead(SimplexTechnique):

    def __init__(self,
                 alpha=2.0,
                 gamma=2.0,
                 beta=0.5,
                 sigma=0.5,
                 *args, **kwargs):
        self.alpha = alpha
        self.gamma = gamma
        self.beta = beta
        self.sigma = sigma
        super(NelderMead, self).__init__(*args, **kwargs)

    @classmethod
    def get_hyper_parameters(cls):
        return ['alpha', 'gamma', 'beta', 'sigma']

    def main_generator(self):
        objective = self.objective
        driver = self.driver

        self.simplex_points = list(map(driver.get_configuration,
                                       self.initial_simplex()))

        if len(self.simplex_points) <= 1:
            log.warning("only 1 point in simplex, will not use %s", self.name)
            return

        log.debug("initial points")
        for p in self.simplex_points:
            self.yield_nonblocking(p)
        yield None

        while not self.convergence_criterea():
            self.simplex_points.sort(key=cmp_to_key(objective.compare))
            self.limit = objective.limit_from_config(self.simplex_points[-1])
            self.centroid = self.calculate_centroid()
            if log.isEnabledFor(logging.DEBUG):
                self.debug_log()

            reflection = self.reflection_point()
            yield reflection

            if objective.lt(reflection, self.simplex_points[0]):
                expansion = self.expansion_point(reflection)
                yield expansion

                if objective.lt(expansion, reflection):
                    log.debug("using expansion point")
                    self.simplex_points[-1] = expansion
                else:
                    log.debug("using reflection point (considered expansion)")
                    self.simplex_points[-1] = reflection

            elif objective.lt(reflection, self.simplex_points[1]):
                log.debug("using reflection point")
                self.simplex_points[-1] = reflection
            else:
                if objective.lte(reflection, self.simplex_points[-1]):
                    contract_base = reflection
                else:
                    contract_base = self.simplex_points[-1]

                contraction = self.contraction_point(contract_base)
                yield contraction

                if objective.lte(contraction, contract_base):
                    log.debug("using contraction point")
                    self.simplex_points[-1] = contraction
                else:
                    log.debug("performing shrink reduction")
                    self.perform_shrink_reduction()
                    for p in self.simplex_points:
                        self.yield_nonblocking(p)
                    yield None

    def reflection_point(self):
        return self.driver.get_configuration(
            self.linear_point(self.centroid,
                              self.simplex_points[-1].data,
                              self.alpha))

    def expansion_point(self, reflection):
        return self.driver.get_configuration(
            self.linear_point(self.centroid,
                              reflection.data,
                              -self.gamma))

    def contraction_point(self, contract_base):
        return self.driver.get_configuration(
            self.linear_point(self.centroid,
                              contract_base.data,
                              -self.beta))

    def perform_shrink_reduction(self):
        for i in range(1, len(self.simplex_points)):
            self.simplex_points[i] = self.driver.get_configuration(
                self.linear_point(self.simplex_points[0].data,
                                  self.simplex_points[i].data,
                                  -self.sigma))


class Torczon(SimplexTechnique):

    def __init__(self,
                 alpha=1.0,
                 gamma=2.0,
                 beta=0.5,
                 *args, **kwargs):
        self.alpha = alpha
        self.gamma = gamma
        self.beta = beta
        super(Torczon, self).__init__(*args, **kwargs)

    @classmethod
    def get_hyper_parameters(cls):
        return ['alpha', 'gamma', 'beta']

    def main_generator(self):
        objective = self.objective
        driver = self.driver

        self.simplex_points = list(map(driver.get_configuration,
                                       self.initial_simplex()))
        if len(self.simplex_points) <= 1:
            log.warning("only 1 point in simplex, will not use %s", self.name)
            return

        log.debug("initial points")
        for p in self.simplex_points:
            self.yield_nonblocking(p)
        yield None
        self.simplex_points.sort(key=cmp_to_key(objective.compare))

        while not self.convergence_criterea():
            self.limit = objective.limit_from_config(self.simplex_points[-1])

            if log.isEnabledFor(logging.DEBUG):
                self.debug_log()

            reflected = self.reflected_simplex()
            yield None
            reflected.sort(key=cmp_to_key(objective.compare))

            if reflected[0] is not self.simplex_points[0]:
                expanded = self.expanded_simplex()
                yield None
                expanded.sort(key=cmp_to_key(objective.compare))

                if objective.lt(expanded[0], reflected[0]):
                    log.debug("expansion performed")
                    self.simplex_points = expanded
                else:
                    log.debug("reflection performed")
                    self.simplex_points = reflected
            else:
                contracted = self.contracted_simplex()
                yield None
                contracted.sort(key=cmp_to_key(objective.compare))

                log.debug("contraction performed")
                self.simplex_points = contracted

    def scaled_simplex(self, scale):
        simplex = list(self.simplex_points)
        for i in range(1, len(simplex)):
            simplex[i] = self.driver.get_configuration(
                self.linear_point(simplex[0].data, simplex[i].data, scale))
            self.yield_nonblocking(simplex[i])
        return simplex

    def reflected_simplex(self):
        return self.scaled_simplex(self.alpha)

    def expanded_simplex(self):
        return self.scaled_simplex(self.gamma)

    def contracted_simplex(self):
        return self.scaled_simplex(-self.beta)


class RandomNelderMead(RandomInitialMixin, NelderMead):
    pass


class RightNelderMead(RightInitialMixin, NelderMead):
    pass


class RegularNelderMead(RegularInitialMixin, NelderMead):
    pass


class RandomTorczon(RandomInitialMixin, Torczon):
    pass


class RightTorczon(RightInitialMixin, Torczon):
    pass


class RegularTorczon(RegularInitialMixin, Torczon):
    pass


class MultiNelderMead(RecyclingMetaTechnique):
    def __init__(self):
        super(MultiNelderMead, self).__init__([RightNelderMead, RandomNelderMead,
                                               RegularNelderMead])


class MultiTorczon(RecyclingMetaTechnique):
    def __init__(self):
        super(MultiTorczon, self).__init__([RightTorczon, RandomTorczon,
                                            RegularTorczon])


register(RandomNelderMead())
register(RegularNelderMead())
register(RightNelderMead())
register(MultiNelderMead())
register(RandomTorczon())
register(RegularTorczon())
register(RightTorczon())
register(MultiTorczon())
