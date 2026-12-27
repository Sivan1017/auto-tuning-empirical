from __future__ import absolute_import

import time
from functools import reduce

from future.utils import with_metaclass
from past.builtins import cmp

from opentuner.search.manipulator import Parameter
from .manipulator import *
from .technique import SequentialSearchTechnique
from .technique import register
from .technique import register_generator


class PopulationMember(object):

    def __init__(self, config):
        self.config = config
        self.timestamp = time.time()

    def touch(self):
        self.timestamp = time.time()


class ComposableEvolutionaryTechnique(with_metaclass(abc.ABCMeta, SequentialSearchTechnique)):

    def __init__(self,
                 operator_map={},
                 population_size=50,
                 initial_configs=None,
                 *pargs,
                 **kwargs):
        super(ComposableEvolutionaryTechnique, self).__init__(*pargs, **kwargs)

        self.initial_configurations = initial_configs
        self.population_size = population_size
        self.operator_map = operator_map

    def set_operator_map(self, operator_map):
        self.operator_map = operator_map

    @classmethod
    def get_hyper_parameters(cls):
        return ['population_size']

    def default_generated_name(self):
        parts = [self.base_name()]
        for param in sorted(self.operator_map, cmp=lambda x, y: cmp(x.__name__, y.__name__)):
            subparts = [param.__name__]
            operator_info = self.operator_map[param]
            subparts.append(operator_info['op_name'])
            args = list(operator_info['args'])
            kwargs = operator_info['kwargs']
            args.append([(k, kwargs[k]) for k in sorted(kwargs)])
            subparts.append(json.dumps(args, separators=(',', ':')))
            parts.append(';'.join(subparts))
        return ' '.join(parts)

    def make_population_member(self, config):
        return PopulationMember(config)

    def select_parameters(self, params):
        return params

    @abc.abstractmethod
    def minimum_number_of_parents(self):
        return 1

    @abc.abstractmethod
    def get_parents(self, population):
        pass

    @abc.abstractmethod
    def update_population(self, config, population):
        pass

    def get_initial_population(self):
        init_configs = self.initial_configurations
        if not init_configs:
            init_configs = [self.manipulator.random() for i in range(self.population_size)]
        return [PopulationMember(config) for config in init_configs]

    def lt(self, cfg_a, cfg_b):

        def config(cfg):
            return self.driver.get_configuration(cfg)

        return self.objective.lt(config(cfg_a), config(cfg_b))

    def lte(self, cfg_a, cfg_b):

        def config(cfg):
            return self.driver.get_configuration(cfg)

        return self.objective.lte(config(cfg_a), config(cfg_b))

    def get_global_best_configuration(self):
        if (self.driver.best_result is not None and
                self.driver.best_result.state == 'OK'):
            return self.manipulator.copy(self.driver.best_result.configuration.data)
        else:
            return self.manipulator.random()

    def get_default_operator(self, param_type):
        return {'op_name': 'op1_nop', 'args': [], 'kwargs': {}}

    @classmethod
    def add_to_map(cls, operator_map, param_type, operator_name, *args, **kwargs):
        if (isinstance(param_type, Parameter)):
            ptype = type(param_type)
        elif (type(param_type) == str):
            ptype = reduce(getattr, param_type.split("."), sys.modules[__name__])
        else:
            ptype = param_type;

        operator_map[ptype] = {'op_name': operator_name, 'args': args, 'kwargs': kwargs}

    def main_generator(self):
        min_parents = self.minimum_number_of_parents();

        def get_driver_configuration(cfg):
            return self.driver.get_configuration(cfg)

        population = self.get_initial_population()

        for p in population:
            yield get_driver_configuration(p.config)

        while True:
            parents = self.get_parents(population)
            if len(parents) < min_parents:
                log.error("%s: Number of parents returned %d is less than the guaranteed"
                          + " minimum returned by minimum_number_of_parents() %d. ",
                          self.name, len(parents), min_parents)
                while True:
                    yield None

            params = self.select_parameters(self.manipulator.params)
            config = self.get_new_config(parents, params)
            yield get_driver_configuration(config)

            population = self.update_population(config, population)

            for p in population:
                if not self.driver.has_results(get_driver_configuration(p.config)):
                    yield get_driver_configuration(p.config)

    def get_new_config(self, parents, params):
        for param in params:
            self.apply_operator(param, parents)
        return parents[0]

    def apply_operator(self, param, parents):
        x = self.get_operator(type(param))

        operator_name = x['op_name']
        if not self.is_valid_operator(type(param), operator_name):
            return

        num_parents_required = operator_name[2]
        if num_parents_required == 'n':
            args = parents[0] + [parents[1:]]
        else:
            num_parents_required = int(num_parents_required)
            args = parents[:num_parents_required]
        args.extend(x['args'])

        kwargs = x['kwargs']

        getattr(param, operator_name)(*args, **kwargs)

    def get_operator(self, param_type):
        if param_type in self.operator_map:
            return self.operator_map[param_type]
        return self.get_default_operator(param_type)

    def is_valid_operator(self, param_type, operator_name):
        if not hasattr(param_type, operator_name):
            log.error("%s: %s is not a valid operator for Parameter type %s",
                      self.name, operator_name, param_type.__name__)
            return False

        if operator_name[:3] not in ['op1', 'op2', 'op3', 'op4', 'opn']:
            log.error("%s: %s is not a valid operator for Parameter type %s",
                      self.name, operator_name, param_type.__name__)
            return False

        num_parents_required = operator_name[2]
        if num_parents_required == 'n':
            return True

        num_parents_required = int(num_parents_required)
        minimum_number_of_parents = self.minimum_number_of_parents()

        if num_parents_required > minimum_number_of_parents:
            log.error("%s: %s for Parameter type %s requires more input configs "
                      + "than minimum number of parents, %d, produced by this technique",
                      self.name, operator_name, param_type.__name__, minimum_number_of_parents)
            return False

        return True

    @classmethod
    def generate_technique(cls, manipulator=None, *args, **kwargs):
        from .manipulator import composable_operators
        t = cls(*args, **kwargs)
        if manipulator is None:
            return t

        paramset = set()
        for p in manipulator.params:
            paramset.add(type(p))

        operator_map = {}
        for param in paramset:
            operators = composable_operators(param, t.minimum_number_of_parents())
            ComposableEvolutionaryTechnique.add_to_map(operator_map, param, random.choice(operators))

        t.set_operator_map(operator_map)
        t.use_default_generated_name()
        return t


class RandomThreeParentsComposableTechnique(ComposableEvolutionaryTechnique):

    def __init__(self, cr=0.9, must_mutate_count=1, information_sharing=1, *pargs, **kwargs):
        super(RandomThreeParentsComposableTechnique, self).__init__(*pargs, **kwargs)
        self.cr = cr
        self.must_mutate_count = must_mutate_count
        self.information_sharing = information_sharing

    @classmethod
    def get_hyper_parameters(cls):
        return ['population_size', 'cr', 'must_mutate_count', 'information_sharing']

    def minimum_number_of_parents(self):
        return 4

    def get_parents(self, population):
        self.use_f = random.random()
        population.sort(key = lambda x: x.timestamp)

        cfg = self.manipulator.copy(population[0].config)

        shuffled_population = list(map(lambda x : x.config, population[1:]))
        shuffled_population += ([self.get_global_best_configuration()]
                                * self.information_sharing)
        random.shuffle(shuffled_population)

        return [cfg] + shuffled_population[0:3]

    def update_population(self, config, population):
        population.sort(key = lambda x: x.timestamp)
        if self.lt(config, population[0].config):
            population[0].config = config

        population[0].touch()

        return population

    def select_parameters(self, params):
        random.shuffle(params)
        ret_list = params[:self.must_mutate_count]
        for param in params[self.must_mutate_count:]:
            if random.random() < self.cr:
                ret_list.append(param)
        return ret_list

    def get_default_operator(self, param_type):
        return {'op_name': 'op4_set_linear', 'args': [1.0, self.use_f, -self.use_f], 'kwargs': {}}


class GreedyComposableTechnique(ComposableEvolutionaryTechnique):

    def __init__(self,
                 mutation_rate=0.1,
                 must_mutate_count=1,
                 population_size=10,
                 *pargs, **kwargs):
        super(GreedyComposableTechnique, self).__init__(*pargs, **kwargs)
        self.mutation_rate = mutation_rate
        self.must_mutate_count = must_mutate_count
        self.population_size = population_size

    @classmethod
    def get_hyper_parameters(cls):
        return ['mutation_rate', 'must_mutate_count']

    def minimum_number_of_parents(self):
        return 4

    def get_parents(self, population):
        population.sort(key = lambda x: x.timestamp)

        cfg = self.manipulator.copy(population[0].config)
        cfgs = [self.get_global_best_configuration(), cfg] * 2
        random.shuffle(cfgs)
        return cfgs

    def update_population(self, config, population):
        population.sort(key = lambda x: x.timestamp)
        if self.lt(config, population[0].config):
            population[0].config = config

        population[0].touch()

        return population

    def select_parameters(self, params):
        random.shuffle(params)
        ret_list = params[:self.must_mutate_count]
        for param in params[self.must_mutate_count:]:
            if random.random() < self.mutation_rate:
                ret_list.append(param)
        return ret_list

    def get_default_operator(self, param_type):
        return {'op_name': 'op1_randomize', 'args': [], 'kwargs': {}}


register(RandomThreeParentsComposableTechnique(name='ComposableDiffEvolution',
                                               population_size=30))
register_generator(RandomThreeParentsComposableTechnique)
register_generator(GreedyComposableTechnique)

op_map = {}
ComposableEvolutionaryTechnique.add_to_map(op_map,
                                           PermutationParameter,
                                           "op3_cross", xchoice='op3_cross_CX')
ComposableEvolutionaryTechnique.add_to_map(op_map,
                                           "FloatArray",
                                           "op3_cross", strength=0.4)
register(RandomThreeParentsComposableTechnique(name='ComposableDiffEvolutionCX',
                                               operator_map=op_map,
                                               population_size=30))
