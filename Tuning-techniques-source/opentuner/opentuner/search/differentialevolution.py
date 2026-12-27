from __future__ import absolute_import
from __future__ import division

import logging
import random
import time
from builtins import map
from builtins import object
from builtins import range

from past.utils import old_div

from .technique import SearchTechnique
from .technique import register

log = logging.getLogger(__name__)
log.setLevel(logging.WARNING)


class PopulationMember(object):
    def __init__(self, config, submitted=True):
        self.config = config
        self.submitted = submitted
        self.timestamp = time.time()
        self.candidate_replacement = None

    def touch(self):
        self.timestamp = time.time()


class DifferentialEvolution(SearchTechnique):

    def __init__(self,
                 population_size=30,
                 cr=0.9,
                 n_cross=1,
                 information_sharing=1,
                 duplicate_retries=5,
                 *pargs, **kwargs):

        self.population_size = population_size
        self.cr = cr
        self.n_cross = n_cross
        self.information_sharing = information_sharing
        self.population = None
        self.duplicate_retries = duplicate_retries
        self.limit = None
        super(DifferentialEvolution, self).__init__(*pargs, **kwargs)

    @classmethod
    def get_hyper_parameters(cls):
        return ['population_size', 'cr', 'n_cross', 'information_sharing']

    def initial_population(self):
        self.population = [PopulationMember(
            self.driver.get_configuration(
                self.manipulator.random()), submitted=False)
            for z in range(self.population_size)]

    def oldest_pop_member(self):
        pop_without_replacements = [x for x in self.population if x.candidate_replacement is None]
        if not pop_without_replacements:
            return None
        pop_without_replacements.sort(key = lambda x: x.timestamp)
        return pop_without_replacements[0]

    def desired_configuration(self):
        if not self.population:
            self.initial_population()

        for p in self.population:
            if not p.submitted:
                p.submitted = True
                if p is self.population[-1]:
                    log.info('initial population testing done')
                return p.config

        oldest_pop_member = self.oldest_pop_member()
        if not oldest_pop_member:
            return None

        config = None
        for retry in range(self.duplicate_retries):
            config = self.driver.get_configuration(
                self.create_new_configuration(oldest_pop_member))
            if not self.driver.has_results(config):
                break

        oldest_pop_member.touch()
        oldest_pop_member.candidate_replacement = config
        self.limit = self.driver.objective.limit_from_config(
            oldest_pop_member.config)
        return oldest_pop_member.candidate_replacement

    def create_new_configuration(self, parent_pop_member):
        cfg = self.manipulator.copy(parent_pop_member.config.data)
        cfg_params = self.manipulator.proxy(cfg)

        shuffled_pop = list(set(self.population) - set([parent_pop_member]))

        if self.driver.best_result:
            shuffled_pop += ([PopulationMember(self.driver.best_result.configuration)]
                             * self.information_sharing)

        random.shuffle(shuffled_pop)
        x1, x2, x3 = list(map(lambda x: x.config.data, shuffled_pop[0:3]))

        use_f = old_div(random.random(), 2.0) + 0.5

        params = self.manipulator.param_names(cfg, x1, x2, x3)
        random.shuffle(params)
        for i, k in enumerate(params):
            if i < self.n_cross or random.random() < self.cr:
                cfg_params[k].op4_set_linear(x1, x2, x3, 1.0, use_f, -use_f)

        return cfg

    def handle_requested_result(self, result):
        for p in self.population:
            if p.candidate_replacement == result.configuration:
                if self.objective.lt(p.candidate_replacement, p.config):
                    p.config = p.candidate_replacement
                    log.info('better point')
                p.candidate_replacement = None


class DifferentialEvolutionAlt(DifferentialEvolution):
    def __init__(self, cr=0.2, **kwargs):
        kwargs['cr'] = cr
        super(DifferentialEvolutionAlt, self).__init__(**kwargs)


register(DifferentialEvolution())
register(DifferentialEvolutionAlt())
register(DifferentialEvolution(population_size=100, cr=0.2,
                               name='DifferentialEvolution_20_100'))
