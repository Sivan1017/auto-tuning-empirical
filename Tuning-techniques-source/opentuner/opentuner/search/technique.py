from __future__ import absolute_import
from __future__ import print_function

import abc
import argparse
import logging
import os
import random
import sys
from builtins import map
from builtins import next
from builtins import str
from datetime import datetime
from importlib import import_module

from future.utils import with_metaclass

from opentuner.resultsdb.models import *
from .plugin import SearchPlugin

log = logging.getLogger(__name__)

argparser = argparse.ArgumentParser(add_help=False)
argparser.add_argument('--technique', '-t', action='append',
                       help="which technique to use")
argparser.add_argument('--list-techniques', '-lt', action='store_true',
                       help="list techniques available and exit")
argparser.add_argument('--generate-bandit-technique', '-gbt', action='store_true',
                       help="randomly generate a bandit to use")


class SearchTechniqueBase(with_metaclass(abc.ABCMeta, object)):

    def __init__(self, name=None):
        super(SearchTechniqueBase, self).__init__()
        if name:
            self.name = name
        else:
            self.name = self.default_name()

    def is_ready(self):
        return True

    def default_name(self):
        return self.__class__.__name__

    def handle_requested_result(self, result):
        pass

    @abc.abstractmethod
    def set_driver(self, driver):
        return

    @abc.abstractmethod
    def desired_result(self):
        return


class SearchTechnique(SearchPlugin, SearchTechniqueBase):

    def __init__(self, *pargs, **kwargs):
        super(SearchTechnique, self).__init__(*pargs, **kwargs)
        self.driver = None
        self.manipulator = None
        self.objective = None
        self.request_count = 0

    def set_driver(self, driver):
        super(SearchTechnique, self).set_driver(driver)
        self.manipulator = driver.manipulator
        self.objective = driver.objective
        driver.add_plugin(self)

    def desired_result(self):
        cfg = self.desired_configuration()
        if cfg is None:
            return None
        if cfg is False:
            return False
        if type(cfg) is Configuration:
            config = cfg
        else:
            config = self.driver.get_configuration(cfg)
        desired = DesiredResult(configuration=config,
                                requestor=self.name,
                                generation=self.driver.generation,
                                request_date=datetime.now(),
                                tuning_run=self.driver.tuning_run)
        if hasattr(self, 'limit'):
            desired.limit = self.limit
        self.driver.register_result_callback(desired, self.handle_requested_result)
        self.request_count += 1
        return desired

    @abc.abstractmethod
    def desired_configuration(self):
        return dict()

    def handle_requested_result(self, result):
        pass

    def default_generated_name(self):
        return self.base_name()

    def use_default_generated_name(self):
        self.name = self.default_generated_name()

    def base_name(self):
        out = [self.__class__.__name__]
        for hyper_parameter in self.get_hyper_parameters():
            try:
                out.append(hyper_parameter + ',' + str(getattr(self, hyper_parameter)))
            except AttributeError:
                log.error("Uninitialized hyper-parameter %s for technique %s.",
                          hyper_parameter, self.__class__.__name__)

        return ';'.join(out)

    @classmethod
    def get_hyper_parameters(cls):
        return []

    @classmethod
    def generate_technique(cls, manipulator=None, *args, **kwargs):
        t = cls(*args, **kwargs)
        t.use_default_generated_name()
        return t


class PureRandom(SearchTechnique):

    def desired_configuration(self):
        return self.manipulator.random()


class AsyncProceduralSearchTechnique(SearchTechnique):
    def __init__(self, *pargs, **kwargs):
        super(AsyncProceduralSearchTechnique, self).__init__(*pargs, **kwargs)
        self.gen = None
        self.done = False
        self.latest_results = []

    def call_main_generator(self):
        return self.main_generator()

    def desired_configuration(self):
        if self.gen is None:
            log.debug("%s: creating generator", self.name)
            self.gen = self.call_main_generator()
        if not self.done:
            try:
                return next(self.gen)
            except StopIteration:
                log.debug("%s: generator finished", self.name)
                self.done = True
        return None

    @abc.abstractmethod
    def main_generator(self):
        pass

    def is_ready(self):
        return not self.done


class SequentialSearchTechnique(AsyncProceduralSearchTechnique):
    def __init__(self, novelty_threshold=50, reset_threshold=500, *pargs, **kwargs):
        super(SequentialSearchTechnique, self).__init__(*pargs, **kwargs)
        self.pending_tests = []
        self.novelty_threshold = novelty_threshold
        self.rounds_since_novel_request = 0
        self.reset_threshold = reset_threshold

    def yield_nonblocking(self, cfg):
        if cfg:
            self.pending_tests.append(cfg)

    def call_main_generator(self):
        subgen = self.main_generator()
        self.rounds_since_novel_request = 0
        while True:
            self.rounds_since_novel_request += 1
            if (self.rounds_since_novel_request % self.novelty_threshold) == 0:
                log.warning("%s has not requested a new result for %d rounds",
                            self.name, self.rounds_since_novel_request)
                if (self.rounds_since_novel_request > self.reset_threshold):
                    log.warning("%s is being reset", self.name)
                    subgen = self.main_generator()
                    self.rounds_since_novel_request = 0
                yield None
            try:
                p = next(subgen)
                if p:
                    self.pending_tests.append(p)
            except StopIteration:
                return
            finally:
                for p in self.pending_tests:
                    if not self.driver.has_results(p):
                        self.rounds_since_novel_request = 0
                        yield p

            c = 0
            while self.pending_tests:
                log.debug("%s: waiting for %d pending tests",
                          self.name, len(self.pending_tests))
                c += 1
                if (c % 100) == 0:
                    log.error("%s: still waiting for %d pending tests (c=%d)",
                              self.name, len(self.pending_tests), c)

                self.pending_tests = [x for x in self.pending_tests if not self.driver.has_results(x)]
                if self.pending_tests:
                    self.rounds_since_novel_request = 0
                    yield False


the_registry = list()

the_generator_registry = list()


def register(t):
    the_registry.append(t)


def register_generator(cls, generator_weight=1.0, *args, **kwargs):
    the_generator_registry.append(((cls, args, kwargs), generator_weight))


register(PureRandom())


def get_random_generator_technique(generators=None, manipulator=None):
    if generators is None:
        techniques, generators = all_techniques()
    g, args, kwargs = weighted_choice(generators)
    return g.generate_technique(manipulator, *args, **kwargs)


def weighted_choice(choices):
    total = sum(w for c, w in choices)
    r = random.uniform(0, total)
    upto = 0
    for c, w in choices:
        upto += w
        if upto > r:
            return c
    return random.choice([c for c, w in choices])


def all_techniques():
    for f in sorted(os.listdir(os.path.dirname(__file__))):
        m = re.match(r'^(.*)[.]py$', f)
        if m:
            import_module('opentuner.search.' + m.group(1))

    return the_registry, the_generator_registry


def get_enabled(args):
    techniques, generators = all_techniques()
    if args.list_techniques:
        for t in techniques:
            print(t.name)
        sys.exit(0)

    if not args.technique:
        args.technique = ['AUCBanditMetaTechniqueA']

    for unknown in set(args.technique) - set(map(lambda x: x.name, techniques)):
        log.error('unknown technique %s', unknown)
        raise Exception('Unknown technique: --technique={}'.format(unknown))

    return [t for t in techniques if t.name in args.technique]


def get_root(args):
    from .metatechniques import RoundRobinMetaSearchTechnique
    enabled = get_enabled(args)
    if len(enabled) == 1:
        return enabled[0]
    return RoundRobinMetaSearchTechnique(get_enabled(args))
