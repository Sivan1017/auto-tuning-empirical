from __future__ import division

import math
import random
from builtins import range
from functools import cmp_to_key

from past.utils import old_div

from opentuner.search import technique

DEFAULT_INTERVAL = 100


class PseudoAnnealingSearch(technique.SequentialSearchTechnique):
    def __init__(self,
                 temps=[30, 0],
                 intervals=[],
                 loop=True,
                 *pargs, **kwargs):
        ext_intervals = list(intervals)
        for i in range(len(temps) - len(intervals) - 1):
            ext_intervals.append(DEFAULT_INTERVAL)

        cool_schedule = [temps[0]]
        for i in range(len(temps) - 1):
            step = old_div((float(temps[i + 1]) - temps[i]), ext_intervals[i])
            for j in range(ext_intervals[i]):
                cool_schedule.append(max(cool_schedule[-1] + step, 0))

        self.cool_schedule = cool_schedule
        self.loop = loop
        self.scaling = 50

        super(PseudoAnnealingSearch, self).__init__(*pargs, **kwargs)

    def main_generator(self):
        objective = self.objective
        driver = self.driver
        manipulator = self.manipulator

        state = driver.get_configuration(manipulator.random())
        yield state
        counter = 0
        max_time = len(self.cool_schedule) - 1
        has_rel = objective.relative(state, state) is not None
        has_rel = False

        while True:
            temp = self.cool_schedule[min(counter, max_time)]
            step_size = math.exp(old_div(-(20 + old_div(counter, 100)), (temp + 1)))

            points = list()
            points.append(state)
            for param in manipulator.parameters(state.data):
                if param.is_primitive():
                    unit_value = param.get_unit_value(state.data)
                    if unit_value > 0.0:
                        down_cfg = manipulator.copy(state.data)
                        param.set_unit_value(down_cfg, max(0.0, unit_value - step_size * random.random()))
                        down_cfg = driver.get_configuration(down_cfg)
                        self.yield_nonblocking(down_cfg)
                        points.append(down_cfg)

                    if unit_value < 1.0:
                        up_cfg = manipulator.copy(state.data)
                        param.set_unit_value(up_cfg, min(1.0, unit_value + step_size * random.random()))
                        up_cfg = driver.get_configuration(up_cfg)
                        self.yield_nonblocking(up_cfg)
                        points.append(up_cfg)
                else:
                    for mutate_function in param.manipulators(state.data):
                        cfg = manipulator.copy(state.data)
                        mutate_function(cfg)
                        cfg = driver.get_configuration(cfg)
                        self.yield_nonblocking(cfg)
                        points.append(cfg)
            yield None

            if has_rel:
                while True:
                    if len(points) == 0:
                        state = driver.best_result.configuration
                        break
                    candidate = points.pop(random.randint(0, len(points) - 1))
                    if random.random() < AcceptanceFunction(1, objective.relative(candidate,
                                                                                  driver.best_result.configuration),
                                                            temp, self.scaling):
                        state = candidate
                        break
            else:
                points.sort(key=cmp_to_key(objective.compare))

                sel = 0
                while AcceptanceFunction(0, 1, temp, 1) > random.random():
                    sel += 1
                state = points[sel % len(points)]

                if AcceptanceFunction(0, 1, temp, 1) < .0001 and objective.lt(driver.best_result.configuration, state):
                    state = driver.best_result.configuration

            counter += 1
            if counter > max_time and self.loop:
                counter = counter - max_time


def AcceptanceFunction(e, e_new, temp, scaling):
    if e >= e_new:
        return 1
    if temp == 0:
        return 0
    if scaling * (e_new - e) / temp > 10:
        return 0
    return math.exp(scaling * (e - e_new) / temp)


technique.register(PseudoAnnealingSearch())
