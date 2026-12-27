from opentuner.search import technique


class PatternSearch(technique.SequentialSearchTechnique):
    def __init__(self, initial_step_size=0.4):
        super(PatternSearch, self).__init__()
        self.initial_step_size = initial_step_size

    def main_generator(self):

        objective = self.objective
        driver = self.driver
        manipulator = self.manipulator

        step_size = self.initial_step_size

        if driver.best_result is None:
            center = driver.get_configuration(manipulator.random())
        else:
            center = driver.best_result.configuration
            self.yield_nonblocking(center)

        while True:
            points = list()
            for param in manipulator.parameters(center.data):
                if param.is_primitive():
                    unit_value = param.get_unit_value(center.data)

                    if unit_value > 0.0:
                        down_cfg = manipulator.copy(center.data)
                        param.set_unit_value(down_cfg, max(0.0, unit_value - step_size))
                        down_cfg = driver.get_configuration(down_cfg)
                        self.yield_nonblocking(down_cfg)
                        points.append(down_cfg)

                    if unit_value < 1.0:
                        up_cfg = manipulator.copy(center.data)
                        param.set_unit_value(up_cfg, min(1.0, unit_value + step_size))
                        up_cfg = driver.get_configuration(up_cfg)
                        self.yield_nonblocking(up_cfg)
                        points.append(up_cfg)

                else:
                    for mutate_function in param.manipulators(center.data):
                        cfg = manipulator.copy(center.data)
                        mutate_function(cfg)
                        cfg = driver.get_configuration(cfg)
                        self.yield_nonblocking(cfg)
                        points.append(cfg)

            yield None

            if objective.lt(driver.best_result.configuration, center):
                center = driver.best_result.configuration
            else:
                step_size /= 2.0


technique.register(PatternSearch())
