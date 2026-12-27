from datetime import datetime

from opentuner import tuningrunmain


class TuningRunManager(tuningrunmain.TuningRunMain):

    def __init__(self, measurement_interface, args, **kwargs):
        super(TuningRunManager, self).__init__(measurement_interface, args, **kwargs)
        self.init()
        self.tuning_run.state = 'RUNNING'
        self.commit(force=True)
        self.search_driver.external_main_begin()

    def get_next_desired_result(self):
        dr = self.measurement_driver.query_pending_desired_results().first()
        if dr is None:
            self.search_driver.external_main_generation()
            dr = self.measurement_driver.query_pending_desired_results().first()
            if dr is None:
                return None
        self.measurement_driver.claim_desired_result(dr)
        dr.limit = self.measurement_driver.run_time_limit(dr)
        return dr

    def get_desired_results(self):
        drs = self.measurement_driver.query_pending_desired_results().all()
        if len(drs) == 0:
            self.search_driver.external_main_generation()
            drs = self.measurement_driver.query_pending_desired_results().all()
            if len(drs) == 0:
                return []
        for dr in drs:
            self.measurement_driver.claim_desired_result(dr)
            dr.limit = self.measurement_driver.run_time_limit(dr)

        return drs

    def report_result(self, desired_result, result, result_input=None):
        self.measurement_driver.report_result(desired_result, result, result_input)

    def get_best_configuration(self):
        try:
            return self.search_driver.best_result.configuration.data
        except AttributeError:
            return None

    def get_best_result(self):
        try:
            return self.search_driver.best_result
        except AttributeError:
            return None

    def finish(self):
        self.search_driver.external_main_end()
        self.measurement_interface.save_final_config(
            self.search_driver.best_result.configuration)
        self.tuning_run.final_config = self.search_driver.best_result.configuration
        self.tuning_run.state = 'COMPLETE'
        self.tuning_run.end_date = datetime.now()
        self.commit(force=True)
        self.session.close()
