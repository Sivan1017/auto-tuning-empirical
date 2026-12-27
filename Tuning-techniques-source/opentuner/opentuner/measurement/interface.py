import abc
import argparse
import errno
import hashlib
import logging
import os
import signal
import subprocess
import threading
import time
from builtins import range
from multiprocessing.pool import ThreadPool

from future.utils import with_metaclass

try:
    import resource
except ImportError:
    resource = None

try:
    import fcntl
except ImportError:
    fcntl = None

import opentuner
from opentuner import resultsdb
from opentuner.resultsdb.models import *

log = logging.getLogger(__name__)

argparser = argparse.ArgumentParser(add_help=False)
argparser.add_argument('--parallel-compile', action='store_true',
                       default=False,
                       help="present if compiling can be done in parallel")

the_io_thread_pool = None


class MeasurementInterface(with_metaclass(abc.ABCMeta, object)):

    def __init__(self,
                 args=None,
                 project_name=None,
                 program_name='unknown',
                 program_version='unknown',
                 manipulator=None,
                 objective=None,
                 input_manager=None):
        self.args = args
        self._project = project_name
        self._program = program_name
        self._version = program_version
        self._objective = objective
        self._manipulator = manipulator
        self._input_manager = input_manager

        self.pids = []
        self.pid_lock = threading.Lock()
        self.parallel_compile = args.parallel_compile

    def compile(self, config_data, id):
        if self.parallel_compile:
            raise RuntimeError('MeasurementInterface.compile() not implemented for',
                               'parallel compilation')
        pass

    def run_precompiled(self, desired_result, input, limit, compile_result, id):
        if self.parallel_compile:
            raise RuntimeError('MeasurementInterface.run_precompiled() not implemented',
                               'for parallel compilation')
        pass

    def cleanup(self, id):
        pass

    def pre_process(self):
        pass

    def post_process(self):
        pass

    def extra_convergence_criteria(self, result):
        return False

    def compile_and_run(self, desired_result, input, limit):
        return self.run(desired_result, input, limit)

    def run(self, desired_result, input, limit):
        return opentuner.resultdb.models.Result()

    def save_final_config(self, config):
        try:
            config_str = repr(config.data)
            if len(config_str) > 256:
                config_str = config_str[:256] + '...'
            log.info('final configuration: %s', config_str)
            log.info('you may want to implement save_final_config(), to store this')
        except:
            log.error('error printing configuration', exc_info=True)

    def db_program_version(self, session):
        return resultsdb.models.ProgramVersion.get(
            session=session,
            project=self.project_name(),
            name=self.program_name(),
            version=self.program_version(),
            parameter_info=self.manipulator().parameters_to_json(),
        )

    def set_driver(self, measurement_driver):
        self.driver = measurement_driver

    def project_name(self):
        if self._project is not None:
            return self._project
        autoname = re.sub('(Measurement?)Interface$', '', self.__class__.__name__)
        if autoname:
            return autoname
        else:
            return 'unknown'

    def program_name(self):
        return self._program

    def program_version(self):
        return self._version

    def file_hash(self, filename):
        return hashlib.sha256(open(filename).read()).hexdigest()

    def manipulator(self):
        if self._manipulator is None:
            msg = ('MeasurementInterface.manipulator() must be implemented or a '
                   '"manipulator=..." must be provided to the constructor')
            log.error(msg)
            raise Exception(msg)
        return self._manipulator

    def objective(self):
        if self._objective is None:
            from ..search.objective import MinimizeTime

            return MinimizeTime()
        return self._objective

    def input_manager(self):
        if self._objective is None:
            from .inputmanager import FixedInputManager

            return FixedInputManager()
        return self._input_manager

    def seed_configurations(self):
        return []

    def kill_all(self):
        self.pid_lock.acquire()
        for pid in self.pids:
            goodkillpg(pid)
        self.pids = []
        self.pid_lock.release()

    def call_program(self, cmd, limit=None, memory_limit=None, **kwargs):
        the_io_thread_pool_init(self.args.parallelism)
        if limit is float('inf'):
            limit = None
        if type(cmd) in (str, str):
            kwargs['shell'] = True
        killed = False
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             preexec_fn=preexec_setpgid_setrlimit(memory_limit),
                             **kwargs)
        self.pid_lock.acquire()
        self.pids.append(p.pid)
        self.pid_lock.release()

        try:
            stdout_result = the_io_thread_pool.apply_async(p.stdout.read)
            stderr_result = the_io_thread_pool.apply_async(p.stderr.read)
            while p.returncode is None:
                if limit is None:
                    goodwait(p)
                elif limit and time.time() > t0 + limit:
                    killed = True
                    goodkillpg(p.pid)
                    goodwait(p)
                else:
                    sleep_for = limit - (time.time() - t0)
                    if not stdout_result.ready():
                        stdout_result.wait(sleep_for)
                    elif not stderr_result.ready():
                        stderr_result.wait(sleep_for)
                    else:
                        time.sleep(0.001)
                p.poll()
        except:
            if p.returncode is None:
                goodkillpg(p.pid)
            raise
        finally:
            self.pid_lock.acquire()
            if p.pid in self.pids:
                self.pids.remove(p.pid)
            self.pid_lock.release()

        t1 = time.time()
        return {'time': float('inf') if killed else (t1 - t0),
                'timeout': killed,
                'returncode': p.returncode,
                'stdout': stdout_result.get(),
                'stderr': stderr_result.get()}

    def prefix_hook(self, session):
        pass

    @classmethod
    def main(cls, args, *pargs, **kwargs):
        from opentuner.tuningrunmain import TuningRunMain

        return TuningRunMain(cls(args, *pargs, **kwargs), args).main()


class DefaultMeasurementInterface(MeasurementInterface):
    def run(self, desired_result, input, limit):
        raise RuntimeError('MeasurementInterface.run() not implemented')


def preexec_setpgid_setrlimit(memory_limit):
    if resource is not None:
        def _preexec():
            os.setpgid(0, 0)
            try:
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            except ValueError:
                pass
            if memory_limit:
                try:
                    (soft, hard) = resource.getrlimit(resource.RLIMIT_AS)
                    resource.setrlimit(resource.RLIMIT_AS, (min(soft, memory_limit),
                                                            min(hard, memory_limit)))
                except ValueError:
                    pass

        return _preexec


def the_io_thread_pool_init(parallelism=1):
    global the_io_thread_pool
    if the_io_thread_pool is None:
        the_io_thread_pool = ThreadPool(2 * parallelism)
        the_io_thread_pool.map(int, list(range(2 * parallelism)))


def goodkillpg(pid):
    log.debug("killing pid %d", pid)
    try:
        if hasattr(os, 'killpg'):
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except:
        log.error('error killing process %s', pid, exc_info=True)


def goodwait(p):
    while True:
        try:
            rv = p.wait()
            return rv
        except OSError as e:
            if e.errno != errno.EINTR:
                raise
