from __future__ import print_function

import argparse
import logging
from builtins import str

import opentuner
from opentuner.measurement import MeasurementInterface
from opentuner.search.manipulator import (ConfigurationManipulator,
                                          IntegerParameter)

log = logging.getLogger(__name__)

parser = argparse.ArgumentParser(parents=opentuner.argparsers())

parser.add_argument('--size', type=int, default=800,
                    help='dimensions for the HPL matrix')
parser.add_argument('--nprocs', type=int, default=4,
                    help='number of processors for each HPL run (minimum=4)')
parser.add_argument('--xhpl', type=str, default="hpl-2.1/bin/OSX/xhpl",
                    help='location of xhpl binary')


class HPLinpack(MeasurementInterface):
    def run(self, desired_result, input, limit):
        self.output_hpl_datfile(desired_result.configuration.data)
        import subprocess
        binary = self.args.xhpl
        subprocess.call(["mpirun", "-np", str(self.args.nprocs), binary])

        val = self.get_time_from_hpl_output()

        return opentuner.resultsdb.models.Result(time=val)

    def manipulator(self):
        manipulator = ConfigurationManipulator()
        manipulator.add_parameter(IntegerParameter("blocksize", 1, 64))
        manipulator.add_parameter(IntegerParameter("row_or_colmajor_pmapping", 0, 1))
        manipulator.add_parameter(IntegerParameter("pfact", 0, 2))
        manipulator.add_parameter(IntegerParameter("nbmin", 1, 4))
        manipulator.add_parameter(IntegerParameter("ndiv", 2, 2))
        manipulator.add_parameter(IntegerParameter("rfact", 0, 4))
        manipulator.add_parameter(IntegerParameter("bcast", 0, 5))
        manipulator.add_parameter(IntegerParameter("depth", 0, 4))
        manipulator.add_parameter(IntegerParameter("swap", 0, 2))
        manipulator.add_parameter(IntegerParameter("swapping_threshold", 64, 128))
        manipulator.add_parameter(IntegerParameter("L1_transposed", 0, 1))
        manipulator.add_parameter(IntegerParameter("U_transposed", 0, 1))
        manipulator.add_parameter(IntegerParameter("mem_alignment", 4, 16))

        return manipulator

    def output_hpl_datfile(self, params):
        params["size"] = self.args.size
        from mako.template import Template
        template = Template(filename="HPL.dat.mako")
        with open("HPL.dat", "w") as f:
            f.write(template.render(**params))

    def get_time_from_hpl_output(self, fname="HPL.out"):
        elapsed = 0.0
        with open(fname) as f:
            line = f.readline()
            while (line[0:3] != "T/V"):
                line = f.readline()
            line = f.readline()
            while (line[0:3] != "T/V"):
                line = f.readline()
            f.readline()
            splitted = f.readline().split()
            elapsed = float(splitted[5])

        return elapsed

    def program_name(self):
        return "HPL"

    def program_version(self):
        return "size=%d,nprocs=%d" % (self.args.size, self.args.nprocs)

    def save_final_config(self, configuration):
        print("Final configuration", configuration.data)


if __name__ == '__main__':
    args = parser.parse_args()
    HPLinpack.main(args)
