from __future__ import division
from __future__ import print_function
from builtins import str
from builtins import range
from builtins import object
from past.utils import old_div
import numpy as np
import math


class Op(object):
    def __init__(self):
        self.M = []
        self.name = [];
        self.mutation_partners = [];
        self.anti_operator = [];

        self.mutation_partners_no = []
        self.anti_operator_no = []

        self.create_operators()

        self.check_unitarity()

        self.determine_index_of_mutation_partners()

        self.determine_index_of_anti_operators()

    def create_operators(self):


        alpha = old_div(math.pi, 3.0);
        da = old_div(math.pi, 10.0);

        self.M.append(np.matrix(
            [[math.cos(old_div(da, 2.0)) - 1j * math.sin(old_div(da, 2.0)), 0.0],
             [0.0, math.cos(old_div(da, 2.0)) + 1j * math.sin(old_div(da, 2.0))]]))
        self.name.append('+z');
        self.mutation_partners.append(['-z', '+w', '-w']);
        self.anti_operator.append('-z');

        self.M.append(np.matrix(
            [[math.cos(old_div(-da, 2.0)) - 1j * math.sin(old_div(-da, 2.0)), 0.0],
             [0.0, math.cos(old_div(-da, 2.0)) + 1j * math.sin(old_div(-da, 2.0))]]))
        self.name.append('-z');
        self.mutation_partners.append(['+z', '+w', '-w']);
        self.anti_operator.append('+z');

        self.M.append(np.matrix([
            [math.cos(old_div(da, 2.0)) - 1j * math.cos(alpha) * math.sin(old_div(da, 2.0)),
             -math.sin(alpha) * math.sin(old_div(da, 2.0))],
            [math.sin(alpha) * math.sin(old_div(da, 2.0)),
             math.cos(old_div(da, 2.0)) + 1j * math.cos(alpha) * math.sin(old_div(da, 2.0))]]))
        self.name.append('+w');
        self.mutation_partners.append(['+z', '-z', '-w']);
        self.anti_operator.append('-w');

        self.M.append(np.matrix([
            [math.cos(old_div(-da, 2.0)) - 1j * math.cos(alpha) * math.sin(old_div(-da, 2.0)),
             -math.sin(alpha) * math.sin(old_div(-da, 2.0))],
            [math.sin(alpha) * math.sin(old_div(-da, 2.0)),
             math.cos(old_div(-da, 2.0)) + 1j * math.cos(alpha) * math.sin(old_div(-da, 2.0))]]))
        self.name.append('-w');
        self.mutation_partners.append(['+z', '-z', '+w']);
        self.anti_operator.append('+w');

    def check_unitarity(self):
        for k in range(len(self.M)):
            if (np.trace(self.M[k] * self.M[k].getH()) - 2 != 0):
                print("Operator " + self.name[k] + " (no. " + str(
                    k) + ") isn't unitary!")
                exit()

    def determine_index_of_mutation_partners(self):
        for k in range(len(self.M)):
            hlp = []
            for m in range(len(self.mutation_partners[k])):
                for n in range(len(self.M)):
                    if self.mutation_partners[k][m] is self.name[n]:
                        hlp.append(n)
            self.mutation_partners_no.append(hlp)

    def determine_index_of_anti_operators(self):
        for k in range(len(self.M)):
            found_operator = False
            for n in range(len(self.M)):
                if self.anti_operator[k] is self.name[n]:
                    self.anti_operator_no.append(n);
                    found_operator = True

            if found_operator == False:
                print("Couldn't find the anti-operator for operator " + self.name[
                    k] + " (no " + str(k) + ")")

    def __str__(self):
        hlpstr = ''
        for k in range(len(self.M)):
            hlpstr = hlpstr + self.name[k] + " " + str(
                self.anti_operator_no[k]) + "\n"

        return "Operator Class:\n" + hlpstr


def calc_fidelity(sequence, Op, Ugoal):


    Uapprox = np.eye(len(Ugoal))

    for k in range(len(sequence)):
        Uapprox = Op.M[sequence[k]] * Uapprox

    result = (old_div(1.0, len(Ugoal))) * abs(np.trace(Ugoal * Uapprox.getH()))

    return result
