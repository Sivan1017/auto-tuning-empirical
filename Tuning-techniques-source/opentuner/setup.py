#!/usr/bin/env python

from setuptools import setup

with open('requirements.txt', 'r', encoding='utf-8') as f:
    required = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]

setup(
    name='opentuner',
    version='0.8.8',
    url='http://opentuner.org/',
    license='MIT',
    author='Jason Ansel',
    author_email='jansel@jansel.net',
    description='An extensible framework for program autotuning',
    packages=['opentuner', 'opentuner.resultsdb', 'opentuner.utils',
              'opentuner.measurement', 'opentuner.search'],
    install_requires=required,
)
