import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from project_paths import ROOT, project_path, dataset_path, comparable_identity, relative_path


class PortabilityTests(unittest.TestCase):
    def test_relative_paths_ignore_caller_cwd(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as name:
            try:
                os.chdir(name)
                self.assertEqual(project_path('results/x'), ROOT / 'results/x')
                self.assertEqual(dataset_path('data/x.csv'), ROOT / 'data/x.csv')
                self.assertEqual(relative_path(ROOT / 'results/x'), 'results/x')
            finally:
                os.chdir(previous)

    def test_dataset_cli_precedes_environment(self):
        with patch.dict(os.environ, {'T28_CREDITCARD_CSV':'external/source.csv'}):
            self.assertEqual(dataset_path(), ROOT / 'external/source.csv')
            self.assertEqual(dataset_path('explicit.csv'), ROOT / 'explicit.csv')

    def test_resume_ignores_locations_but_keeps_scientific_identity(self):
        a={'git_commit':'original','runtime_environment':{'JAVA_HOME':'old/location','CAPYMOA_JVM_ARGS':'-Xmx1g'},
           'source_hashes':{'source.py':'abc'},'dataset_sha256':'data', 'java_runtime_hashes':{'jvm':'runtime'}}
        b=copy.deepcopy(a);b['git_commit']=None;b['runtime_environment']['JAVA_HOME']='new/location'
        self.assertEqual(comparable_identity(a),comparable_identity(b))
        self.assertIn('JAVA_HOME', a['runtime_environment'])
        for key in ('source_hashes','dataset_sha256','java_runtime_hashes'):
            c=copy.deepcopy(b);c[key]='changed'
            self.assertNotEqual(comparable_identity(a),comparable_identity(c))


if __name__ == '__main__':unittest.main()
