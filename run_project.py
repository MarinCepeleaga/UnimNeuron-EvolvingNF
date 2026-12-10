"""Portable launcher: python run_project.py SCRIPT.py [arguments]."""
import os
from pathlib import Path
import runpy
import sys
from project_paths import ROOT, find_java_home


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print('Usage: python run_project.py SCRIPT.py [arguments]\nUses the active Python environment; relative paths refer to the project root.')
        return
    script = ROOT / sys.argv[1]
    if script.parent != ROOT or script.suffix != '.py' or not script.is_file():
        raise SystemExit('Choose a Python script in the project root')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ.setdefault('CAPYMOA_JVM_ARGS', '-Xmx1g -Xss2m')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
    # M6 remains usable without any Java installation.
    try:
        java_home = find_java_home()
    except RuntimeError:
        pass
    else:
        os.environ['JAVA_HOME'] = str(java_home)
    os.chdir(ROOT)
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
