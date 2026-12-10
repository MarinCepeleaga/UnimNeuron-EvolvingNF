"""Location-independent paths and runtime discovery (standard library only)."""
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent


def project_path(value):
    """Resolve relative CLI paths against this checkout, never the caller's cwd."""
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def dataset_path(value=None):
    return project_path(value if value is not None else os.environ.get('T28_CREDITCARD_CSV', 'data/creditcard.csv'))


def relative_path(value):
    """Portable informational path; external inputs are supplied again on resume."""
    try:
        return Path(os.path.relpath(project_path(value), ROOT)).as_posix()
    except ValueError:
        # Windows paths on a different drive cannot be represented relatively.
        return '<external>/' + Path(value).name


def find_java_home():
    configured = os.environ.get('JAVA_HOME')
    if configured:
        home = Path(configured).expanduser().resolve()
    elif (ROOT / '.runtime-v3/java/release').is_file():
        home = ROOT / '.runtime-v3/java'
    else:
        java = shutil.which('java')
        if not java:
            raise RuntimeError('Java 21 is required for OIF. Install it separately and set JAVA_HOME or PATH.')
        result = subprocess.run([java, '-XshowSettings:properties', '-version'], capture_output=True, text=True, check=True)
        properties = result.stdout + result.stderr
        homes = [line.split('=', 1)[1].strip() for line in properties.splitlines() if line.strip().startswith('java.home =')]
        if not homes:
            raise RuntimeError('Cannot discover Java home; set JAVA_HOME explicitly')
        home = Path(homes[0]).resolve()
    if not (home / 'release').is_file():
        raise RuntimeError('JAVA_HOME must point to a complete Java runtime containing its release file')
    return home


def java_runtime_files():
    home = find_java_home()
    for name in ('lib/server/libjvm.so', 'lib/server/libjvm.dylib', 'bin/server/jvm.dll'):
        if (home / name).is_file():
            return {'release': home / 'release', 'jvm': home / name}
    raise RuntimeError('Cannot find the JVM shared library in JAVA_HOME')


def comparable_identity(value):
    """Git checkout metadata and install locations are not scientific identity.

    Source/data/runtime bytes, versions and numerical environment remain strict.
    Also accepts older manifests without rewriting them; changed source hashes
    still prevent resuming a historical run with revised code.
    """
    import copy
    result = copy.deepcopy(value)
    result.pop('git_commit', None)
    environment = result.get('runtime_environment', {})
    environment.pop('JAVA_HOME', None)
    return result
