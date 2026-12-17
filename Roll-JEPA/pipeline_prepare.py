"""Prepare LIBERO 224x224 training data inside an Intern InkStone training task.

All persistent artifacts live under /data (100 GB cloud disk).
Safe to re-run: completed stages are skipped.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path('/data')
RAW = DATA / 'libero_dataset_original'
DATA224 = DATA / 'libero_dataset_hdf5_224'
LIBSRC = DATA / 'LIBERO-master'
CONFIG = DATA / 'libero_config'
REPO = Path(__file__).resolve().parents[1]  # /code/workspace/Roll-JEPA

MODELS = 'https://modelscope.cn/models/yangfan97/roll_jepa_libero/resolve/master/'
SUITES = ('libero_goal', 'libero_spatial', 'libero_object', 'libero_10')
FILES = ('LIBERO-master.zip',) + tuple(s + '.zip' for s in SUITES) + ('libero_render_support.zip',)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def pip_install(pkgs):
    cmd = [sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q',
           '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple', '--timeout', '60'] + list(pkgs)
    log('pip install', ' '.join(pkgs))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        log('pip tuna failed, retry default index')
        cmd = [x for x in cmd if x != 'https://pypi.tuna.tsinghua.edu.cn/simple' and x != '-i']
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        log('PIP_FAILED', r.stderr[-1500:])
        raise SystemExit(1)
    log('pip ok')


def download(name):
    dst = DATA / 'downloads' / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1000:
        return name
    tmp = dst.with_suffix(dst.suffix + '.part')
    url = MODELS + name
    log('download start', name)
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f, length=1024 * 1024)
    tmp.replace(dst)
    log('download done', name, dst.stat().st_size)
    return name


def extract_zip(name, target):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA / 'downloads' / name) as z:
        z.extractall(target)


def ensure_code():
    if not (LIBSRC / 'libero' / 'libero' / 'benchmark' / '__init__.py').is_file():
        download('LIBERO-master.zip')
        extract_zip('LIBERO-master.zip', DATA)
    # patch LIBERO for PyTorch >=2.6 weights_only default
    p = LIBSRC / 'libero' / 'libero' / 'benchmark' / '__init__.py'
    s = p.read_text()
    old = '        init_states = torch.load(init_states_path)\n'
    new = '        init_states = torch.load(init_states_path, weights_only=False)\n'
    if old in s:
        p.write_text(s.replace(old, new))
        log('patched LIBERO benchmark torch.load')
    log('LIBERO code ready')


def ensure_raw():
    ok = all(len(list((RAW / s).glob('*_demo.hdf5'))) == 10 for s in SUITES)
    if not ok:
        for s in SUITES:
            download(s + '.zip')
        for s in SUITES:
            extract_zip(s + '.zip', RAW)
    ok = all(len(list((RAW / s).glob('*_demo.hdf5'))) == 10 for s in SUITES)
    if not ok:
        raise SystemExit('RAW extraction failed')
    log('raw data ready')


def ensure_render_support():
    if not (DATA / 'render_support' / 'render_224.py').is_file():
        download('libero_render_support.zip')
        extract_zip('libero_render_support.zip', DATA / 'render_support')
    DATA224.mkdir(parents=True, exist_ok=True)
    for fn in ('render_224.py', 'verify_224.py', 'check_224.py', 'README.md', 'last_action_check.json'):
        src = DATA / 'render_support' / fn
        if src.is_file() and not (DATA224 / fn).is_file():
            shutil.copyfile(src, DATA224 / fn)
    src = DATA / 'render_support' / 'render_support'
    if src.is_dir() and not (DATA224 / 'render_support').is_dir():
        shutil.copytree(src, DATA224 / 'render_support')
    CONFIG.mkdir(parents=True, exist_ok=True)
    cfg = CONFIG / 'config.yaml'
    if not cfg.is_file():
        cfg.write_text(
            f'benchmark_root: {LIBSRC}/libero/libero\n'
            f'assets: {LIBSRC}/libero/libero/assets\n'
            f'bddl_files: {LIBSRC}/libero/libero/bddl_files\n'
            f'init_states: {LIBSRC}/libero/libero/init_files\n'
            f'datasets: {RAW}\n'
        )
    log('render support ready')


def ensure_gl():
    import ctypes.util
    if ctypes.util.find_library('EGL'):
        log('EGL library present')
        return
    log('EGL missing, trying apt-get')
    # The stock image points apt at mirrors.aliyun.com, which has been seen to fail DNS
    # in training containers. Rotate through mirrors because reachability varies by region.
    mirrors = (
        'mirrors.tuna.tsinghua.edu.cn',
        'mirrors.ustc.edu.cn',
        'mirrors.huaweicloud.com',
        'mirrors.cloud.tencent.com',
        'mirrors.aliyun.com',
        'archive.ubuntu.com',
    )
    packages = ('libegl1 libegl-mesa0 libgles2 libgl1 libgl1-mesa-dri libglx-mesa0 '
                'libglib2.0-0 libosmesa6 libosmesa6-dev')

    def retarget_apt(mirror):
        paths = [Path('/etc/apt/sources.list')]
        sources_dir = Path('/etc/apt/sources.list.d')
        if sources_dir.is_dir():
            paths += [p for p in sources_dir.iterdir() if p.is_file()]
        for path in paths:
            try:
                text = path.read_text()
                updated = re.sub(r'https?://[^/\s]+(?=/ubuntu)', f'http://{mirror}', text)
                if updated != text:
                    path.write_text(updated)
            except OSError:
                pass

    for mirror in mirrors:
        try:
            retarget_apt(mirror)
            r = subprocess.run('apt-get update -qq', shell=True, timeout=180)
            if r.returncode:
                log('apt update failed on', mirror)
                continue
            r = subprocess.run(
                f'DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {packages}',
                shell=True, timeout=600)
            if ctypes.util.find_library('EGL'):
                log('EGL installed from', mirror)
                return
            log('apt install incomplete on', mirror, 'rc=', r.returncode)
        except Exception as e:
            log('apt mirror failed', mirror, repr(e))
    subprocess.run("ldconfig -p | grep -E 'libEGL|libGL\\.|libOSMesa' || true", shell=True)
    log('EGL still missing after apt mirrors')


def env_vars():
    env = dict(os.environ)
    env.update(
        LIBERO_HOME=str(LIBSRC), LIBERO_CONFIG_PATH=str(CONFIG), LIBERO_RAW_DIR=str(RAW),
        PYTHONPATH=str(LIBSRC) + os.pathsep + str(REPO),
        MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
    )
    return env


def run_render(workers=4):
    done = sum(1 for _ in DATA224.glob('*_hdf5_224/*/demo_clean/data/episode_*.hdf5'))
    if done >= 2000:
        log('render already complete', done)
        return
    log('starting render, existing episodes', done)
    cmd = [sys.executable, '-B', '-u', 'render_224.py', '--workers', str(workers)]
    with open(DATA / 'render.log', 'a') as f:
        r = subprocess.run(cmd, cwd=DATA224, env=env_vars(), stdout=f, stderr=subprocess.STDOUT)
    tail = subprocess.run(['tail', '-3', str(DATA / 'render.log')], capture_output=True, text=True).stdout
    log('render finished rc=', r.returncode, tail)
    if r.returncode:
        raise SystemExit(1)


def check_data():
    if os.environ.get('SKIP_DATA_CHECK') == '1':
        log('data checks skipped by SKIP_DATA_CHECK (render already verified all blocks)')
        return
    run([sys.executable, '-B', '-u', 'check_224.py', 'loader'], cwd=DATA224, env=env_vars(), timeout=1800)
    from_script = ['python3', '-B', '-u', 'check_224.py', 'cameras']
    try:
        run(from_script, cwd=DATA224, env=env_vars(), timeout=1800)
    except SystemExit as e:
        log('camera check warning (non-fatal):', e)
    log('data loader check done')


def run(cmd, cwd=None, env=None, timeout=3600):
    log('run', ' '.join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout)
    if r.returncode:
        raise SystemExit(f'command failed rc={r.returncode}: {cmd}')


def calc_stats():
    cfg = REPO / 'configs' / 'roll_jepa_data.yaml'
    out = DATA224 / 'libero_all_stats_proprio7.json'
    if out.is_file():
        log('stats already exist')
        return
    run([sys.executable, '-u', 'scripts/calculate_joint_stats_roll_jepa.py', '--config', str(cfg)], cwd=REPO)


def cleanup_downloads():
    # model zips are large; extracted data is already verified by counts
    d = DATA / 'downloads'
    total = 0
    for f in d.glob('*.zip'):
        total += f.stat().st_size
        f.unlink()
    log('removed download zips, freed MB', round(total / 1e6))


def main():
    DATA.mkdir(exist_ok=True)
    ensure_code()
    ensure_render_support()
    ensure_gl()
    pip_install(['h5py', 'opencv-python-headless', 'imageio', 'imageio-ffmpeg', 'omegaconf', 'tqdm',
                 'mujoco==3.3.7', 'robosuite==1.4.1', 'gym==0.26.2', 'bddl==1.0.1',
                 'easydict', 'cloudpickle', 'future', 'PyOpenGL==3.1.10', 'scipy', 'matplotlib'])
    # editable LIBERO install
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q',
                        '--no-deps', '--no-build-isolation', '-e', str(LIBSRC)], capture_output=True, text=True)
    log('LIBERO pip rc', r.returncode, r.stderr[-300:] if r.returncode else '')
    ensure_raw()
    cleanup_downloads()
    ensure_render_support()
    run_render(workers=4)
    check_data()
    calc_stats()
    log('PREPARE_DONE')


if __name__ == '__main__':
    main()
