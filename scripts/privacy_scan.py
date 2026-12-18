"""Fail-closed scan for release-forbidden content."""
from pathlib import Path
import re, sys

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIX = {'.pt','.pth','.ckpt','.npz','.npy','.vhdr','.eeg','.vmrk','.bdf','.mat','.zip'}
FORBIDDEN_NAMES = {'manifest.csv','manifest_locked.csv','逐样本预测.csv','质控与留出缓存.npz'}
ABS = re.compile(r'(?i)(?<![A-Za-z0-9])(?:[A-Z]:[\\/]|\\\\|/(?:home|mnt|Users|tmp|var|opt|workspace)(?:/|$))')
SECRET = re.compile(r'(?i)(?:password|passwd|secret|api[_-]?key|access[_-]?key)\s*[:=]\s*(?:["\']?)(?!$)(?:[^\s"\']{8,})')
TEXT_SUFFIXES = {'.py','.md','.toml','.cff','.txt','.yml','.yaml','.json','.svg','.csv','.rst','.ini','.cfg','.sh','.ps1'}

def scan():
    errors = []
    for path in ROOT.rglob('*'):
        if not path.is_file() or any(part in {'.git','.venv','__pycache__'} for part in path.parts):
            continue
        rel = path.relative_to(ROOT)
        if path.suffix.lower() in FORBIDDEN_SUFFIX or path.name in FORBIDDEN_NAMES:
            errors.append(f'forbidden file: {rel}')
            continue
        if path.stat().st_size > 8_000_000:
            errors.append(f'large file: {rel}')
            continue
        if path.suffix.lower() in TEXT_SUFFIXES and path.name != 'privacy_scan.py':
            try:
                text = path.read_text('utf-8')
            except UnicodeDecodeError:
                continue
            if ABS.search(text):
                errors.append(f'absolute path: {rel}')
            if SECRET.search(text):
                errors.append(f'credential marker: {rel}')
    if errors:
        print('\n'.join(errors))
        return 1
    print('privacy scan passed')
    return 0

if __name__ == '__main__':
    sys.exit(scan())
