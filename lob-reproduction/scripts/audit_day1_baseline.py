"""Read-only freeze/verification of pre-Day-1 artifacts; write only day1_audit."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'outputs/day1_audit'
BASELINE = AUDIT / 'frozen_baseline_manifest.json'
CLOCKS = ('monthly', 'monthly_time_3s', 'monthly_volume_20000', 'monthly_time_100ms')
SOURCE_FILES = ('src/variables.py', 'src/chunking.py', 'src/streaming_pipeline.py')


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': path.relative_to(ROOT).as_posix(), 'bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns, 'sha256': digest.hexdigest()}


def protected_files() -> list[Path]:
    files = set()
    for directory in (ROOT / 'data/raw', ROOT / 'data/processed', ROOT / 'outputs'):
        if directory.exists():
            files.update(p for p in directory.rglob('*') if p.is_file()
                         and not p.is_relative_to(AUDIT))
    return sorted(files)


def directory_summary(relative: str) -> dict:
    directory = ROOT / relative
    paths = [p for p in directory.rglob('*') if p.is_file()] if directory.exists() else []
    return {'path': relative, 'exists': directory.is_dir(), 'files': len(paths),
            'bytes': sum(p.stat().st_size for p in paths),
            'extensions': dict(sorted(Counter(p.suffix.lower() for p in paths).items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--verification-output', type=Path,
                        help='Store verification outside Day 1 (default unchanged)')
    parser.add_argument('--allow-new-directory', type=Path, action='append', default=[],
                        help='Allow new files only here; never exempts frozen files')
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    if args.verify:
        old = json.loads(BASELINE.read_text(encoding='utf-8'))
        current = {p.relative_to(ROOT).as_posix(): p for p in protected_files()}
        changed, missing = [], []
        for entry in old['protected_artifacts']:
            path = current.pop(entry['path'], None)
            if path is None:
                missing.append(entry['path'])
            elif fingerprint(path) != entry:
                changed.append(entry['path'])
        allowed = [(ROOT / p).resolve() for p in args.allow_new_directory]
        if any(not p.is_relative_to((ROOT / 'outputs').resolve()) or p == (ROOT / 'outputs').resolve()
               for p in allowed):
            raise ValueError('Allowed new directories must be specific subdirectories of outputs')
        permitted_new = sorted(key for key, path in current.items()
                               if any(path.resolve().is_relative_to(p) for p in allowed))
        unexpected = sorted(set(current) - set(permitted_new))
        result = {'verified_utc': datetime.now(timezone.utc).isoformat(),
                  'baseline_files': len(old['protected_artifacts']), 'changed': changed,
                  'missing': missing, 'new_outside_day1_audit': unexpected,
                  'explicitly_permitted_new_files': permitted_new,
                  'passed': not changed and not missing and not unexpected}
        destination = ROOT / args.verification_output if args.verification_output else AUDIT / 'baseline_integrity_check.json'
        if not destination.resolve().is_relative_to((ROOT / 'outputs').resolve()):
            raise ValueError('Verification output must stay under outputs')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if not result['passed']:
            raise SystemExit(1)
        return
    if BASELINE.exists():
        raise FileExistsError('Baseline already frozen; use --verify, never overwrite it')
    directories = [directory_summary(f'outputs/{clock}') for clock in CLOCKS]
    directories += [directory_summary('outputs/paper_figures'),
                    directory_summary('data/raw'), directory_summary('data/processed')]
    checks = []
    for clock in CLOCKS:
        for filename in ('tables/table2_effects.csv', 'tables/table3_h1.csv',
                         'tables/table4_h2.csv', 'tables/table5_h3.csv',
                         'coefficients/model_diagnostics.csv', 'run_summary.json'):
            path = ROOT / 'outputs' / clock / filename
            checks.append({'path': path.relative_to(ROOT).as_posix(),
                           'exists_nonempty': path.is_file() and path.stat().st_size > 0})
    for filename in ('tables/table6_hour_dummies.csv', 'figure_manifest.csv',
                     'audit_summary.json', 'time_100ms/figureA1_signed_volume.png'):
        path = ROOT / 'outputs/paper_figures' / filename
        checks.append({'path': path.relative_to(ROOT).as_posix(),
                       'exists_nonempty': path.is_file() and path.stat().st_size > 0})
    inventory = []
    for number, path in enumerate(protected_files(), 1):
        inventory.append(fingerprint(path))
        if number % 500 == 0:
            print(f'Frozen {number} existing artifacts', flush=True)
    sources = []
    for folder in ('src', 'scripts', 'tests', 'configs'):
        for path in sorted((ROOT / folder).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.json'):
                sources.append(fingerprint(path))
    for filename in ('config.yaml', 'requirements.txt', 'README.md'):
        sources.append(fingerprint(ROOT / filename))
    for relative in SOURCE_FILES:
        path = AUDIT / 'baseline_sources' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / relative).read_bytes())
    result = {'created_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'All existing data/raw, data/processed and outputs except day1_audit; read-only SHA-256 plus size/mtime.',
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'warning': 'Worktree already dirty; source hashes, not Git HEAD alone, identify the actual baseline.',
              'directories': directories, 'existence_checks': checks,
              'all_core_checks_passed': all(c['exists_nonempty'] for c in checks),
              'source_and_config_inventory': sources, 'protected_artifacts': inventory,
              'python': sys.version, 'protected_file_count': len(inventory)}
    BASELINE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'baseline': str(BASELINE), 'protected_files': len(inventory),
                      'core_checks_passed': result['all_core_checks_passed'],
                      'directories': directories}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
