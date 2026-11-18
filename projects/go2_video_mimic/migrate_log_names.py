"""Rename historical VideoMimic logs to Beijing time, at second precision.

Preview by default; use --apply to rename. Original names without explicit
log_timezone metadata were generated in UTC. Checkpoint contents are untouched.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

BEIJING_TIME = timezone(timedelta(hours=8), name='Asia/Shanghai')
LEGACY_NAME = re.compile(r'(.+)_(\d{8}_\d{6})_\d{6}')


def plan(logs):
    renames = []
    targets = set()
    for source in sorted(logs.iterdir()):
        match = LEGACY_NAME.fullmatch(source.name)
        if source.is_symlink() or not source.is_dir() or match is None:
            continue
        config_path = source / 'config.json'
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        stamp = datetime.strptime(match[2], '%Y%m%d_%H%M%S')
        zone = config.get('log_timezone')
        if zone is None or zone in ('UTC', 'Etc/UTC'):
            stamp = stamp.replace(tzinfo=timezone.utc)
        elif zone == 'Asia/Shanghai':
            stamp = stamp.replace(tzinfo=BEIJING_TIME)
        else:
            raise ValueError(f'Unknown log timezone {zone!r}: {source}')
        stamp = stamp.astimezone(BEIJING_TIME)
        target = logs / f'{match[1]}_{stamp:%Y%m%d_%H%M%S}'
        if target.exists() or target.is_symlink() or target in targets:
            raise FileExistsError(f'Rename would collide: {target}')
        targets.add(target)
        renames.append((source, target))
    return renames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs-dir', type=Path, default=Path(__file__).resolve().parent / 'logs')
    parser.add_argument('--apply', action='store_true', help='Apply the displayed renames')
    args = parser.parse_args()
    try:
        renames = plan(args.logs_dir)
        for source, target in renames:
            print(f'{source.name} -> {target.name}', flush=True)
        if args.apply:
            for source, target in renames:
                source.rename(target)
            print(f'Renamed {len(renames)} log directories.')
        else:
            print(f'Preview: {len(renames)} log directories. Use --apply to rename.')
    except PermissionError as error:
        parser.exit(1, f'Permission denied: {error.filename}. Run this migration with sudo for root-owned logs.\n')


if __name__ == '__main__':
    main()
