"""Run isolated LPLM scenarios on the existing Lana CLI, optionally in parallel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / 'integrations/python/src'))
from lana_integrations.bridge import BridgeRunner

BINARY = os.environ.get('LANA_BIN', str(REPO / 'target/lana/bin/lana'))


def compile_program(binary, output):
    subprocess.run([str(binary), 'compile', str(ROOT / 'main.lana'), '-o', str(output)],
                   check=True, timeout=120)


def run_requests(requests, workers=1, binary=BINARY):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError('workers must be an integer from 1 to 8')
    if not isinstance(requests, list) or not requests:
        raise ValueError('expected a nonempty list of scenario objects')
    for request in requests:
        if not isinstance(request, dict) or not isinstance(request.get('actions'), list):
            raise ValueError('each scenario needs an actions array')
    with tempfile.TemporaryDirectory(prefix='lplm-v1-') as directory:
        bytecode = Path(directory) / 'main.labc'
        compile_program(binary, bytecode)

        def execute(request):
            return BridgeRunner(str(binary), timeout_seconds=120).run(
                bytecode, request, instruction_limit=50_000_000, memory_limit_mib=256)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(execute, requests))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path, help='JSON scenario object or array of independent scenarios')
    parser.add_argument('--workers', type=int, default=1,
                        help='1..8 independent CPU workers; up to 256 MiB of VM heap per worker')
    arguments = parser.parse_args()
    try:
        request = json.loads(arguments.request.read_text())
        requests = request if isinstance(request, list) else [request]
        responses = run_requests(requests, arguments.workers)
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
        parser.exit(2, f'lplm: {error}\n')
    json.dump(responses if isinstance(request, list) else responses[0], sys.stdout,
              ensure_ascii=False, allow_nan=False, indent=2)
    print()
    return int(any(not response.get('ok') for response in responses))


if __name__ == '__main__':
    sys.exit(main())
