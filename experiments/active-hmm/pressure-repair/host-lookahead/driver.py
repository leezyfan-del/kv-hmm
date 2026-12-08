"""Read completed-run policy counters after the timed replay."""
from pathlib import Path
import sys

import requests

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root/'scripts'))
import run_active_hmm

replay = run_active_hmm.replay


def replay_with_final_counters(args):
    replay(args)
    response = requests.get(args.url + '/get_server_info', timeout=60)
    response.raise_for_status()
    run_active_hmm.write_json(args.out/'server-config-after.json', response.json())


if __name__ == '__main__':
    run_active_hmm.replay = replay_with_final_counters
    run_active_hmm.main()
