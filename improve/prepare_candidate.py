"""Stage 16: stage a new candidate config without deploying it (offline)."""
import argparse
import json
from pathlib import Path
from app.stage16_config import load_config, candidate, save_candidate, digest
from improve.control import active_version

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',required=True)
    p.add_argument('--candidate',required=True)
    p.add_argument('--proposal',type=Path,required=True)
    args=p.parse_args()
    if active_version(ROOT)!=args.base:
        raise ValueError('Proposal must start from the current active config')
    base=load_config(ROOT/'config'/f'{args.base}.json')
    request=json.loads(args.proposal.read_text(encoding='utf8'))
    if set(request)!={'field','new_value','rationale'} or not request['rationale']:
        raise ValueError('Expected field/new_value/rationale')
    updated=candidate(base,request['field'],request['new_value'],args.candidate)
    path=save_candidate(ROOT/'config'/f'{args.candidate}.json',updated)
    print('Prepared UNDEPLOYED candidate:',path)
    print('Candidate SHA-256:',digest(updated))
    print('Active version remains:',active_version(ROOT))

if __name__=='__main__':main()
