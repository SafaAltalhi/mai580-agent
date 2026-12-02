"""Small, idempotent update for Stage-12 monitoring's safe event allowlist.

Run once from repository root. Modifies ONLY the event-name allowlist and
never writes private payloads or credentials into source control.
"""
from pathlib import Path
import re

path=Path('app/monitor.py')
text=path.read_text(encoding='utf-8')
pattern=r'(ALLOWED_CUSTOM_EVENTS\s*=\s*\{)([^}]*)(\})'
match=re.search(pattern,text,re.S)
if not match:
    raise RuntimeError('Cannot find Stage-12 custom-event allowlist; no edits made')
chunk=match.group(2)
if '"abstain"' in chunk or "'abstain'" in chunk:
    print('Stage-15 abstain event already allowed; no change')
else:
    if '"security_block"' not in chunk:
        raise RuntimeError('Stage-12 event allowlist differs from expected; no edits made')
    replacement=chunk.replace('"security_block"','"security_block", "abstain"',1)
    updated=text[:match.start(2)] + replacement + text[match.end(2):]
    path.write_text(updated,encoding='utf-8')
    print('Added abstain to Stage-12 safe metadata-only events (no private content)')
