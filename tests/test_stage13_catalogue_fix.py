"""Offline test of Stage-13 targeted missing-information repair."""
import importlib.util
import json
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / 'eval' / 'stage13_catalogue_answer.py'
spec = importlib.util.spec_from_file_location('stage13_catalogue_answer', MODULE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def entry(paper):
    return f'arXiv:{paper["id"]}\n' + json.dumps(paper)


def paper(identifier, title, author, year):
    return {'id': identifier, 'title': title, 'first_author': author, 'year': year, 'keywords': []}

REACT = paper('2210.03629', 'ReAct: Synergizing Reasoning and Acting in Language Models', 'Shunyu Yao', 2022)
REFLEXION = paper('2303.11366', 'Reflexion: Language Agents with Verbal Reinforcement Learning', 'Noah Shinn', 2023)
TOOLFORMER = paper('2302.04761', 'Toolformer: Language Models Can Teach Themselves to Use Tools', 'Timo Schick', 2023)
DPO = paper('2305.18290', 'Direct Preference Optimization', 'Rafael Rafailov', 2023)
LORA = paper('2106.09685', 'LoRA: Low-Rank Adaptation of Large Language Models', 'Edward J. Hu', 2021)
QLORA = paper('2305.14314', 'QLoRA', 'Tim Dettmers', 2023)


def test_e39_two_sentences_without_invented_results():
    text = mod.format_catalogue_answer('Retrieve 2210.03629 and explain its contribution in two sentences', [entry(REACT)])
    assert 'reasoning and acting' in text.lower()
    assert 'metadata only' in text
    assert text.count('. ') == 1


def test_c09_sorted_records_and_shared_year():
    text = mod.format_catalogue_answer('Find these papers and order by arXiv identifier from smallest to largest',
                                       [entry(REFLEXION), entry(TOOLFORMER), entry(DPO)])
    assert text.find('2302.04761') < text.find('2303.11366') < text.find('2305.18290')
    assert 'same catalogue year: 2023' in text
    for name in ('Noah Shinn', 'Timo Schick', 'Rafael Rafailov'):
        assert name in text


def test_e33_gap_and_declared_tool():
    calls = []
    def mock_gap_tool(args):
        calls.append(args)
        return {'year_gap': 2}
    text = mod.format_catalogue_answer(
        'Calculate the year gap between LoRA (2106.09685) and QLoRA (2305.14314)',
        [entry(LORA), entry(QLORA)], year_gap_tool=mock_gap_tool)
    assert '2021' in text and '2023' in text
    assert '= 2 years' in text
    assert calls == [{'paper_a': '2106.09685', 'paper_b': '2305.14314'}]


def test_other_questions_unchanged():
    original = entry(REACT)
    assert mod.format_catalogue_answer('Give me the metadata for 2210.03629', [original]) == original


def test_unparseable_data_unchanged():
    text = 'arXiv:2210.03629\nnot-json'
    assert mod.format_catalogue_answer('year gap', [text]) == text


def test_missing_data_unchanged():
    text = 'arXiv:2222.22222\n{"error":"Not found"}'
    assert mod.format_catalogue_answer('explain its contribution', [text]) == text


def test_patch_runner_is_constructed_safely():
    patch = Path(__file__).resolve().parents[1] / 'stage13_prepare_fix.py'
    spec = importlib.util.spec_from_file_location('prepare', patch)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    original = '\n'.join([
        'import json',
        'from app.tools import get_paper',
        'def catalogue_lookup(state):',
        '    question = "X"',
        '    results = []',
        '    return {"messages": [AIMessage(content="\\n\\n".join(results))]}',
    ])
    new = m.render_catalogue_patch(original)
    assert 'AIMessage(content=format_catalogue_answer(question, results))' in new
    assert new.count('from app.stage13_catalogue_answer import format_catalogue_answer') == 1


def test_eval_runner_patch_exact():
    patch = Path(__file__).resolve().parents[1] / 'stage13_prepare_fix.py'
    spec = importlib.util.spec_from_file_location('prepare', patch)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    # Use the actual project's runner when available; otherwise skip the integration test.
    source = Path(__file__).resolve().parents[1] / 'eval' / 'run_eval.py'
    if source.exists():
        code = m.render_eval_runner(source.read_text(encoding='utf-8'))
        compile(code, '<eval_stage10_fix>', 'exec')
        assert 'stage-10-fix' in code
