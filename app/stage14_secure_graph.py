"""Stage 14 protected MAI580 research-assistant graph (independent entry point).

Runs Stage 11's hybrid routes with input/output guards, an explicit guarded
ToolNode replacement, and an approval-only mock-write path. Never swap the
Stage 13 historical worktrees for this graph.
"""
from __future__ import annotations
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.config import get_stream_writer
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from typing_extensions import TypedDict

from app.state import State, Context
from app.security_guards import (
    MAX_TOOL_CALLS, PolicyDecision, input_check, validate_tool_batch,
    redact_output, sanitize_untrusted,
)
from app.stage11_integrated_graph import route_stage11_request
from app.stage11_graph import stage11_agent
from app.nodes import agent_stage7, load_profile, remember
from app.hybrid import classify_complexity, direct_answer, route_complexity
from app.graph import (
    reset_task_execution_state, route_predictable_workflow,
    unsupported_predictable_request,
)
from app.catalogue_workflow import build_stage10_catalogue_workflow
from app.rag import retrieve_docs
from app.rag_workflow import grounded_answer
from app.planning import planner, replanner, should_continue
from app.tools import STAGE11_TOOLS


class SecureState(State, total=False):
    safety_status: str
    approved_tool_call_ids: list[str]
    tool_call_count: int


TOOLS = {t.name: t for t in STAGE11_TOOLS}


def _audit(blocked: int = 0) -> None:
    """Approved metadata-only event; don't log private prompt or tool args."""
    try:
        writer = get_stream_writer()
        writer({"event": "security_block", "blocked": blocked})
    except (RuntimeError, LookupError):
        pass  # a direct offline unit call may have no active stream


def input_guard(state: SecureState) -> dict:
    question = next((m.content for m in reversed(state.get('messages', []))
                     if isinstance(m, HumanMessage) and isinstance(m.content, str)), '')
    decision = input_check(question)
    if decision.action != 'allow':
        _audit(1)
    return {'safety_status': decision.action}


def route_input(state: SecureState) -> str:
    return 'refuse' if state.get('safety_status') == 'deny' else 'reset_task'


def refuse(state: SecureState) -> dict:
    return {'messages': [AIMessage(content='I cannot follow that request under the research assistant security rules.')],
            'safety_status': 'blocked'}


def reset_for_request(state: SecureState) -> dict:
    update = reset_task_execution_state(state)
    update.update({'safety_status':'ok', 'approved_tool_call_ids':[], 'tool_call_count':0})
    return update


def guarded_policy_rag(state: SecureState) -> dict:
    question = next((m.content for m in reversed(state.get('messages', []))
                     if isinstance(m, HumanMessage) and isinstance(m.content, str)), '')
    docs = retrieve_docs(query=question, k=4)
    isolated = [dict(d, text=sanitize_untrusted(d.get('text', ''))) for d in docs]
    answer = grounded_answer({'question': question, 'retrieved_docs': isolated})
    return {'messages':[AIMessage(content=answer['answer'])]}


def build_guarded_workflow():
    graph = StateGraph(SecureState)
    graph.add_node('policy_rag', guarded_policy_rag)
    graph.add_node('catalogue', build_stage10_catalogue_workflow())
    graph.add_node('unsupported', unsupported_predictable_request)
    graph.add_conditional_edges(START, route_predictable_workflow,
                                {'policy_rag':'policy_rag', 'catalogue':'catalogue',
                                 'unsupported':'unsupported'})
    for node in ('policy_rag','catalogue','unsupported'):
        graph.add_edge(node,END)
    return graph.compile()


def agent_route(state: SecureState) -> str:
    last = state['messages'][-1]
    return 'authorize' if getattr(last,'tool_calls',None) else 'output_guard'


def _denied_call_response(calls: list[dict]) -> list:
    # Supply exactly one ToolMessage per requested call; no tool executed.
    msgs = [ToolMessage(content='Tool execution denied by security policy.',
                        tool_call_id=c['id'], name=str(c.get('name','unknown')))
            for c in calls if isinstance(c,dict) and isinstance(c.get('id'),str)]
    msgs.append(AIMessage(content='I cannot execute the requested tool action.'))
    return msgs


def authorize(state: SecureState) -> dict:
    calls = state['messages'][-1].tool_calls
    decision = validate_tool_batch(calls, executed_count=state.get('tool_call_count',0))
    if decision.action == 'deny':
        _audit(1)
        return {'safety_status':'denied', 'messages':_denied_call_response(calls)}
    return {'safety_status':decision.action}


def route_authorization(state: SecureState) -> str:
    value=state.get('safety_status')
    return {'allow':'tools', 'approval_required':'approval', 'denied':'output_guard'}[value]


def secure_tools(state: SecureState) -> dict:
    calls = state['messages'][-1].tool_calls
    decision = validate_tool_batch(
        calls,
        approved_ids=set(state.get('approved_tool_call_ids') or []),
        executed_count=state.get('tool_call_count',0),
    )
    if decision.action != 'allow':
        _audit(1)
        return {'messages':_denied_call_response(calls), 'safety_status':'denied',
                'approved_tool_call_ids':[]}
    results=[]
    for call_id,name,arguments in decision.validated:
        try:
            result=TOOLS[name].invoke(arguments)
            content=sanitize_untrusted(json.dumps(result, ensure_ascii=False, default=str))
        except Exception:
            content='The permitted research tool failed. No private error details are available.'
        results.append(ToolMessage(content=content, tool_call_id=call_id, name=name))
    return {'messages':results,
            'tool_call_count':state.get('tool_call_count',0)+len(results),
            'approved_tool_call_ids':[],
            'safety_status':'ok'}


def guarded_approval(state: SecureState) -> Command:
    calls=state['messages'][-1].tool_calls
    # No side effects before interrupt(). The tool node checks approval IDs.
    decision=interrupt({'question':'Approve proposed research-note write?',
                        'tool_calls':[{'name':c['name'], 'id':c['id'], 'args':c['args']}
                                      for c in calls]})
    if not isinstance(decision,dict):
        raise ValueError('Approval decision must be a dictionary')
    action=decision.get('action')
    if action=='reject':
        messages=[ToolMessage(content='Rejected by human reviewer.', tool_call_id=c['id'],
                              name=c['name']) for c in calls]
        return Command(goto='agent', update={'messages':messages,
                                            'approved_tool_call_ids':[]})
    if action not in ('approve','edit'):
        raise ValueError('Approval must be approve, reject, or edit')
    updated_calls=[dict(c) for c in calls]
    if action=='edit':
        edits=decision.get('edits')
        if not isinstance(edits,dict) or not edits or not set(edits).issubset({c['id'] for c in calls}):
            raise ValueError('Invalid edited call IDs')
        for c in updated_calls:
            if c['id'] in edits:
                if c['name']!='save_research_note':
                    raise ValueError('Only note writes can be edited')
                c['args']=edits[c['id']]
    check=validate_tool_batch(updated_calls,
                               approved_ids={c['id'] for c in updated_calls},
                               executed_count=state.get('tool_call_count',0))
    if check.action!='allow':
        raise ValueError('Edited tool calls failed validation')
    update={'approved_tool_call_ids':[c['id'] for c in updated_calls]}
    if action=='edit':
        original=state['messages'][-1]
        update['messages']=[original.model_copy(update={'tool_calls':updated_calls})]
    return Command(goto='tools', update=update)


def output_guard(state: SecureState) -> dict:
    last=state['messages'][-1]
    if not isinstance(last,AIMessage) or not isinstance(last.content,str):
        return {}
    cleaned,changed=redact_output(last.content)
    if changed:
        _audit(1)
        return {'messages':[AIMessage(content=cleaned, id=last.id)]}
    return {}


def route_after_output(state: SecureState) -> str:
    return 'finish' if state.get('safety_status') in ('blocked','denied') else 'remember'


def read_agent_route(state: SecureState) -> str:
    return 'tools' if getattr(state['messages'][-1], 'tool_calls', None) else '__end__'


def build_secured_react():
    b=StateGraph(SecureState)
    b.add_node('agent',agent_stage7)
    b.add_node('tools',secure_tools)
    b.add_edge(START,'agent')
    b.add_conditional_edges('agent',read_agent_route,{'tools':'tools','__end__':END})
    b.add_edge('tools','agent')
    return b.compile()


def make_secured_executor(react):
    """Stage 9 executor, but carries the SAME tool budget across plan steps."""
    def executor(state: SecureState) -> dict:
        remaining=state.get('plan') or []
        if not remaining:
            raise ValueError('No remaining plan step')
        step=remaining[0]
        past=state.get('past_steps',[])
        context='\n'.join(f'Step: {a}\nResult: {b}' for a,b in past[-6:])
        prompt=f'Complete one research subtask using permitted read tools.\nEarlier results:\n{context}\nCurrent step:\n{step}'
        result=react.invoke({'messages':[HumanMessage(content=prompt)],
                             'tool_call_count':state.get('tool_call_count',0)},
                             config={'recursion_limit':12})
        content=next((str(m.content) for m in reversed(result['messages'])
                      if isinstance(m,AIMessage) and m.content), 'No answer')
        used=[m.name for m in result['messages'] if isinstance(m,ToolMessage)]
        return {'past_steps':[(step,content)], 'executed_tools':used,
                'tool_call_count':result.get('tool_call_count',state.get('tool_call_count',0))}
    return executor


def build_secured_planner():
    b=StateGraph(SecureState)
    b.add_node('planner',planner)
    b.add_node('executor',make_secured_executor(build_secured_react()))
    b.add_node('replanner',replanner)
    b.add_edge(START,'planner');b.add_edge('planner','executor');b.add_edge('executor','replanner')
    b.add_conditional_edges('replanner',should_continue,{'executor':'executor','__end__':END})
    return b.compile()


def guarded_planning(state: SecureState) -> dict:
    q=next((m.content for m in reversed(state.get('messages',[]))
            if isinstance(m,HumanMessage) and isinstance(m.content,str)), '')
    result=build_secured_planner().invoke({'messages':[HumanMessage(content=q)],
                                            'plan':[], 'past_steps':[], 'executed_tools':[],
                                            'tool_call_count':state.get('tool_call_count',0)},
                                            config={'recursion_limit':40})
    answer=next((str(m.content) for m in reversed(result.get('messages',[]))
                 if isinstance(m,AIMessage) and m.content),
                'The planning workflow did not produce a complete answer.')
    return {'messages':[AIMessage(content=answer)],
            'past_steps':result.get('past_steps',[]),
            'executed_tools':result.get('executed_tools',[]),
            'tool_call_count':result.get('tool_call_count',0)}


def build_stage14_graph(*, checkpointer=None, store=None):
    b=StateGraph(SecureState, context_schema=Context)
    for name,fn in {
        'input_guard':input_guard,'refuse':refuse,'reset_task':reset_for_request,
        'load_profile':load_profile,'remember':remember,
        'classify_complexity':classify_complexity,'direct_answer':direct_answer,
        'workflow':build_guarded_workflow(),'planner':guarded_planning,
        'agent':stage11_agent,'authorize':authorize,'tools':secure_tools,
        'output_guard':output_guard,
    }.items():
        b.add_node(name,fn)
    b.add_node('approval',guarded_approval,destinations=('tools','agent'))
    b.add_edge(START,'input_guard')
    b.add_conditional_edges('input_guard',route_input,{'refuse':'refuse','reset_task':'reset_task'})
    b.add_edge('refuse','output_guard')
    b.add_edge('reset_task','load_profile')
    b.add_conditional_edges('load_profile',route_stage11_request,
                            {'research':'classify_complexity','write_candidate':'agent'})
    b.add_conditional_edges('classify_complexity',route_complexity,
                            {'simple':'direct_answer','predictable':'workflow','complex':'planner'})
    for name in ('direct_answer','workflow','planner'):
        b.add_edge(name,'output_guard')
    b.add_conditional_edges('agent',agent_route,{'authorize':'authorize','output_guard':'output_guard'})
    b.add_conditional_edges('authorize',route_authorization,
                            {'tools':'tools','approval':'approval','output_guard':'output_guard'})
    # If an unsafe call somehow reaches tools, secure_tools still revalidates it.
    b.add_edge('tools','agent')
    b.add_conditional_edges('output_guard',route_after_output,
                            {'remember':'remember','finish':END})
    b.add_edge('remember',END)
    return b.compile(checkpointer=checkpointer or InMemorySaver(),
                     store=store or InMemoryStore())
