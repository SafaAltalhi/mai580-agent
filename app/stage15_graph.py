"""Stage 15: Stage-14 guardrails + validated, bounded research-answer recovery.

The historical Stage-14 graph and tagged release remain unchanged. Only
answer-generation may retry; mock write operations are NEVER replayed.
"""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.state import Context
from app.stage14_secure_graph import (
    SecureState,
    input_guard, route_input, refuse, authorize, route_authorization,
    guarded_approval, secure_tools, output_guard, route_after_output,
    guarded_planning,
)
from app.stage11_integrated_graph import route_stage11_request
from app.stage11_graph import stage11_agent
from app.nodes import load_profile, remember
from app.hybrid import classify_complexity, direct_answer, route_complexity
from app.graph import route_predictable_workflow, unsupported_predictable_request
from app.catalogue_workflow import build_stage10_catalogue_workflow
from app.rag import retrieve_docs
from app.rag_workflow import grounded_answer
from app.security_guards import sanitize_untrusted
from app.reflection import (
    reset_reflection, validate, route_after_validate,
    add_critique, agent_retry, abstain,
)


class ReflectionState(SecureState, total=False):
    evaluation_score: float
    critique: list[str]
    retry_count: int
    abstained: bool
    validator_failed: bool
    retrieved_docs: list[dict]


def guarded_policy_rag_with_evidence(state: ReflectionState) -> dict:
    """Stage 14 policy RAG answer, preserving the retrieved evidence for checking."""
    question=next((m.content for m in reversed(state.get('messages', []))
                   if isinstance(m,HumanMessage) and isinstance(m.content,str)), '')
    docs=retrieve_docs(query=question, k=4)
    isolated=[dict(d,text=sanitize_untrusted(d.get('text',''))) for d in docs]
    answer=grounded_answer({'question':question,'retrieved_docs':isolated})
    return {'messages':[AIMessage(content=answer['answer'])], 'retrieved_docs':isolated}


def build_stage15_workflow():
    b=StateGraph(ReflectionState)
    b.add_node('policy_rag',guarded_policy_rag_with_evidence)
    b.add_node('catalogue',build_stage10_catalogue_workflow())
    b.add_node('unsupported',unsupported_predictable_request)
    b.add_conditional_edges(START,route_predictable_workflow,
                            {'policy_rag':'policy_rag','catalogue':'catalogue',
                             'unsupported':'unsupported'})
    for name in ('policy_rag','catalogue','unsupported'):
        b.add_edge(name,END)
    return b.compile()


def route_after_agent(state: ReflectionState) -> str:
    return 'authorize' if getattr(state['messages'][-1],'tool_calls',None) else 'validate'


def build_stage15_graph(*, checkpointer=None, store=None):
    b=StateGraph(ReflectionState, context_schema=Context)
    for name,fn in {
        'input_guard':input_guard,
        'refuse':refuse,
        'reset_task':reset_reflection,
        'load_profile':load_profile,
        'remember':remember,
        'classify_complexity':classify_complexity,
        'direct_answer':direct_answer,
        'workflow':build_stage15_workflow(),
        'planner':guarded_planning,
        'agent':stage11_agent,
        'authorize':authorize,
        'tools':secure_tools,
        'validate':validate,
        'add_critique':add_critique,
        'agent_retry':agent_retry,
        'abstain':abstain,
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
        b.add_edge(name,'validate')
    b.add_conditional_edges('agent',route_after_agent,
                            {'authorize':'authorize','validate':'validate'})
    b.add_conditional_edges('authorize',route_authorization,
                            {'tools':'tools','approval':'approval','output_guard':'output_guard'})
    b.add_edge('tools','agent')

    b.add_conditional_edges('validate',route_after_validate,
                            {'respond':'output_guard','add_critique':'add_critique',
                             'abstain':'abstain'})
    b.add_edge('add_critique','agent_retry')
    b.add_edge('agent_retry','validate')
    b.add_edge('abstain','output_guard')
    b.add_conditional_edges('output_guard',route_after_output,
                            {'remember':'remember','finish':END})
    b.add_edge('remember',END)
    return b.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
                     store=store if store is not None else InMemoryStore())
