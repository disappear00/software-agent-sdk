"""Regression tests: base_state.json is the single source of truth for the agent.

These pin the behavior behind the meta.json / base_state.json de-duplication:

* ``ConversationState.create`` resumes the agent from ``base_state.json`` when the
  caller supplies ``agent=None`` — a durable model switch survives a reload.
* Passing an explicit agent on resume keeps the legacy verify-and-override
  behavior (back-compat for callers that reconfigure on resume).
"""

import json
import os
import uuid
from pathlib import Path

import pytest

from openhands.sdk import LLM, Agent, AgentContext, LocalConversation, TextContent
from openhands.sdk.conversation.persistence_const import BASE_STATE
from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.event import MessageEvent
from openhands.sdk.io import LocalFileStore
from openhands.sdk.mcp.config import MCPServer
from openhands.sdk.settings import OpenHandsAgentSettings
from openhands.sdk.workspace import LocalWorkspace
from openhands.tools.preset.default import register_default_tools


def test_default_agent_message_persists_once_after_a_real_windows_replace_denial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.name != "nt":
        pytest.skip("Requires Windows delete-sharing semantics")
    register_default_tools(enable_browser=False)
    conversation = LocalConversation(
        agent=OpenHandsAgentSettings(
            llm=LLM(model="gpt-4o-mini"),
            agent_context=AgentContext(
                load_user_skills=False,
                load_project_skills=False,
                load_public_skills=False,
            ),
        ).create_agent(),
        workspace=tmp_path,
        persistence_dir=str(tmp_path / "persist"),
        visualizer=None,
    )
    conversation.send_message("Retain this original message.")
    persistence = conversation.state.persistence_dir
    assert persistence is not None
    path = Path(persistence) / BASE_STATE
    originals = {
        event.id: event.model_dump_json() for event in conversation.state.events
    }
    reader = path.open(encoding="utf-8")
    real_replace = os.replace
    denials: list[int] = []

    def release_state_reader_on_denial(src, dst):
        try:
            real_replace(src, dst)
        except OSError as error:
            if os.name != "nt" or Path(dst) != path:
                raise
            denials.append(error.winerror)
            reader.close()
            raise

    monkeypatch.setattr(os, "replace", release_state_reader_on_denial)
    try:
        conversation.send_message("Write this new message exactly once.")
        assert len(denials) == 1 and denials[0] in (5, 32, 33)
        assert {
            event.id: event.model_dump_json()
            for event in conversation.state.events
            if event.id in originals
        } == originals
        messages = [
            event
            for event in conversation.state.events
            if isinstance(event, MessageEvent) and event.source == "user"
        ]
        assert len(messages) == 2
        assert messages[-1].llm_message.content == [
            TextContent(text="Write this new message exactly once.")
        ]
        latest = messages[-1].id
        conversation_id = conversation.id
    finally:
        reader.close()
        conversation.close()
    resumed = LocalConversation(
        agent=None,
        workspace=tmp_path,
        persistence_dir=str(tmp_path / "persist"),
        conversation_id=conversation_id,
        visualizer=None,
    )
    try:
        assert resumed.id == conversation_id and resumed.state.leaf_event_id == latest
        assert (
            len(
                [
                    event
                    for event in resumed.state.events
                    if isinstance(event, MessageEvent) and event.source == "user"
                ]
            )
            == 2
        )
        assert isinstance(resumed.agent, Agent) and resumed.agent.persona is None
    finally:
        resumed.close()


def _agent(model: str, usage_id: str = "default") -> Agent:
    return Agent(llm=LLM(model=model, usage_id=usage_id), tools=[])


def test_resume_with_agent_none_keeps_persisted_agent(tmp_path):
    """A model change written to base_state.json survives a reload with agent=None."""
    file_store = LocalFileStore(str(tmp_path))
    workspace = LocalWorkspace(working_dir=str(tmp_path))

    cid = uuid.uuid4()
    state = ConversationState.create(
        id=cid,
        agent=_agent("model-a"),
        workspace=workspace,
        file_store=file_store,
    )
    # Simulate a durable switch: rewrite the agent on base_state.json.
    state.agent = _agent("model-b")
    assert state.agent.llm.model == "model-b"

    # Reload without supplying an agent -> base_state.json is authoritative.
    reloaded = ConversationState.create(
        id=cid,
        agent=None,
        workspace=workspace,
        file_store=LocalFileStore(str(tmp_path)),
    )
    assert reloaded.agent.llm.model == "model-b"


def test_resume_with_explicit_agent_overrides(tmp_path):
    """Passing an agent on resume keeps the legacy verify-and-override behavior."""
    file_store = LocalFileStore(str(tmp_path))
    workspace = LocalWorkspace(working_dir=str(tmp_path))
    cid = uuid.uuid4()

    ConversationState.create(
        id=cid,
        agent=_agent("model-a"),
        workspace=workspace,
        file_store=file_store,
    )

    reloaded = ConversationState.create(
        id=cid,
        agent=_agent("model-c"),
        workspace=workspace,
        file_store=LocalFileStore(str(tmp_path)),
    )
    assert reloaded.agent.llm.model == "model-c"


def test_new_conversation_requires_agent(tmp_path):
    """Creating a brand-new state (no base_state.json) still requires an agent."""
    with pytest.raises(ValueError, match="agent is required"):
        ConversationState.create(
            id=uuid.uuid4(),
            agent=None,
            workspace=LocalWorkspace(working_dir=str(tmp_path)),
            file_store=LocalFileStore(str(tmp_path)),
        )


def test_resume_drops_stored_mcp_server_without_command_or_url(tmp_path):
    """A state stored while the settings API accepted ``{}`` still resumes."""
    from openhands.sdk.conversation.persistence_const import BASE_STATE

    file_store = LocalFileStore(str(tmp_path))
    workspace = LocalWorkspace(working_dir=str(tmp_path))
    cid = uuid.uuid4()
    agent = Agent(
        llm=LLM(model="model-a", usage_id="default"),
        tools=[],
        mcp_config={"good": MCPServer(command="uvx", args=["fetch"])},
    )
    ConversationState.create(
        id=cid, agent=agent, workspace=workspace, file_store=file_store
    )
    base_state = tmp_path / BASE_STATE
    payload = json.loads(base_state.read_text())
    payload["agent"]["mcp_config"]["qa-empty"] = {"enabled": True}
    base_state.write_text(json.dumps(payload))

    reloaded = ConversationState.create(
        id=cid,
        agent=None,
        workspace=workspace,
        file_store=LocalFileStore(str(tmp_path)),
    )
    assert list(reloaded.agent.mcp_config) == ["good"]
