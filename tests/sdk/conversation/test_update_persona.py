import json
from pathlib import Path

import pytest

from openhands.sdk import LocalConversation, Message, TextContent
from openhands.sdk.agent import Agent
from openhands.sdk.agent.acp_agent import ACPAgent
from openhands.sdk.context import AgentContext
from openhands.sdk.conversation.persistence_const import BASE_STATE
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.event import SystemPromptEvent
from openhands.sdk.event.condenser import Condensation, CondensationSummaryEvent
from openhands.sdk.skills import Skill
from openhands.sdk.testing import TestLLM
from openhands.sdk.tool import Tool
from openhands.tools.file_editor import FileEditorTool
from openhands.tools.file_editor.definition import FileEditorAction


@pytest.fixture
def persona_conversation(tmp_path):
    conversation = LocalConversation(
        agent=Agent(
            llm=TestLLM.from_messages([], model="gpt-4o-mini"),
            tools=[],
            persona="Original character: speaks briefly.",
            agent_context=AgentContext(
                load_user_skills=False,
                load_project_skills=False,
                load_public_skills=False,
            ),
        ),
        workspace=tmp_path,
        persistence_dir=str(tmp_path / "persist"),
        visualizer=None,
    )
    conversation.send_message(
        Message(role="user", content=[TextContent(text="Keep this history.")])
    )
    yield conversation
    conversation.close()


def test_update_persona_changes_effective_prompt_not_original_history(
    persona_conversation,
):
    conversation = persona_conversation
    before = [event.model_dump_json() for event in conversation.state.events]
    original_agent = conversation.agent
    leaf = conversation.state.leaf_event_id
    persona = "New character: a fictional human called 米粥, with a playful voice."

    conversation.update_persona(persona)

    assert conversation.agent.persona == persona
    assert conversation.state.agent is conversation.agent
    assert conversation.agent.llm is original_agent.llm
    assert conversation.agent.tools == original_agent.tools
    assert conversation.state.leaf_event_id == leaf
    assert [event.model_dump_json() for event in conversation.state.events] == before
    prompt = conversation.state.view.events[0]
    assert isinstance(prompt, SystemPromptEvent)
    assert persona in prompt.system_prompt.text
    assert "Original character" not in prompt.system_prompt.text
    assert conversation.state.enforced_view_snapshot().events[0] == prompt

    conversation.update_persona(None)
    reset_prompt = conversation.state.view.events[0]
    assert isinstance(reset_prompt, SystemPromptEvent)
    assert reset_prompt.system_prompt.text == conversation.agent.static_system_message
    assert persona not in reset_prompt.system_prompt.text
    assert [event.model_dump_json() for event in conversation.state.events] == before


def test_updated_persona_survives_resume_navigation_and_fork(persona_conversation):
    conversation = persona_conversation
    persona = "A fictional librarian who speaks in short rhymes."
    conversation.update_persona(persona)
    conversation_id = conversation.id
    persistence = str(conversation.state.persistence_dir)
    leaf = conversation.state.leaf_event_id
    conversation.close()
    resumed = LocalConversation(
        agent=None,
        workspace=conversation.workspace,
        persistence_dir=str(Path(persistence).parent),
        conversation_id=conversation_id,
        visualizer=None,
    )
    try:
        assert isinstance(resumed.agent, Agent)
        assert resumed.agent.persona == persona
        prompt = resumed.state.view.events[0]
        assert isinstance(prompt, SystemPromptEvent)
        assert persona in prompt.system_prompt.text
        resumed.navigate_to(None)
        resumed.send_message("A new branch without losing the character.")
        branch_prompt = resumed.state.view.events[0]
        assert isinstance(branch_prompt, SystemPromptEvent)
        assert persona in branch_prompt.system_prompt.text
        fork = resumed.fork(from_event_id=leaf)
        try:
            assert isinstance(fork.agent, Agent)
            assert fork.agent.persona == persona
            fork_prompt = fork.state.view.events[0]
            assert isinstance(fork_prompt, SystemPromptEvent)
            assert persona in fork_prompt.system_prompt.text
            assert fork.state.leaf_event_id == leaf
        finally:
            fork.close()
    finally:
        resumed.close()


def test_persona_override_survives_condensation_of_the_original_prompt(
    persona_conversation,
):
    conversation = persona_conversation
    originals = list(conversation.state.events)
    persona = "A new fictional character retained after compression."
    conversation.update_persona(persona)
    with conversation.state:
        conversation.state.append_event(
            Condensation(
                forgotten_event_ids={event.id for event in originals},
                summary="The user prefers concise conversation.",
                summary_offset=0,
                llm_response_id="synthetic-summary",
            )
        )
    conversation.state.rebuild_view()
    view = conversation.state.enforced_view_snapshot()
    prompt = view.events[0]
    assert isinstance(prompt, SystemPromptEvent)
    assert persona in prompt.system_prompt.text
    assert any(isinstance(event, CondensationSummaryEvent) for event in view.events)
    assert list(conversation.state.events)[: len(originals)] == originals


def test_update_persona_rejects_busy_and_inline_prompt_without_changes(
    persona_conversation,
):
    conversation = persona_conversation
    original = conversation.agent
    conversation.state.execution_status = ConversationExecutionStatus.RUNNING
    with pytest.raises(ValueError, match="running"):
        conversation.update_persona("Do not apply while running.")
    assert conversation.agent is original
    conversation.state.execution_status = ConversationExecutionStatus.IDLE
    conversation.agent = original.model_copy(update={"system_prompt": "Inline prompt"})
    conversation.state.agent = conversation.agent
    with pytest.raises(ValueError, match="system_prompt"):
        conversation.update_persona("Do not silently ignore this persona.")
    assert conversation.agent.persona == original.persona


def test_update_persona_rejects_acp_before_starting_it(tmp_path):
    conversation = LocalConversation(
        agent=ACPAgent(acp_command=["echo", "test"]),
        workspace=tmp_path,
        visualizer=None,
    )
    try:
        with pytest.raises(ValueError, match="OpenHands"):
            conversation.update_persona("Not an ACP session update.")
    finally:
        conversation.close()


def test_update_persona_rolls_back_when_persistence_fails(
    persona_conversation,
    monkeypatch,
):
    conversation = persona_conversation
    state = conversation.state
    original_agent = conversation.agent
    before = json.loads(state._fs.read(BASE_STATE))
    original_write = state._fs.write
    failed = False

    def fail_once(path, content):
        nonlocal failed
        if path == BASE_STATE and not failed:
            failed = True
            raise OSError("synthetic persistence failure")
        return original_write(path, content)

    monkeypatch.setattr(state._fs, "write", fail_once)
    with pytest.raises(OSError, match="synthetic"):
        conversation.update_persona("This update must not partially apply.")
    assert conversation.agent is original_agent
    assert state.agent is original_agent
    assert state.agent.persona == before["agent"]["persona"]
    assert "This update" not in state.view.events[0].system_prompt.text


def test_update_capabilities_adds_real_editor_and_retains_history_on_resume(
    persona_conversation,
):
    conversation = persona_conversation
    original = conversation.agent
    before = [event.model_dump_json() for event in conversation.state.events]
    leaf = conversation.state.leaf_event_id
    skill = Skill(name="file-writing", content="Use the editor to create real files.")

    conversation.update_capabilities(
        [Tool(name=FileEditorTool.name)],
        skills=[skill],
        disabled_skills=[],
        tool_concurrency_limit=4,
        include_default_tools=[*original.include_default_tools, "SwitchLLMTool"],
    )

    editor = conversation.agent.tools_map[FileEditorTool.name]
    assert "switch_llm" in conversation.agent.tools_map
    path = Path(conversation.workspace.working_dir) / "micho.txt"
    result = editor.executor(
        FileEditorAction(
            command="create", path=str(path), file_text="Micho can write real files."
        ),
        conversation,
    )
    assert not result.is_error
    assert path.read_text() == "Micho can write real files."
    assert conversation.agent.llm is original.llm
    assert conversation.agent.persona == original.persona
    assert conversation.agent.condenser is original.condenser
    assert conversation.agent.agent_context.skills == [skill]
    assert conversation.state.leaf_event_id == leaf
    assert [event.model_dump_json() for event in conversation.state.events] == before
    conversation.update_capabilities([Tool(name=FileEditorTool.name)], skills=[skill])
    assert [tool.name for tool in conversation.agent.tools].count(
        FileEditorTool.name
    ) == 1
    persistence = str(Path(conversation.state.persistence_dir).parent)
    conversation_id = conversation.id
    conversation.close()
    resumed = LocalConversation(
        agent=None,
        workspace=conversation.workspace,
        persistence_dir=persistence,
        conversation_id=conversation_id,
        visualizer=None,
    )
    try:
        resumed._ensure_agent_ready()
        assert FileEditorTool.name in resumed.agent.tools_map
        assert resumed.agent.persona == original.persona
        assert [event.model_dump_json() for event in resumed.state.events] == before
        fork = resumed.fork(from_event_id=leaf)
        try:
            fork._ensure_agent_ready()
            assert FileEditorTool.name in fork.agent.tools_map
            assert fork.agent.persona == original.persona
        finally:
            fork.close()
    finally:
        resumed.close()


def test_update_capabilities_rejects_active_runs_and_removal_without_changes(
    persona_conversation,
):
    conversation = persona_conversation
    original = conversation.agent
    conversation.state.execution_status = ConversationExecutionStatus.RUNNING
    with pytest.raises(ValueError, match="running"):
        conversation.update_capabilities([Tool(name=FileEditorTool.name)])
    assert conversation.agent is original
    conversation.state.execution_status = ConversationExecutionStatus.IDLE
    conversation.update_capabilities([Tool(name=FileEditorTool.name)])
    updated = conversation.agent
    with pytest.raises(ValueError, match="removed"):
        conversation.update_capabilities([])
    assert conversation.agent is updated


def test_capability_update_rolls_back_on_persistence_failure(
    persona_conversation, monkeypatch
):
    conversation = persona_conversation
    original = conversation.agent
    write = conversation.state._fs.write
    failed = False

    def fail_once(path, content):
        nonlocal failed
        if path == BASE_STATE and not failed:
            failed = True
            raise OSError("synthetic capability persistence failure")
        return write(path, content)

    monkeypatch.setattr(conversation.state._fs, "write", fail_once)
    with pytest.raises(OSError, match="synthetic"):
        conversation.update_capabilities([Tool(name=FileEditorTool.name)])
    assert conversation.agent is original
    assert conversation.state.agent is original
    assert FileEditorTool.name not in original.tools_map
