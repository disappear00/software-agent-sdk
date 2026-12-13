from pathlib import Path
from uuid import uuid4

import pytest

from openhands.sdk import LocalConversation
from openhands.sdk.agent import ACPAgent, Agent
from openhands.sdk.context import AgentContext
from openhands.sdk.conversation.state import ConversationExecutionStatus
from openhands.sdk.errors import Conflict
from openhands.sdk.testing import TestLLM


def test_append_assistant_message_is_idempotent_and_survives_reload(tmp_path):
    conversation = LocalConversation(
        agent=Agent(
            llm=TestLLM.from_messages([]),
            tools=[],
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
    try:
        conversation.send_message("Keep the original user message.")
        before = [event.model_dump_json() for event in conversation.state.events]
        head = conversation.state.leaf_event_id
        event_id = str(uuid4())
        message = conversation.append_assistant_message(
            event_id, "又来折腾了？我看着呢。"
        )
        assert message.parent_id == head
        assert message.llm_message.role == "assistant"
        assert (
            conversation.append_assistant_message(event_id, "又来折腾了？我看着呢。")
            == message
        )
        assert [event.model_dump_json() for event in conversation.state.events][
            : len(before)
        ] == before
        assert sum(event.id == event_id for event in conversation.state.events) == 1
        with pytest.raises(Conflict):
            conversation.append_assistant_message(event_id, "Different content.")
        conversation.navigate_to(head)
        with pytest.raises(Conflict, match="another branch"):
            conversation.append_assistant_message(event_id, "又来折腾了？我看着呢。")
        assert conversation.state.leaf_event_id == head
        conversation.navigate_to(message.id)
        assert conversation.state.persistence_dir is not None
        conversation_id, persistence = (
            conversation.id,
            str(Path(conversation.state.persistence_dir).parent),
        )
        conversation.close()
        resumed = LocalConversation(
            agent=None,
            workspace=tmp_path,
            persistence_dir=persistence,
            conversation_id=conversation_id,
            visualizer=None,
        )
        try:
            assert (
                resumed.append_assistant_message(event_id, "又来折腾了？我看着呢。")
                == message
            )
            assert sum(event.id == event_id for event in resumed.state.events) == 1
        finally:
            resumed.close()
    finally:
        conversation.close()


def test_append_assistant_message_refuses_a_running_conversation(tmp_path):
    conversation = LocalConversation(
        agent=Agent(llm=TestLLM.from_messages([]), tools=[]),
        workspace=tmp_path,
        visualizer=None,
    )
    try:
        conversation.state.execution_status = ConversationExecutionStatus.RUNNING
        with pytest.raises(Conflict):
            conversation.append_assistant_message(str(uuid4()), "Do not interrupt.")
        assert len(conversation.state.events) == 0
    finally:
        conversation.state.execution_status = ConversationExecutionStatus.IDLE
        conversation.close()


def test_append_assistant_message_refuses_an_acp_owned_transcript(tmp_path):
    conversation = LocalConversation(
        agent=ACPAgent(acp_command=["not-launched"]),
        workspace=tmp_path,
        visualizer=None,
    )
    try:
        with pytest.raises(ValueError, match="ACP"):
            conversation.append_assistant_message(str(uuid4()), "Do not inject.")
        assert len(conversation.state.events) == 0
    finally:
        conversation.close()
