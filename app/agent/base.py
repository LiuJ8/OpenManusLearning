from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator

from app.llm import LLM
from app.logger import logger
from app.sandbox.client import SANDBOX_CLIENT
from app.schema import ROLE_TYPE, AgentState, Memory, Message


class BaseAgent(BaseModel, ABC):
    """Abstract base class for managing agent state and execution.

    Provides foundational functionality for state transitions, memory management,
    and a step-based execution loop. Subclasses must implement the `step` method.
    """

    # Core attributes
    name: str = Field(..., description="Unique name of the agent")  # 代理的唯一名称
    description: Optional[str] = Field(None, description="Optional agent description")  # 代理的额外描述

    # Prompts
    system_prompt: Optional[str] = Field(
        None, description="System-level instruction prompt"  # 系统级指令提示
    )
    next_step_prompt: Optional[str] = Field(
        None, description="Prompt for determining next action"  # 用于决定下一步操作的提示
    )

    # Dependencies
    llm: LLM = Field(default_factory=LLM, description="Language model instance")  # 语言模型实例
    memory: Memory = Field(default_factory=Memory, description="Agent's memory store")  # 代理的内存存储
    state: AgentState = Field(
        default=AgentState.IDLE, description="Current agent state"  # 代理的当前状态
    )

    # Execution control
    max_steps: int = Field(default=10, description="Maximum steps before termination")  # 最大执行步数
    current_step: int = Field(default=0, description="Current step in execution")  # 当前执行步数

    duplicate_threshold: int = 2  # 检测重复消息的阈值

    class Config:
        arbitrary_types_allowed = True  # 允许任意类型
        extra = "allow"  # 允许子类添加额外字段

    @model_validator(mode="after")
    def initialize_agent(self) -> "BaseAgent":
        """Initialize agent with default settings if not provided."""
        if self.llm is None or not isinstance(self.llm, LLM):
            self.llm = LLM(config_name=self.name.lower())  # 默认初始化语言模型
        if not isinstance(self.memory, Memory):
            self.memory = Memory()  # 默认初始化内存
        return self

    @asynccontextmanager
    async def state_context(self, new_state: AgentState):
        """Context manager for safe agent state transitions.

        Args:
            new_state: The state to transition to during the context.

        Yields:
            None: Allows execution within the new state.

        Raises:
            ValueError: If the new_state is invalid.
        """
        if not isinstance(new_state, AgentState):
            raise ValueError(f"Invalid state: {new_state}")

        previous_state = self.state
        self.state = new_state  # 切换到新状态
        try:
            yield
        except Exception as e:
            self.state = AgentState.ERROR  # 出错时切换到 ERROR 状态
            raise e
        finally:
            self.state = previous_state  # 恢复之前的状态

    def update_memory(
        self,
        role: ROLE_TYPE,  # type: ignore
        content: str,
        base64_image: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Add a message to the agent's memory.

        Args:
            role: The role of the message sender (user, system, assistant, tool).
            content: The message content.
            base64_image: Optional base64 encoded image.
            **kwargs: Additional arguments (e.g., tool_call_id for tool messages).

        Raises:
            ValueError: If the role is unsupported.
        """
        message_map = {
            "user": Message.user_message,  # 用户消息
            "system": Message.system_message,  # 系统消息
            "assistant": Message.assistant_message,  # 助手消息
            "tool": lambda content, **kw: Message.tool_message(content, **kw),  # 工具消息
        }

        if role not in message_map:
            raise ValueError(f"Unsupported message role: {role}")

        # 根据角色创建消息
        kwargs = {"base64_image": base64_image, **(kwargs if role == "tool" else {})}
        self.memory.add_message(message_map[role](content, **kwargs))

    async def run(self, request: Optional[str] = None) -> str:
        """Execute the agent's main loop asynchronously.

        Args:
            request: Optional initial user request to process.

        Returns:
            A string summarizing the execution results.

        Raises:
            RuntimeError: If the agent is not in IDLE state at start.
        """
        if self.state != AgentState.IDLE:
            raise RuntimeError(f"Cannot run agent from state: {self.state}")

        if request:
            self.update_memory("user", request)  # 将初始请求存入内存

        results: List[str] = []
        async with self.state_context(AgentState.RUNNING):  # 切换到 RUNNING 状态
            while (
                self.current_step < self.max_steps and self.state != AgentState.FINISHED
            ):
                self.current_step += 1
                logger.info(f"Executing step {self.current_step}/{self.max_steps}")
                step_result = await self.step()  # 执行单步逻辑

                # 检查是否陷入循环
                if self.is_stuck():
                    self.handle_stuck_state()  # 处理循环状态

                results.append(f"Step {self.current_step}: {step_result}")

            if self.current_step >= self.max_steps:
                self.current_step = 0
                self.state = AgentState.IDLE  # 重置状态
                results.append(f"Terminated: Reached max steps ({self.max_steps})")
        await SANDBOX_CLIENT.cleanup()  # 清理沙箱环境
        return "\n".join(results) if results else "No steps executed"

    @abstractmethod
    async def step(self) -> str:
        """Execute a single step in the agent's workflow.

        Must be implemented by subclasses to define specific behavior.
        """

    def handle_stuck_state(self):
        """Handle stuck state by adding a prompt to change strategy"""
        stuck_prompt = "\
        Observed duplicate responses. Consider new strategies and avoid repeating ineffective paths already attempted."
        self.next_step_prompt = f"{stuck_prompt}\n{self.next_step_prompt}"  # 更新提示
        logger.warning(f"Agent detected stuck state. Added prompt: {stuck_prompt}")

    def is_stuck(self) -> bool:
        """Check if the agent is stuck in a loop by detecting duplicate content"""
        if len(self.memory.messages) < 2:
            return False

        last_message = self.memory.messages[-1]
        if not last_message.content:
            return False

        # 统计重复消息数量
        duplicate_count = sum(
            1
            for msg in reversed(self.memory.messages[:-1])
            if msg.role == "assistant" and msg.content == last_message.content
        )

        return duplicate_count >= self.duplicate_threshold  # 超过阈值则认为陷入循环

    @property
    def messages(self) -> List[Message]:
        """Retrieve a list of messages from the agent's memory."""
        return self.memory.messages

    @messages.setter
    def messages(self, value: List[Message]):
        """Set the list of messages in the agent's memory."""
        self.memory.messages = value
