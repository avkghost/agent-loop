"""MCP client for connecting to external MCP servers."""

import asyncio
import contextlib
import copy
import json
from contextlib import AsyncExitStack
from typing import Dict, Any, Optional

from .. import config, envelope

_MISSING = object()


class MCPContractError(ValueError):
    """An MCP tool does not provide the schema Agent Loop needs. The tool is not offered to the model."""


def tool_parameters(tool: Any) -> Dict[str, Any]:
    """The parameter schema for an SDK tool (mcp.types.Tool), copied from its input_schema.

    Nothing is invented. A missing, non-object, or malformed schema raises MCPContractError instead of becoming an
    empty parameter list. A declared object without properties means the tool takes no arguments.
    """
    name = getattr(tool, "name", "<unnamed>")
    schema = getattr(tool, "input_schema", _MISSING)
    if schema is _MISSING:
        raise MCPContractError(f"tool {name}: the SDK tool has no input_schema attribute")
    if not isinstance(schema, dict):
        raise MCPContractError(f"tool {name}: input_schema is not a JSON object")
    if schema.get("type") != "object":
        raise MCPContractError(f"tool {name}: input_schema must declare type 'object'")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise MCPContractError(f"tool {name}: input_schema properties must be an object")
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        raise MCPContractError(f"tool {name}: input_schema required must be a list of property names")
    parameters = copy.deepcopy(schema)
    parameters.pop("$schema", None)  # a dialect marker, not a parameter; the provider does not need it
    parameters["properties"] = copy.deepcopy(properties)
    parameters["required"] = list(required)
    return parameters


def offered_tools(listed: Any) -> list:
    """The discovered tools that satisfy the schema contract. Each excluded tool is reported, never silently dropped."""
    accepted = []
    for tool in listed:
        try:
            tool_parameters(tool)
        except MCPContractError as exc:
            print(f"  ⚠️ Not offered to the model: {exc}")
            continue
        accepted.append(tool)
    return accepted


class MCPClientManager:
    """Manages connections to MCP servers and tool discovery."""

    def __init__(self):
        """Initialize the MCP client manager."""
        self.sessions = {}  # server_name -> ClientSession
        self.tools_cache = {}  # server_name -> list of tools
        self.server_info = {}  # negotiated protocol, identity, capabilities, and transport
        self.exit_stack = None  # AsyncExitStack for managing context managers

    async def connect_all(self, config_data: Dict[str, Any]) -> None:
        """Connect to all configured MCP servers."""
        mcp_servers = config_data.get("mcpServers", {})

        if not mcp_servers:
            print("ℹ️ No MCP servers configured (mcp_servers.json is empty or missing)")
            return

        # Try importing the MCP SDK
        try:
            from mcp.client import Client
            from mcp.client.stdio import StdioServerParameters
            from mcp.client.streamable_http import streamable_http_client
        except ImportError:
            print("⚠️ MCP SDK not available. Run: pip install mcp")
            print("   Proceeding with local tools only.")
            return

        # Create the exit stack for managing all server contexts
        self.exit_stack = contextlib.AsyncExitStack()
        await self.exit_stack.__aenter__()

        for server_name, server_config in mcp_servers.items():
            try:
                print(f"🔗 Connecting to MCP server: {server_name}")

                try:
                    transport_name = "stdio"
                    if server_config.get("type") == "http" or "url" in server_config:
                        url = server_config.get("url")
                        if not url:
                            raise ValueError("HTTP server requires 'url'")
                        transport_name = "streamable-http"
                        import httpx2
                        headers = server_config.get("headers", {})
                        if not isinstance(headers, dict) or not all(
                            isinstance(key, str) and isinstance(value, str)
                            for key, value in headers.items()
                        ):
                            raise ValueError("HTTP headers must be a string-to-string object")
                        http_client = httpx2.AsyncClient(
                            headers=headers,
                            timeout=float(server_config.get("timeout", config.MCP_TOOL_TIMEOUT)),
                            follow_redirects=False,
                        )
                        await self.exit_stack.enter_async_context(http_client)
                        transport = streamable_http_client(url, http_client=http_client)
                        session = Client(transport, read_timeout_seconds=config.MCP_TOOL_TIMEOUT, mode="auto")
                    else:
                        command = server_config.get("command")
                        if not command:
                            raise ValueError("stdio server requires 'command'")
                        stdio_params = StdioServerParameters(
                            command=command,
                            args=server_config.get("args", []),
                            env=server_config.get("env"),
                            cwd=server_config.get("cwd"),
                        )
                        session = Client(stdio_params, read_timeout_seconds=config.MCP_TOOL_TIMEOUT, mode="auto")

                    await self.exit_stack.enter_async_context(session)

                    # Discover tools. A tool whose schema breaks the contract is reported and not offered to the model.
                    response = await session.list_tools()
                    listed = response.tools if hasattr(response, "tools") else []
                    tools = offered_tools(listed)

                    self.sessions[server_name] = session
                    self.tools_cache[server_name] = tools
                    self.server_info[server_name] = {
                        "transport": transport_name,
                        "protocol_version": getattr(session, "protocol_version", None),
                        "server_info": _jsonable(getattr(session, "server_info", None)),
                        "capabilities": _jsonable(getattr(session, "server_capabilities", None)),
                        "tools": len(tools),
                    }

                    version = self.server_info[server_name]["protocol_version"] or "unknown"
                    print(f"  ✅ Connected ({transport_name}, protocol {version}). Discovered {len(tools)} tool(s)")

                except Exception as e:
                    print(f"  ⚠️ Connection failed: {e}")
                    continue

            except Exception as e:
                print(f"  ⚠️ Unexpected error: {e}")
                continue

    def get_openai_tools(self) -> list:
        """Get OpenAI-format tool schemas for all discovered MCP tools."""
        tools = []

        for server_name, server_tools in self.tools_cache.items():
            for tool in server_tools:
                # The tool's declared schema, copied whole, is what the model sees. Tools whose schema does not
                # satisfy the contract were already excluded at discovery, so this does not fail here.
                openai_tool = {
                    "type": "function",
                    "function": {
                        "name": f"mcp_{server_name}_{tool.name}",
                        "description": tool.description or f"Tool from {server_name}",
                        "parameters": tool_parameters(tool),
                    }
                }
                tools.append(openai_tool)

        return tools

    def diagnostics(self) -> Dict[str, Any]:
        """Return negotiated MCP metadata without exposing live SDK objects."""
        return copy.deepcopy(self.server_info)

    def _selected_sessions(self, server_name: Optional[str]):
        if server_name is not None:
            session = self.sessions.get(server_name)
            if session is not None:
                yield server_name, session
            return
        yield from self.sessions.items()

    async def list_resources(self, server_name: Optional[str] = None) -> Dict[str, list]:
        """List resources from connected servers that advertise resources."""
        result = {}
        for name, session in self._selected_sessions(server_name):
            capabilities = getattr(session, "server_capabilities", None)
            if not capabilities or not getattr(capabilities, "resources", None):
                result[name] = []
                continue
            response = await asyncio.wait_for(session.list_resources(), timeout=config.MCP_TOOL_TIMEOUT)
            result[name] = list(getattr(response, "resources", []))
        return result

    async def read_resource(self, server_name: str, uri: str) -> Any:
        """Read an advertised resource; never submit an unknown URI."""
        session = self.sessions.get(server_name)
        if session is None:
            raise ValueError(f"No connection to MCP server: {server_name}")
        resources = await self.list_resources(server_name)
        advertised = {str(getattr(item, "uri", "")) for item in resources.get(server_name, [])}
        if uri not in advertised:
            raise ValueError(f"Resource is not advertised by server {server_name}: {uri}")
        return await asyncio.wait_for(session.read_resource(uri), timeout=config.MCP_TOOL_TIMEOUT)

    async def list_prompts(self, server_name: Optional[str] = None) -> Dict[str, list]:
        """List prompts from connected servers that advertise prompts."""
        result = {}
        for name, session in self._selected_sessions(server_name):
            capabilities = getattr(session, "server_capabilities", None)
            if not capabilities or not getattr(capabilities, "prompts", None):
                result[name] = []
                continue
            response = await asyncio.wait_for(session.list_prompts(), timeout=config.MCP_TOOL_TIMEOUT)
            result[name] = list(getattr(response, "prompts", []))
        return result

    async def get_prompt(self, server_name: str, name: str, arguments: Optional[Dict[str, str]] = None) -> Any:
        """Retrieve an advertised prompt without exposing it as an implicit model tool."""
        session = self.sessions.get(server_name)
        if session is None:
            raise ValueError(f"No connection to MCP server: {server_name}")
        prompts = await self.list_prompts(server_name)
        advertised = {str(getattr(item, "name", "")) for item in prompts.get(server_name, [])}
        if name not in advertised:
            raise ValueError(f"Prompt is not advertised by server {server_name}: {name}")
        return await asyncio.wait_for(session.get_prompt(name, arguments or {}), timeout=config.MCP_TOOL_TIMEOUT)

    async def call_tool(self, prefixed_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Call an MCP tool and return the result in our envelope format."""
        # Parse the server and tool name from the prefix (mcp_{server}_{tool})
        parts = prefixed_name.split("_", 2)  # Split on first two underscores
        if len(parts) != 3 or parts[0] != "mcp":
            return envelope.error_validation(
                f"Invalid MCP tool name format: {prefixed_name}",
                fixable=False
            )

        server_name = parts[1]
        tool_name = parts[2]

        # Get the session
        session = self.sessions.get(server_name)
        if not session:
            return envelope.error_validation(
                f"No connection to MCP server: {server_name}",
                fixable=False
            )

        # Only tools that passed schema discovery are callable. A tool the server did not list, or one excluded for a
        # schema that breaks the contract, is rejected here, before anything is sent to the server.
        if tool_name not in {tool.name for tool in self.tools_cache.get(server_name, [])}:
            return envelope.error_validation(
                f"MCP tool {prefixed_name} is not an advertised tool of server {server_name}; it was not sent.",
                fixable=False,
                description="The tool was not listed by the server or did not pass schema discovery. It was not called.",
            )

        # Everything below happens after the call may have been submitted, so any failure
        # leaves the external outcome unknown. Such failures are never retried automatically.
        try:
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments),
                timeout=config.MCP_TOOL_TIMEOUT
            )
        except asyncio.TimeoutError:
            return envelope.error_unknown_outcome(
                f"MCP tool {prefixed_name} timed out after {config.MCP_TOOL_TIMEOUT} seconds. "
                "It may have executed; it was not retried.",
                description="The call was submitted and no response arrived in time.",
            )
        except Exception as e:  # CancelledError and other BaseExceptions propagate untouched
            return envelope.error_unknown_outcome(
                f"MCP tool {prefixed_name} failed during transport ({type(e).__name__}). "
                "It may have executed; it was not retried.",
                description="The connection failed after the call may have been submitted.",
            )

        return envelope.mcp_result_envelope(prefixed_name, result)

    async def close_all(self) -> None:
        """Close all MCP server connections gracefully."""
        try:
            if self.exit_stack:
                # Close all contexts in the stack
                await self.exit_stack.__aexit__(None, None, None)
        except RuntimeError as e:
            # Handle async context manager errors during cleanup
            # This can happen when connections fail mid-setup
            if "cancel scope" not in str(e).lower():
                raise
            # Silently ignore cancel scope errors during cleanup
        except Exception as e:
            # Log but don't raise - we're cleaning up anyway
            print(f"⚠️  Warning during MCP cleanup: {type(e).__name__}: {e}")
        finally:
            # Always clear references
            self.sessions.clear()
            self.tools_cache.clear()
            self.server_info.clear()
            self.exit_stack = AsyncExitStack()


def _jsonable(value: Any) -> Any:
    """Convert SDK/Pydantic metadata into JSON-shaped diagnostics."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _jsonable(dump(mode="json"))
    return str(value)
