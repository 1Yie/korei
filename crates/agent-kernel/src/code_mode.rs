//! Code Mode's model control surface and turn-borrowed host execution contract.

use agent_llm_core::types::ToolCall;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::{
    engine::{Engine, EngineIo},
    invocation::{InvocationStopReason, InvocationTurn},
};

pub const SCRIPT_TOOL_NAME: &str = "codemode";
pub const CONTROL_TOOL_NAME: &str = "code_mode";
/// Keep a valid protocol envelope for replay. Only the live request and the
/// host's execution artifacts should carry executable source or input data.
pub fn history_call(mut call: ToolCall) -> ToolCall {
    if call.name == SCRIPT_TOOL_NAME {
        call.arguments = r#"{"code":"/* archived program */"}"#.into();
    } else if call.name == CONTROL_TOOL_NAME {
        call.arguments = r#"{"code":"/* archived program */","params":null}"#.into();
    }
    call
}

pub const MAX_MODEL_RESULT_BYTES: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineStrategy {
    #[default]
    ReAct,
    CodeMode,
}

/// Untrusted program inputs. Identity and effective limits come from the host.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeModeRequest {
    pub code: String,
    #[serde(default)]
    pub params: Value,
    pub limits: Option<Map<String, Value>>,
    /// What this program is about to do. Empty when the model omitted it.
    #[serde(default)]
    pub summary: String,
    /// What the model expects the program to produce. Not an execution result.
    #[serde(default)]
    pub expected_effect: String,
}

impl CodeModeRequest {
    pub fn parse_script(arguments: &str) -> Result<Self, String> {
        let value = crate::schema::parse_arguments(arguments).map_err(String::from)?;
        crate::schema::validate(&script_schema()["function"]["parameters"], &value)
            .map_err(String::from)?;
        serde_json::from_value(value).map_err(|error| error.to_string())
    }

    pub fn parse(arguments: &str) -> Result<Self, String> {
        let value = crate::schema::parse_arguments(arguments).map_err(String::from)?;
        crate::schema::validate(&control_schema()["function"]["parameters"], &value)
            .map_err(String::from)?;
        serde_json::from_value(value).map_err(|error| error.to_string())
    }
}

pub fn script_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": SCRIPT_TOOL_NAME,
            "description": "Run JavaScript to combine tool calls, parallelize independent reads, or filter large results. Direct tools remain available. Use await tools.<name>({ ... }) with the same arguments and permissions. Calls affect the real workspace even if the script fails. Await all work. Waiting for tools pauses the script budget. Tool and parent timeouts still apply. Emit selected text with text(value), console or return. Use image(result) for a single image or a group, image(result.images[0]) to select from a group, and result.note for its description. Emit at most 16 images. Discover the current role's tools with ALL_TOOLS, await api(name), await searchTools(query) or await describeTool(name). store(key, value) and load(key) share small JSON values across successful scripts in this session. exit() ends early. No Node APIs, filesystem or network globals.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type":"string","minLength":1,"description":"JavaScript async function body, without fences."}},
                "required": ["code"],
                "additionalProperties": false
            }
        }
    })
}

pub(crate) fn script_preview(call: &ToolCall) -> String {
    if call.name != SCRIPT_TOOL_NAME {
        return String::new();
    }
    CodeModeRequest::parse_script(&call.arguments)
        .map(|r| r.code)
        .unwrap_or_default()
}

pub fn control_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": CONTROL_TOOL_NAME,
            "description": "Execute a JavaScript program for workspace work, including individual reads, edits, and commands. Native APIs: await fs.readDir(path) returns entry names; await fs.readText(path) returns UTF-8 text; await fs.writeText(path, content) writes text; await process.run({program, args, cwd, timeoutMs}) returns stdout, stderr, and exitCode. Process args, cwd, and timeoutMs are optional; no shell is implicit. Use JavaScript for traversal, filtering, and data transformation.\nUse tools.list(null), tools.describe(name), and tools.call(name, args) for external services, interaction, and specialized capabilities without a native equivalent. Await effects before returning JSON. params contains program inputs; console.log and console.error emit diagnostics. Imports, require, Node globals, and ambient filesystem access are unavailable.\nsummary describes intent and expected_effect predicts a result; neither claims completion. File edits remain private until the host publishes them. Errors, timeouts, or cancellation may require a user publication decision. A human refusal ends the program and returns control to the model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "JavaScript async function body."},
                    "params": {"description": "JSON input data available through the params binding."},
                    "summary": {"type": "string", "description": "What this program will do."},
                    "expected_effect": {"type": "string", "description": "The result this program is expected to produce."},
                    "limits": {
                        "type": "object",
                        "description": "Optional requested execution limits, clamped to host limits."
                    }
                },
                "required": ["code", "params"],
                "additionalProperties": false
            }
        }
    })
}

/// Resources borrowed from the current turn, including its shared policy gates.
pub struct CodeModeContext<'turn> {
    pub engine: &'turn Engine,
    pub io: &'turn EngineIo,
    pub turn: &'turn InvocationTurn,
    pub control_call: &'turn ToolCall,
    pub tool_ctx: &'turn std::sync::Arc<crate::tools::registry::ToolCtx>,
    pub parent_identity: Option<&'turn crate::invocation_scope::InvocationIdentity>,
    pub parent_deadline: Option<std::time::Instant>,
    /// Kernel-generated outer request identity, independent of guest input.
    pub request_id: u64,
    /// Host must reserve an attempt from this allowance before each inner
    /// dispatch, including concurrent dispatches. Creating a scope cannot reset it.
    /// usize::MAX means no configured parent call cap. Every program still
    /// requires independent finite host runtime and dispatch limits.
    pub remaining_tool_calls: usize,
    /// Images explicitly selected from nested tool results by the host.
    pub images: &'turn mut Vec<agent_llm_core::types::ImageRef>,
}

/// Only this explicit model projection reaches outer history and tool events.
pub struct CodeModeOutcome {
    pub model_result: String,
    pub is_error: bool,
    /// Actual gateway attempts, including failed attempts; never a guest count.
    pub attempted_calls: usize,
    /// Trusted host provenance. Human refusal must come from
    /// `InvocationAudit.stop_reason`, never denied flags or error text.
    pub stop_reason: Option<InvocationStopReason>,
}

impl CodeModeOutcome {
    pub(crate) fn rejected(message: impl Into<String>) -> Self {
        Self {
            model_result: message.into(),
            is_error: true,
            attempted_calls: 0,
            stop_reason: None,
        }
    }

    pub(crate) fn bound_projection(&mut self) {
        if self.model_result.len() > MAX_MODEL_RESULT_BYTES {
            const SUFFIX: &str = "\n[model result truncated]";
            let mut end = MAX_MODEL_RESULT_BYTES - SUFFIX.len();
            while !self.model_result.is_char_boundary(end) {
                end -= 1;
            }
            self.model_result.truncate(end);
            self.model_result.push_str(SUFFIX);
        }
    }
}

/// The host owns the VM, effective limits, execution identity, scope, artifacts
/// and audit. It must stop admission, drain gateway completions, finalize
/// artifacts and terminal audit, then emit one execution terminal and return.
/// Cancellation is cooperative: the kernel awaits cleanup instead of dropping
/// this future. All capabilities must use the context's turn and scoped gateway.
#[async_trait::async_trait]
pub trait CodeModeHandler: Send + Sync {
    async fn execute(
        &self,
        request: CodeModeRequest,
        context: CodeModeContext<'_>,
    ) -> CodeModeOutcome;
}
