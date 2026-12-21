// Modified by Jonathan Mohrbacher, 2026: test summarized thinking on Vertex Claude path; invert GcpVertexAIModel::known_location() so only legacy gemini-1*/gemini-2* map to Iowa and newer/named Gemini models map to Global; enable thinking block_binding drop_block for Claude 5.1+ and add strip_thinking_history request helper.
use super::{anthropic, google};
use crate::conversation::message::Message;
use anyhow::{Context, Result};
use oi_kit_providers::conversation::token_usage::{ProviderUsage, Usage};
use oi_kit_providers::formats::anthropic::{AnthropicFormatOptions, PrefixMismatchBehavior};
use oi_kit_providers::model::ModelConfig;
use rmcp::model::Tool;
use serde_json::Value;

use std::fmt;

pub type StreamingMessageStream = std::pin::Pin<
    Box<
        dyn futures::Stream<Item = anyhow::Result<(Option<Message>, Option<ProviderUsage>)>>
            + Send
            + 'static,
    >,
>;

/// Sensible default values of Google Cloud Platform (GCP) locations for model deployment.
///
/// Each variant corresponds to a specific GCP region where models can be hosted.
#[derive(Debug, Clone, PartialEq, Eq, Copy)]
pub enum GcpLocation {
    /// Represents the us-central1 region in Iowa
    Iowa,
    /// Represents the us-east5 region in Ohio
    Ohio,
    /// Represents the global endpoint (required for Gemini 3 models)
    Global,
}

impl fmt::Display for GcpLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Iowa => write!(f, "us-central1"),
            Self::Ohio => write!(f, "us-east5"),
            Self::Global => write!(f, "global"),
        }
    }
}

/// Represents errors that can occur during model operations.
///
/// This enum encompasses various error conditions that might arise when working
/// with GCP Vertex AI models, including unsupported models, invalid requests,
/// and unsupported locations.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// Error when an unsupported Vertex AI model is specified
    #[error("Unsupported Vertex AI model: {0}")]
    UnsupportedModel(String),
    /// Error when the request structure is invalid
    #[error("Invalid request structure: {0}")]
    InvalidRequest(String),
    /// Error when an unsupported GCP location is specified
    #[error("Unsupported GCP location: {0}")]
    UnsupportedLocation(String),
}

/// Default model for GCP Vertex AI.
pub const DEFAULT_MODEL: &str = "gemini-3.8-flash";

pub const KNOWN_MODELS: &[&str] = &[
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-opus-4-5@20251101",
    "claude-sonnet-4-5@20250929",
    "claude-opus-4-1@20250805",
    "claude-haiku-4-5@20251001",
    "claude-opus-4@20250514",
    "claude-sonnet-4@20250514",
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    DEFAULT_MODEL,
];

/// Represents available GCP Vertex AI models for goose.
///
/// This enum encompasses different model families that are supported
/// in the GCP Vertex AI platform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GcpVertexAIModel {
    /// Claude model family
    Claude(String),
    /// Gemini model family
    Gemini(String),
    /// MaaS (Model as a Service) models from Model Garden
    /// Contains (publisher, full_model_name)
    MaaS(String, String),
}

impl fmt::Display for GcpVertexAIModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Claude(name) => write!(f, "{name}"),
            Self::Gemini(name) => write!(f, "{name}"),
            Self::MaaS(_, name) => write!(f, "{name}"),
        }
    }
}

impl GcpVertexAIModel {
    /// Returns the default GCP location for the model.
    ///
    /// Location routing by model family:
    /// - Claude models: Ohio (us-east5)
    /// - Legacy Gemini models (gemini-1*, gemini-2*): Iowa (us-central1)
    /// - Newer and named Gemini models (Gemini 3+, 4+, non-numeric names like Helium): Global
    /// - MaaS models: Iowa (us-central1)
    pub fn known_location(&self) -> GcpLocation {
        match self {
            Self::Claude(_) => GcpLocation::Ohio,
            Self::Gemini(name) => match oi_kit_providers::model::classify_gemini_model(name) {
                Some(oi_kit_providers::model::GeminiGeneration::Current) => GcpLocation::Global,
                _ => GcpLocation::Iowa,
            },
            Self::MaaS(_, _) => GcpLocation::Iowa,
        }
    }
}

impl TryFrom<&str> for GcpVertexAIModel {
    type Error = ModelError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if s.starts_with("claude-") {
            Ok(Self::Claude(s.to_string()))
        } else if s.starts_with("gemini-") {
            Ok(Self::Gemini(s.to_string()))
        } else if s.ends_with("-maas") {
            let publisher = s
                .split('-')
                .next()
                .ok_or_else(|| ModelError::UnsupportedModel(s.to_string()))?
                .to_string();
            Ok(Self::MaaS(publisher, s.to_string()))
        } else {
            Err(ModelError::UnsupportedModel(s.to_string()))
        }
    }
}

/// Holds context information for a model request since the Vertex AI platform
/// supports multiple model families.
///
/// This structure maintains information about the model being used
/// and provides utility methods for handling model-specific operations.
#[derive(Debug, Clone)]
pub struct RequestContext {
    /// The GCP Vertex AI model being used
    pub model: GcpVertexAIModel,
}

impl RequestContext {
    /// Creates a new RequestContext from a model ID string.
    ///
    /// # Arguments
    /// * `model_id` - The string identifier of the model
    ///
    /// # Returns
    /// * `Result<Self>` - A new RequestContext if the model ID is valid
    pub fn new(model_id: &str) -> Result<Self> {
        Ok(Self {
            model: GcpVertexAIModel::try_from(model_id)
                .with_context(|| format!("Failed to parse model ID: {model_id}"))?,
        })
    }

    /// Returns the provider associated with the model.
    pub fn provider(&self) -> ModelProvider {
        match &self.model {
            GcpVertexAIModel::Claude(_) => ModelProvider::Anthropic,
            GcpVertexAIModel::Gemini(_) => ModelProvider::Google,
            GcpVertexAIModel::MaaS(publisher, _) => ModelProvider::MaaS(publisher.clone()),
        }
    }
}

/// Represents available model providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelProvider {
    /// Anthropic provider (Claude models)
    Anthropic,
    /// Google provider (Gemini models)
    Google,
    /// MaaS provider (Model as a Service from Model Garden)
    MaaS(String),
}

impl ModelProvider {
    /// Returns the string representation of the provider.
    pub fn as_str(&self) -> String {
        match self {
            Self::Anthropic => "anthropic".to_string(),
            Self::Google => "google".to_string(),
            Self::MaaS(publisher) => publisher.clone(),
        }
    }
}

/// Returns whether a Vertex AI model supports preserved-thinking `block_binding`
/// controls (Claude 5.1+ and 6+).
pub(crate) fn supports_thinking_block_binding(model_name: &str) -> bool {
    let normalized = model_name.to_lowercase();
    let base = normalized.rsplit('/').next().unwrap_or(&normalized);
    let base = base.split('@').next().unwrap_or(base);
    let Some(rest) = base.strip_prefix("claude-") else {
        return false;
    };
    let Some((family, version)) = rest.split_once('-') else {
        return false;
    };
    if !matches!(family, "opus" | "sonnet" | "haiku" | "fable" | "mythos") {
        return false;
    }
    let mut parts = version.split(['-', '.']);
    let Some(major) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return false;
    };
    if major > 5 {
        return true;
    }
    if major == 5 {
        let minor = parts
            .next()
            .filter(|s| s.len() <= 2)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        return minor >= 1;
    }
    false
}

/// Creates an Anthropic-specific Vertex AI request payload.
///
/// # Arguments
/// * `model_config` - Configuration for the model
/// * `system` - System prompt
/// * `messages` - Array of messages
/// * `tools` - Array of available tools
///
/// # Returns
/// * `Result<Value>` - JSON request payload for Anthropic API
#[cfg(test)]
fn create_anthropic_request(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
) -> Result<Value> {
    create_anthropic_request_with_options(model_config, system, messages, tools, false)
}

fn create_anthropic_request_with_options(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
    strip_thinking_history: bool,
) -> Result<Value> {
    let options = AnthropicFormatOptions {
        prefix_mismatch_behavior: supports_thinking_block_binding(&model_config.model_name)
            .then_some(PrefixMismatchBehavior::DropBlock),
        strip_thinking_history,
        ..AnthropicFormatOptions::default()
    };
    let mut request =
        anthropic::create_request("anthropic", model_config, system, messages, tools, options)?;

    let obj = request
        .as_object_mut()
        .ok_or_else(|| ModelError::InvalidRequest("Request is not a JSON object".to_string()))?;

    // Note: We don't need to specify the model in the request body
    // The model is determined by the endpoint URL in GCP Vertex AI
    obj.remove("model");
    obj.insert(
        "anthropic_version".to_string(),
        Value::String("vertex-2023-10-16".to_string()),
    );

    Ok(request)
}

/// Creates a Gemini-specific Vertex AI request payload.
///
/// # Arguments
/// * `model_config` - Configuration for the model
/// * `system` - System prompt
/// * `messages` - Array of messages
/// * `tools` - Array of available tools
///
/// # Returns
/// * `Result<Value>` - JSON request payload for Google API
fn create_google_request(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
) -> Result<Value> {
    google::create_request(model_config, system, messages, tools)
}

/// Creates a provider-specific request payload and context.
///
/// # Arguments
/// * `model_config` - Configuration for the model
/// * `system` - System prompt
/// * `messages` - Array of messages
/// * `tools` - Array of available tools
///
/// # Returns
/// * `Result<(Value, RequestContext)>` - Tuple of request payload and context
pub fn create_request(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
) -> Result<(Value, RequestContext)> {
    create_request_with_strip_thinking(model_config, system, messages, tools, false)
}

pub fn create_request_with_strip_thinking(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
    strip_thinking_history: bool,
) -> Result<(Value, RequestContext)> {
    let context = RequestContext::new(&model_config.model_name)?;

    let request = match &context.model {
        GcpVertexAIModel::Claude(_) => create_anthropic_request_with_options(
            model_config,
            system,
            messages,
            tools,
            strip_thinking_history,
        )?,
        GcpVertexAIModel::Gemini(_) => {
            create_google_request(model_config, system, messages, tools)?
        }
        GcpVertexAIModel::MaaS(_, _) => {
            // TODO: Branch on publisher for format selection once we know which
            // MaaS providers use which formats (e.g., OpenAI vs Google format)
            // For now, default to Google format since most use generateContent endpoint
            create_google_request(model_config, system, messages, tools)?
        }
    };

    Ok((request, context))
}

/// Converts a provider response to a Message.
///
/// # Arguments
/// * `response` - The raw response from the provider
/// * `request_context` - Context information about the request
///
/// # Returns
/// * `Result<Message>` - Converted message
pub fn response_to_message(response: Value, request_context: RequestContext) -> Result<Message> {
    match request_context.provider() {
        ModelProvider::Anthropic => anthropic::response_to_message(&response),
        ModelProvider::Google => google::response_to_message(response),
        ModelProvider::MaaS(_) => google::response_to_message(response),
    }
}

/// Extracts token usage information from the response data.
///
/// # Arguments
/// * `data` - The response data containing usage information
/// * `request_context` - Context information about the request
///
/// # Returns
/// * `Result<Usage>` - Usage statistics
pub fn get_usage(data: &Value, request_context: &RequestContext) -> Result<Usage> {
    match request_context.provider() {
        ModelProvider::Anthropic => anthropic::get_usage(data),
        ModelProvider::Google => google::get_usage(data),
        ModelProvider::MaaS(_) => google::get_usage(data),
    }
}

pub fn response_to_streaming_message<S>(
    stream: S,
    request_context: &RequestContext,
) -> StreamingMessageStream
where
    S: futures::Stream<Item = anyhow::Result<String>> + Unpin + Send + 'static,
{
    match request_context.provider() {
        ModelProvider::Anthropic => Box::pin(anthropic::response_to_streaming_message(stream)),
        ModelProvider::Google | ModelProvider::MaaS(_) => {
            Box::pin(google::response_to_streaming_message(stream))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn test_model_parsing() -> Result<()> {
        let claude = GcpVertexAIModel::try_from("claude-sonnet-4@20250514")?;
        assert!(matches!(claude, GcpVertexAIModel::Claude(_)));
        assert_eq!(claude.to_string(), "claude-sonnet-4@20250514");

        let gemini = GcpVertexAIModel::try_from("gemini-2.5-flash")?;
        assert!(matches!(gemini, GcpVertexAIModel::Gemini(_)));
        assert_eq!(gemini.to_string(), "gemini-2.5-flash");

        let maas = GcpVertexAIModel::try_from("qwen-maas")?;
        assert!(matches!(maas, GcpVertexAIModel::MaaS(_, _)));

        assert!(GcpVertexAIModel::try_from("unsupported-model").is_err());
        Ok(())
    }

    #[test]
    fn test_default_locations() -> Result<()> {
        let claude_model = GcpVertexAIModel::try_from("claude-sonnet-4@20250514")?;
        assert_eq!(claude_model.known_location(), GcpLocation::Ohio);

        let gemini_model = GcpVertexAIModel::try_from("gemini-2.5-flash")?;
        assert_eq!(gemini_model.known_location(), GcpLocation::Iowa);

        let gemini_3_model = GcpVertexAIModel::try_from("gemini-3.1-flash-lite")?;
        assert_eq!(gemini_3_model.known_location(), GcpLocation::Global);

        Ok(())
    }

    #[test]
    fn test_gemini_known_location_inverted_legacy_and_named_models() -> Result<()> {
        for model in [
            "gemini-1.5-pro",
            "gemini-2.0-flash",
            "gemini-2.5-flash",
            "gemini-embedding-001",
        ] {
            let m = GcpVertexAIModel::try_from(model)?;
            assert_eq!(
                m.known_location(),
                GcpLocation::Iowa,
                "expected {model} to map to Iowa"
            );
        }

        for model in [
            "gemini-3.1-flash-lite",
            "gemini-4-neon",
            "gemini-helium",
            "gemini-lithium",
        ] {
            let m = GcpVertexAIModel::try_from(model)?;
            assert_eq!(
                m.known_location(),
                GcpLocation::Global,
                "expected {model} to map to Global"
            );
        }

        let claude = GcpVertexAIModel::try_from("claude-sonnet-4@20250514")?;
        assert_eq!(claude.known_location(), GcpLocation::Ohio);

        let maas = GcpVertexAIModel::try_from("qwen-maas")?;
        assert_eq!(maas.known_location(), GcpLocation::Iowa);

        Ok(())
    }

    #[test]
    fn claude_adaptive_thinking_requests_summarized_display() -> Result<()> {
        let mut config = ModelConfig::new("claude-opus-5-5");
        config.reasoning = Some(true);
        config.request_params = Some(std::collections::HashMap::from([(
            "thinking_effort".to_string(),
            serde_json::json!("high"),
        )]));
        let messages = vec![Message::user().with_text("Hello")];

        let request = create_anthropic_request(&config, "system", &messages, &[])?;

        assert_eq!(
            request["thinking"],
            serde_json::json!({
                "type": "adaptive",
                "display": "summarized",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"}
            })
        );
        assert_eq!(request["output_config"]["effort"], "high");
        Ok(())
    }

    #[test]
    fn claude_5_6_sets_block_binding_and_older_claude_omits_it() -> Result<()> {
        let messages = vec![Message::user().with_text("Hello")];

        for model in [
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-fable-5-2",
            "claude-haiku-5-5",
            "claude-fable-5-1",
            "claude-mythos-5-1",
            "claude-mythos-5-2",
            "claude-opus-6",
            "publishers/anthropic/models/claude-opus-5-6@20261201",
            "CLAUDE-SONNET-5.6",
        ] {
            assert!(
                supports_thinking_block_binding(model),
                "expected {model} to support thinking block binding"
            );
        }

        for model in [
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-fable-5",
            "claude-opus-5@20260101",
            "claude-opus-5-20260101",
            "claude-future-version",
            "gemini-3.8-flash",
        ] {
            assert!(
                !supports_thinking_block_binding(model),
                "expected {model} not to support thinking block binding"
            );
        }

        for model in [
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-fable-5-2",
            "claude-haiku-5-5",
        ] {
            let mut config = ModelConfig::new(model);
            config.reasoning = Some(true);
            config.request_params = Some(std::collections::HashMap::from([(
                "thinking_effort".to_string(),
                serde_json::json!("high"),
            )]));
            let request = create_anthropic_request(&config, "system", &messages, &[])?;
            assert_eq!(
                request.pointer("/thinking/block_binding/prefix_mismatch_behavior"),
                Some(&serde_json::json!("drop_block")),
                "expected drop_block for {model}, got {}",
                request["thinking"]
            );
        }

        for model in [
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
        ] {
            let mut config = ModelConfig::new(model);
            config.reasoning = Some(true);
            config.request_params = Some(std::collections::HashMap::from([(
                "thinking_effort".to_string(),
                serde_json::json!("high"),
            )]));
            let request = create_anthropic_request(&config, "system", &messages, &[])?;
            assert!(
                request.pointer("/thinking/block_binding").is_none(),
                "expected block_binding omitted for {model}, got {}",
                request["thinking"]
            );
        }

        let mut off_config = ModelConfig::new("claude-opus-5-6");
        off_config.reasoning = Some(true);
        off_config.request_params = Some(std::collections::HashMap::from([(
            "prefix_mismatch_behavior".to_string(),
            serde_json::json!("off"),
        )]));
        let off_request = create_anthropic_request(&off_config, "system", &messages, &[])?;
        assert!(off_request.pointer("/thinking/block_binding").is_none());

        let mut error_config = ModelConfig::new("claude-opus-5-6");
        error_config.reasoning = Some(true);
        error_config.request_params = Some(std::collections::HashMap::from([(
            "prefix_mismatch_behavior".to_string(),
            serde_json::json!("error"),
        )]));
        let error_request = create_anthropic_request(&error_config, "system", &messages, &[])?;
        assert_eq!(
            error_request.pointer("/thinking/block_binding/prefix_mismatch_behavior"),
            Some(&serde_json::json!("error"))
        );

        Ok(())
    }

    #[test]
    fn claude_rewrite_strips_thinking_history_when_requested() -> Result<()> {
        use crate::conversation::message::MessageContent;
        use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock};

        let mut config = ModelConfig::new("claude-opus-5-6");
        config.reasoning = Some(true);

        let tool_a = Tool::new(
            "read_file",
            "Read a file",
            rmcp::object!({"type": "object", "properties": {"path": {"type": "string"}}}),
        );
        let tool_b = Tool::new(
            "mcp_enabled_tool",
            "Added mid-session",
            rmcp::object!({"type": "object", "properties": {}}),
        );

        let messages = vec![
            Message::user().with_text("Check Cargo.toml"),
            Message::assistant()
                .with_content(MessageContent::thinking(
                    "inspect file first",
                    "sig-bound-1",
                ))
                .with_text("Let me read it.")
                .with_tool_request(
                    "call_1",
                    Ok(CallToolRequestParams::new("read_file")
                        .with_arguments(rmcp::object!({"path": "Cargo.toml"}))),
                ),
            Message::user().with_tool_response(
                "call_1",
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    "[package]",
                )])),
            ),
            Message::user().with_text("Now use the new tool"),
        ];

        let (normal, _) = create_request_with_strip_thinking(
            &config,
            "system",
            &messages,
            &[tool_a.clone(), tool_b.clone()],
            false,
        )?;
        let normal_assistant_types: Vec<&str> = normal["messages"][1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|b| b.get("type").and_then(Value::as_str))
            .collect();
        assert!(normal_assistant_types.contains(&"thinking"));

        let (stripped, _) = create_request_with_strip_thinking(
            &config,
            "system",
            &messages,
            &[tool_a, tool_b],
            true,
        )?;
        assert_eq!(
            stripped["thinking"],
            serde_json::json!({
                "type": "adaptive",
                "display": "summarized",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"}
            })
        );
        let assistant_blocks = stripped["messages"][1]["content"].as_array().unwrap();
        let assistant_types: Vec<&str> = assistant_blocks
            .iter()
            .filter_map(|b| b.get("type").and_then(Value::as_str))
            .collect();
        assert_eq!(assistant_types, vec!["text", "tool_use"]);
        assert_eq!(assistant_blocks[0]["text"], "Let me read it.");
        assert_eq!(assistant_blocks[1]["id"], "call_1");
        assert_eq!(assistant_blocks[1]["name"], "read_file");

        let tool_result_blocks = stripped["messages"][2]["content"].as_array().unwrap();
        assert_eq!(tool_result_blocks[0]["type"], "tool_result");
        assert_eq!(tool_result_blocks[0]["tool_use_id"], "call_1");
        Ok(())
    }

    #[test]
    fn test_unknown_model_parsing() -> Result<()> {
        let model = GcpVertexAIModel::try_from("claude-future-version")?;
        assert!(matches!(model, GcpVertexAIModel::Claude(_)));
        assert_eq!(model.to_string(), "claude-future-version");

        let model = GcpVertexAIModel::try_from("gemini-4.0-ultra")?;
        assert!(matches!(model, GcpVertexAIModel::Gemini(_)));
        assert_eq!(model.to_string(), "gemini-4.0-ultra");

        Ok(())
    }
}
