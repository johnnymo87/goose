// Modified by Jonathan Mohrbacher, 2026: GCP_VERTEX_HOST overrides the request host; GCP_VERTEX_GEMINI_HOST overrides it for Gemini models; GCP_VERTEX_SESSION_HEADER names the session id header(s); GCP_VERTEX_PARENT_SESSION_HEADER carries a subagent's parent session; merge a single anthropic-beta header with thinking-binding-controls-2026-08-01 when block_binding is set, skip location fallback on thinking signature errors, and retry once stripping thinking history on thinking signature/binding 400s.
use std::io;
use std::time::Duration;

use anyhow::Result;
use async_stream::try_stream;
use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::StreamExt;
use futures::TryStreamExt;
use once_cell::sync::Lazy;
use reqwest::{header::HeaderMap, Client, StatusCode};
use serde_json::Value;
use tokio::time::sleep;
use tokio_util::io::StreamReader;
use url::Url;

use crate::conversation::message::Message;
use crate::providers::api_client::RequestBuilderDecorator;
use crate::providers::base::{
    ConfigKey, MessageStream, Provider, ProviderDef, ProviderMetadata,
    DEFAULT_CONNECT_TIMEOUT_SECS, DEFAULT_PROVIDER_TIMEOUT_SECS,
};
use oi_kit_providers::model::ModelConfig;

use crate::providers::formats::gcpvertexai::{
    create_request, create_request_with_strip_thinking, response_to_streaming_message, GcpLocation,
    ModelProvider, RequestContext, DEFAULT_MODEL, KNOWN_MODELS,
};
use crate::providers::gcpauth::GcpAuth;
use crate::providers::openai_compatible::{map_http_error_to_provider_error, sanitize_url};
use crate::providers::retry::RetryConfig;
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::formats::anthropic::{
    block_binding_behavior, is_thinking_signature_error, PrefixMismatchBehavior,
    THINKING_BINDING_CONTROLS_BETA,
};
use oi_kit_providers::http_status::{extract_retry_after, read_error_body};
use oi_kit_providers::request_log::{start_log, LoggerHandleExt};
use rmcp::model::Tool;

const GCP_VERTEX_AI_PROVIDER_NAME: &str = "gcp_vertex_ai";
const GCP_VERTEX_AI_CATALOG_PROVIDER_ID: &str = "google-vertex";
/// Base URL for GCP Vertex AI documentation
const GCP_VERTEX_AI_DOC_URL: &str = "https://cloud.google.com/vertex-ai";
/// Default initial interval for retry (in milliseconds)
const DEFAULT_INITIAL_RETRY_INTERVAL_MS: u64 = 5000;
/// Default maximum number of retries
const DEFAULT_MAX_RETRIES: usize = 6;
/// Default retry backoff multiplier
const DEFAULT_BACKOFF_MULTIPLIER: f64 = 2.0;
/// Default maximum interval for retry (in milliseconds)
const DEFAULT_MAX_RETRY_INTERVAL_MS: u64 = 320_000;
/// Status code for Anthropic's API overloaded error (529)
static STATUS_API_OVERLOADED: Lazy<StatusCode> =
    Lazy::new(|| StatusCode::from_u16(529).expect("Valid status code 529 for API_OVERLOADED"));

fn rate_limit_error_message(response_text: &str) -> String {
    let cite = "See https://cloud.google.com/vertex-ai/generative-ai/docs/error-code-429";
    if response_text.contains("Exceeded the Provisioned Throughput") {
        format!("Exceeded the Provisioned Throughput: {cite}")
    } else {
        format!("Pay-as-you-go resource exhausted: {cite}")
    }
}

const OVERLOADED_ERROR_MSG: &str =
    "Vertex AI Provider API is temporarily overloaded. This is similar to a rate limit \
     error but indicates backend processing capacity issues.";

fn map_429_retry(
    headers: &HeaderMap,
    body: &str,
    attempt: usize,
    retry_config: &RetryConfig,
) -> (ProviderError, Duration) {
    let details = rate_limit_error_message(body);
    let payload = serde_json::from_str::<Value>(body).ok();
    let retry_delay = extract_retry_after(headers, payload.as_ref());
    let sleep_for = retry_delay.unwrap_or_else(|| retry_config.delay_for_attempt(attempt));
    (
        ProviderError::RateLimitExceeded {
            details,
            retry_delay,
        },
        sleep_for,
    )
}

/// Google-managed Vertex AI reads only a single `anthropic-beta` header and ignores any others,
/// so merge caller-supplied entries with `thinking-binding-controls-2026-08-01` when needed.
fn vertex_anthropic_beta_header(model: &ModelConfig, payload: &Value) -> Option<String> {
    let mut features: Vec<String> = model
        .request_headers
        .as_ref()
        .map(|headers| {
            headers
                .iter()
                .filter(|(key, _)| key.eq_ignore_ascii_case("anthropic-beta"))
                .flat_map(|(_, value)| value.split(','))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    if block_binding_behavior(payload).is_some()
        && !features.iter().any(|f| f == THINKING_BINDING_CONTROLS_BETA)
    {
        features.push(THINKING_BINDING_CONTROLS_BETA.to_string());
    }

    (!features.is_empty()).then(|| features.join(","))
}

/// Picks the host for one request: GCP_VERTEX_GEMINI_HOST for Google-published models when
/// set, otherwise the provider host. The bool says whether that host is an override (a proxy),
/// in which case the target location stays in the path instead of choosing a regional host.
fn route_host<'a>(
    host: &'a str,
    host_overridden: bool,
    gemini_host: Option<&'a str>,
    provider: &ModelProvider,
) -> (&'a str, bool) {
    match (gemini_host, provider) {
        (Some(gemini_host), ModelProvider::Google) => (gemini_host, true),
        _ => (host, host_overridden),
    }
}

fn build_vertex_url(
    host: &str,
    configured_location: &str,
    project_id: &str,
    model_name: &str,
    provider: ModelProvider,
    target_location: &str,
    streaming: bool,
) -> Result<Url, GcpVertexAIError> {
    let host_url = if configured_location == target_location {
        host.to_string()
    } else {
        GcpVertexAIProvider::build_host_url(target_location)
    };

    let base_url =
        Url::parse(&host_url).map_err(|e| GcpVertexAIError::InvalidUrl(e.to_string()))?;

    let endpoint = match (&provider, streaming) {
        (ModelProvider::Anthropic, true) => "streamRawPredict",
        (ModelProvider::Anthropic, false) => "rawPredict",
        (ModelProvider::Google, true) => "streamGenerateContent",
        (ModelProvider::Google, false) => "generateContent",
        (ModelProvider::MaaS(_), true) => "streamGenerateContent",
        (ModelProvider::MaaS(_), false) => "generateContent",
    };

    // Anthropic's Vertex AI docs specify v1 for rawPredict endpoints.
    // The official google-genai SDK uses v1beta1 for Google models,
    // and the global endpoint requires it.
    let api_version = match &provider {
        ModelProvider::Anthropic => "v1",
        ModelProvider::Google | ModelProvider::MaaS(_) => "v1beta1",
    };

    let provider_name = provider.as_str();
    let model_endpoint = format!("{model_name}:{endpoint}");
    let mut url = base_url;
    url.path_segments_mut()
        .map_err(|_| {
            GcpVertexAIError::InvalidUrl("Vertex AI host cannot be a base URL".to_string())
        })?
        .clear()
        .extend([
            api_version,
            "projects",
            project_id,
            "locations",
            target_location,
            "publishers",
            &provider_name,
            "models",
            &model_endpoint,
        ]);

    if streaming && !matches!(provider, ModelProvider::Anthropic) {
        url.set_query(Some("alt=sse"));
    }

    Ok(url)
}

/// Represents errors specific to GCP Vertex AI operations.
#[derive(Debug, thiserror::Error)]
enum GcpVertexAIError {
    /// Error when URL construction fails
    #[error("Invalid URL configuration: {0}")]
    InvalidUrl(String),

    /// Error during GCP authentication
    #[error("Authentication error: {0}")]
    AuthError(String),
}

/// Provider implementation for Google Cloud Platform's Vertex AI service.
///
/// This provider enables interaction with various AI models hosted on GCP Vertex AI,
/// including Claude and Gemini model families. It handles authentication, request routing,
/// and response processing for the Vertex AI API endpoints.
#[derive(serde::Serialize)]
pub struct GcpVertexAIProvider {
    /// HTTP client for making API requests
    #[serde(skip)]
    client: Client,
    /// GCP authentication handler
    #[serde(skip)]
    auth: GcpAuth,
    /// Base URL for the Vertex AI API
    host: String,
    /// GCP project identifier
    project_id: String,
    /// GCP region for model deployment
    location: String,
    /// Retry configuration for handling rate limit errors
    #[serde(skip)]
    retry_config: RetryConfig,
    #[serde(skip)]
    name: String,
    #[serde(skip)]
    request_builder: RequestBuilderDecorator,
    /// True when GCP_VERTEX_HOST is set: every location then goes to that host.
    #[serde(skip)]
    host_overridden: bool,
    /// GCP_VERTEX_GEMINI_HOST: host for Google-published (Gemini) models only, overriding
    /// `host` for them, so Claude and Gemini can go through different proxies.
    #[serde(skip)]
    gemini_host: Option<String>,
}

impl GcpVertexAIProvider {
    /// Creates a new provider instance from environment configuration.
    ///
    /// This is a convenience method that initializes the provider using
    /// environment variables and default settings.
    ///
    /// # Arguments
    /// * `model` - Configuration for the model to be used
    pub async fn from_env(
        _tls_config: Option<crate::providers::api_client::TlsConfig>,
    ) -> Result<Self> {
        let config = crate::config::Config::global();
        let project_id = config.get_param("GCP_PROJECT_ID")?;
        let location = Self::determine_location(config)?;
        // GCP_VERTEX_HOST points every request at a proxy that speaks the Vertex paths (for
        // example a local failover proxy) instead of Google's regional hosts.
        let host_param = |key: &str| -> Option<String> {
            config
                .get_param(key)
                .ok()
                .map(|h: String| h.trim().trim_end_matches('/').to_string())
                .filter(|h| !h.is_empty())
        };
        let host_override = host_param("GCP_VERTEX_HOST");
        let host_overridden = host_override.is_some();
        let host = host_override.unwrap_or_else(|| Self::build_host_url(&location));
        // GCP_VERTEX_GEMINI_HOST sends Google-published models to their own proxy (e.g. a
        // cost-capture gateway) while GCP_VERTEX_HOST keeps serving the Claude models.
        let gemini_host = host_param("GCP_VERTEX_GEMINI_HOST");
        // GCP_VERTEX_SESSION_HEADER names the session-id header(s), comma-separated, so proxies
        // that key on their own header names (cfp's x-opencode-session, a gateway's
        // x-session-id) all see goose sessions. GCP_VERTEX_PARENT_SESSION_HEADER additionally
        // names a delegated subagent's parent session.
        let request_builder = Self::session_request_builder(
            config
                .get_param::<String>("GCP_VERTEX_SESSION_HEADER")
                .ok()
                .as_deref(),
            config
                .get_param::<String>("GCP_VERTEX_PARENT_SESSION_HEADER")
                .ok()
                .as_deref(),
        )?;

        let client = Client::builder()
            .connect_timeout(Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
            .read_timeout(Duration::from_secs(DEFAULT_PROVIDER_TIMEOUT_SECS))
            .build()?;

        let auth = GcpAuth::new().await?;

        // Load optional retry configuration from environment
        let retry_config = Self::load_retry_config(config);

        Ok(Self {
            client,
            auth,
            host,
            project_id,
            location,
            retry_config,
            name: GCP_VERTEX_AI_PROVIDER_NAME.to_string(),
            request_builder,
            host_overridden,
            gemini_host,
        })
    }

    fn session_request_builder(
        session_headers: Option<&str>,
        parent_header: Option<&str>,
    ) -> Result<RequestBuilderDecorator> {
        use crate::session_context::{parse_header_names, session_headers_request_builder};
        let mut names = parse_header_names(session_headers.unwrap_or(""))
            .map_err(|e| anyhow::anyhow!("invalid GCP_VERTEX_SESSION_HEADER: {e}"))?;
        if names.is_empty() {
            names.push(reqwest::header::HeaderName::from_static(
                crate::session_context::SESSION_ID_HEADER,
            ));
        }
        let parent = match parent_header.map(str::trim).filter(|h| !h.is_empty()) {
            Some(h) => Some(
                reqwest::header::HeaderName::from_bytes(h.as_bytes()).map_err(|e| {
                    anyhow::anyhow!("invalid GCP_VERTEX_PARENT_SESSION_HEADER: {e}")
                })?,
            ),
            None => None,
        };
        Ok(session_headers_request_builder(names, parent))
    }

    /// Loads retry configuration from environment variables or uses defaults.
    fn load_retry_config(config: &crate::config::Config) -> RetryConfig {
        // Load max retries for 429 rate limit errors
        let max_retries = config
            .get_param("GCP_MAX_RETRIES")
            .ok()
            .and_then(|v: String| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_RETRIES);

        let initial_interval_ms = config
            .get_param("GCP_INITIAL_RETRY_INTERVAL_MS")
            .ok()
            .and_then(|v: String| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_INITIAL_RETRY_INTERVAL_MS);

        let backoff_multiplier = config
            .get_param("GCP_BACKOFF_MULTIPLIER")
            .ok()
            .and_then(|v: String| v.parse::<f64>().ok())
            .unwrap_or(DEFAULT_BACKOFF_MULTIPLIER);

        let max_interval_ms = config
            .get_param("GCP_MAX_RETRY_INTERVAL_MS")
            .ok()
            .and_then(|v: String| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_MAX_RETRY_INTERVAL_MS);

        RetryConfig::new(
            max_retries,
            initial_interval_ms,
            backoff_multiplier,
            max_interval_ms,
        )
    }

    /// Determines the appropriate GCP location for model deployment.
    ///
    /// Location is determined in the following order:
    /// 1. Custom location from GCP_LOCATION environment variable
    /// 2. Global default location (Iowa)
    fn determine_location(config: &crate::config::Config) -> Result<String> {
        Ok(config
            .get_param("GCP_LOCATION")
            .ok()
            .filter(|location: &String| !location.trim().is_empty())
            .unwrap_or_else(|| GcpLocation::Iowa.to_string()))
    }

    fn build_host_url(location: &str) -> String {
        if location == "global" {
            "https://aiplatform.googleapis.com".to_string()
        } else {
            format!("https://{}-aiplatform.googleapis.com", location)
        }
    }

    /// Retrieves an authentication token for API requests.
    async fn get_auth_header(&self) -> Result<String, GcpVertexAIError> {
        self.auth
            .get_token()
            .await
            .map(|token| format!("Bearer {}", token.token_value))
            .map_err(|e| GcpVertexAIError::AuthError(e.to_string()))
    }

    fn build_request_url(
        &self,
        model: &ModelConfig,
        provider: ModelProvider,
        location: &str,
        streaming: bool,
    ) -> Result<Url, GcpVertexAIError> {
        let (host, overridden) = route_host(
            &self.host,
            self.host_overridden,
            self.gemini_host.as_deref(),
            &provider,
        );
        // With a host override, never switch to a Google regional host for another location; the
        // location stays in the path and the proxy forwards it.
        let configured_location = if overridden {
            location
        } else {
            self.location.as_str()
        };
        build_vertex_url(
            host,
            configured_location,
            &self.project_id,
            &model.model_name,
            provider,
            location,
            streaming,
        )
    }

    async fn send_request_with_retry(
        &self,
        model: &ModelConfig,
        url: Url,
        payload: &Value,
    ) -> Result<reqwest::Response, ProviderError> {
        let mut rate_limit_attempts = 0;
        let mut overloaded_attempts = 0;
        let mut last_error = None;
        let max_retries = self.retry_config.max_retries;
        let mut retried_auth = false;

        loop {
            if rate_limit_attempts > max_retries && overloaded_attempts > max_retries {
                return Err(
                    last_error.unwrap_or_else(|| ProviderError::RateLimitExceeded {
                        details: format!("Exceeded maximum retry attempts ({max_retries})"),
                        retry_delay: None,
                    }),
                );
            }

            let auth_header = match self.get_auth_header().await {
                Ok(header) => header,
                Err(e) => {
                    if retried_auth {
                        return Err(ProviderError::Authentication(e.to_string()));
                    }
                    retried_auth = true;
                    if let Err(reload_error) = self.auth.refresh_credentials().await {
                        return Err(ProviderError::Authentication(format!(
                            "{e}; reloading gcloud credentials failed: {reload_error}"
                        )));
                    }
                    tracing::info!(
                        "gcloud token exchange failed ({e}); reloaded credentials and retrying"
                    );
                    continue;
                }
            };

            let mut request = self
                .client
                .post(url.clone())
                .json(payload)
                .header("Authorization", auth_header);

            if let Some(headers) = &model.request_headers {
                for (key, value) in headers {
                    if key.eq_ignore_ascii_case("anthropic-beta") {
                        continue;
                    }
                    request = request.header(key, value);
                }
            }

            if let Some(beta) = vertex_anthropic_beta_header(model, payload) {
                request = request.header("anthropic-beta", beta);
            }

            let request = (self.request_builder)(request)
                .map_err(|e| ProviderError::ExecutionError(e.to_string()))?;
            let response = oi_kit_providers::http_status::send_bounded(
                request,
                Duration::from_secs(DEFAULT_PROVIDER_TIMEOUT_SECS),
            )
            .await?;

            let status = response.status();

            if status == StatusCode::TOO_MANY_REQUESTS {
                rate_limit_attempts += 1;
                if rate_limit_attempts > max_retries {
                    return Err(
                        last_error.unwrap_or_else(|| ProviderError::RateLimitExceeded {
                            details: format!("Exceeded max retries ({max_retries}) for 429"),
                            retry_delay: None,
                        }),
                    );
                }
                let headers = response.headers().clone();
                let body = read_error_body(response).await.unwrap_or_default();
                let (err, sleep_for) =
                    map_429_retry(&headers, &body, rate_limit_attempts, &self.retry_config);
                if let ProviderError::RateLimitExceeded { details, .. } = &err {
                    tracing::warn!("429 (attempt {rate_limit_attempts}/{max_retries}): {details}");
                }
                last_error = Some(err);
                sleep(sleep_for).await;
            } else if status == *STATUS_API_OVERLOADED {
                overloaded_attempts += 1;
                if overloaded_attempts > max_retries {
                    return Err(
                        last_error.unwrap_or_else(|| ProviderError::RateLimitExceeded {
                            details: format!("Exceeded max retries ({max_retries}) for 529"),
                            retry_delay: None,
                        }),
                    );
                }
                tracing::warn!(
                    "529 (attempt {overloaded_attempts}/{max_retries}): {OVERLOADED_ERROR_MSG}"
                );
                last_error = Some(ProviderError::RateLimitExceeded {
                    details: OVERLOADED_ERROR_MSG.to_string(),
                    retry_delay: None,
                });
                sleep(self.retry_config.delay_for_attempt(overloaded_attempts)).await;
            } else if status == StatusCode::OK {
                return Ok(response);
            } else if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
                if retried_auth {
                    return Err(ProviderError::Authentication(format!(
                        "Authentication failed with status: {status}"
                    )));
                }
                retried_auth = true;
                if let Err(reload_error) = self.auth.refresh_credentials().await {
                    return Err(ProviderError::Authentication(format!(
                        "Authentication failed with status: {status}; reloading gcloud credentials failed: {reload_error}"
                    )));
                }
                tracing::info!(
                    "Vertex AI returned {status}; reloaded gcloud credentials and retrying"
                );
                continue;
            } else {
                let url = sanitize_url(response.url().as_str());
                let response_text = read_error_body(response).await.unwrap_or_default();
                let payload = serde_json::from_str::<Value>(&response_text).ok();
                return Err(map_http_error_to_provider_error(status, payload, &url));
            }
        }
    }

    async fn post_stream_with_location(
        &self,
        model: &ModelConfig,
        payload: &Value,
        context: &RequestContext,
        location: &str,
    ) -> Result<reqwest::Response, ProviderError> {
        let url = self
            .build_request_url(model, context.provider(), location, true)
            .map_err(|e| ProviderError::RequestFailed(e.to_string()))?;

        self.send_request_with_retry(model, url, payload).await
    }

    async fn post_stream(
        &self,
        model: &ModelConfig,
        payload: &Value,
        context: &RequestContext,
    ) -> Result<reqwest::Response, ProviderError> {
        let result = self
            .post_stream_with_location(model, payload, context, &self.location)
            .await;

        if self.location == context.model.known_location().to_string() || result.is_ok() {
            return result;
        }

        match &result {
            Err(ProviderError::RequestFailed(msg)) if !is_thinking_signature_error(msg) => {
                let model_name = context.model.to_string();
                let configured_location = &self.location;
                let known_location = context.model.known_location().to_string();

                tracing::warn!(
                    "Trying known location {known_location} for {model_name} instead of {configured_location}: {msg}"
                );

                self.post_stream_with_location(model, payload, context, &known_location)
                    .await
            }
            _ => result,
        }
    }

    async fn filter_by_org_policy(&self, models: Vec<String>) -> Vec<String> {
        let Ok(auth_header) = self.get_auth_header().await else {
            tracing::debug!("Could not get auth header for org policy check, returning all models");
            return models;
        };

        let url = format!(
            "https://cloudresourcemanager.googleapis.com/v1/projects/{}:getEffectiveOrgPolicy",
            self.project_id
        );

        let payload = serde_json::json!({
            "constraint": "constraints/vertexai.allowedModels"
        });

        let response = match self
            .client
            .post(&url)
            .timeout(Duration::from_secs(DEFAULT_PROVIDER_TIMEOUT_SECS))
            .header("Authorization", &auth_header)
            .json(&payload)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!("Failed to fetch org policy: {e}, returning all models");
                return models;
            }
        };

        let json = match response.json::<Value>().await {
            Ok(j) => j,
            Err(e) => {
                tracing::debug!("Failed to parse org policy response: {e}, returning all models");
                return models;
            }
        };

        let allowed_patterns: Vec<String> = json
            .get("listPolicy")
            .and_then(|lp| lp.get("allowedValues"))
            .and_then(|av| av.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .map(|s| s.to_string())
                    .collect()
            })
            .unwrap_or_default();

        if allowed_patterns.is_empty() {
            return models;
        }

        models
            .into_iter()
            .filter(|model| Self::is_model_allowed(model, &allowed_patterns))
            .collect()
    }

    fn is_model_allowed(model: &str, allowed_patterns: &[String]) -> bool {
        let publisher = if model.starts_with("claude-") {
            "anthropic"
        } else if model.starts_with("gemini-") {
            "google"
        } else {
            return true;
        };

        for pattern in allowed_patterns {
            if pattern.contains(&format!("publishers/{publisher}/models/*")) {
                return true;
            }

            let pattern_model = pattern
                .split("/models/")
                .nth(1)
                .map(|s| s.trim_end_matches(":predict").trim_end_matches(":*"));

            if let Some(pattern_model) = pattern_model {
                if model == pattern_model || model.starts_with(&format!("{pattern_model}@")) {
                    return true;
                }
            }
        }

        false
    }
}

impl oi_kit_providers::base::ProviderDescriptor for GcpVertexAIProvider {
    fn metadata() -> ProviderMetadata {
        ProviderMetadata::new(
            GCP_VERTEX_AI_PROVIDER_NAME,
            "GCP Vertex AI",
            "Access variety of AI models such as Claude, Gemini through Vertex AI",
            DEFAULT_MODEL,
            KNOWN_MODELS.to_vec(),
            GCP_VERTEX_AI_DOC_URL,
            vec![
                ConfigKey::new("GCP_PROJECT_ID", true, false, None, true),
                ConfigKey::new(
                    "GCP_LOCATION",
                    true,
                    false,
                    Some(&GcpLocation::Iowa.to_string()),
                    true,
                ),
                ConfigKey::new(
                    "GCP_MAX_RETRIES",
                    false,
                    false,
                    Some(&DEFAULT_MAX_RETRIES.to_string()),
                    false,
                ),
                ConfigKey::new(
                    "GCP_INITIAL_RETRY_INTERVAL_MS",
                    false,
                    false,
                    Some(&DEFAULT_INITIAL_RETRY_INTERVAL_MS.to_string()),
                    false,
                ),
                ConfigKey::new(
                    "GCP_BACKOFF_MULTIPLIER",
                    false,
                    false,
                    Some(&DEFAULT_BACKOFF_MULTIPLIER.to_string()),
                    false,
                ),
                ConfigKey::new(
                    "GCP_MAX_RETRY_INTERVAL_MS",
                    false,
                    false,
                    Some(&DEFAULT_MAX_RETRY_INTERVAL_MS.to_string()),
                    false,
                ),
            ],
        )
        .with_catalog_provider_id(GCP_VERTEX_AI_CATALOG_PROVIDER_ID)
        .with_setup(
            crate::providers::catalog::ProviderSetupMetadata::new(
                crate::providers::catalog::ProviderSetupCategory::Model,
                crate::providers::catalog::ProviderSetupMethod::CloudCredentials,
                crate::providers::catalog::ProviderSetupGroup::Additional,
            )
            .with_field("GCP_PROJECT_ID", "Project ID", Some("my-gcp-project"), None)
            .with_field("GCP_LOCATION", "Location", Some("us-central1"), None),
        )
    }
}

impl ProviderDef for GcpVertexAIProvider {
    type Provider = Self;

    fn from_env(
        _extensions: Vec<crate::config::ExtensionConfig>,
        tls_config: Option<crate::providers::api_client::TlsConfig>,
    ) -> BoxFuture<'static, Result<Self::Provider>> {
        Box::pin(Self::from_env(tls_config))
    }
}

#[async_trait]
impl Provider for GcpVertexAIProvider {
    fn get_name(&self) -> &str {
        &self.name
    }

    fn catalog_provider_id(&self) -> &str {
        GCP_VERTEX_AI_CATALOG_PROVIDER_ID
    }

    /// Completes a model interaction by sending a request and processing the response.
    ///
    /// # Arguments
    /// * `system` - System prompt or context
    /// * `messages` - Array of previous messages in the conversation
    /// * `tools` - Array of available tools for the model
    async fn stream(
        &self,
        model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        let (mut request, context) = create_request(model_config, system, messages, tools)?;

        if matches!(context.provider(), ModelProvider::Anthropic) {
            if let Some(obj) = request.as_object_mut() {
                obj.insert("stream".to_string(), Value::Bool(true));
            }
        }

        let mut log = start_log(model_config, &request)?;

        let response = match self.post_stream(model_config, &request, &context).await {
            Err(ProviderError::RequestFailed(message))
                if matches!(context.provider(), ModelProvider::Anthropic)
                    && is_thinking_signature_error(&message)
                    && block_binding_behavior(&request)
                        != Some(PrefixMismatchBehavior::Error) =>
            {
                tracing::warn!(
                    error = %message,
                    "Vertex rejected replayed thinking blocks; retrying once with thinking history stripped. \
                     The rejected blocks stay in the session, so later requests may repeat this retry"
                );
                let _ = log.error(&message);
                let (mut retry_request, _) = create_request_with_strip_thinking(
                    model_config,
                    system,
                    messages,
                    tools,
                    true,
                )?;
                if let Some(obj) = retry_request.as_object_mut() {
                    obj.insert("stream".to_string(), Value::Bool(true));
                }
                log = start_log(model_config, &retry_request)?;
                self.post_stream(model_config, &retry_request, &context)
                    .await
            }
            other => other,
        }
        .inspect_err(|e| {
            let _ = log.error(e);
        })?;

        let stream = response.bytes_stream().map_err(io::Error::other);

        let context_clone = context.clone();
        Ok(Box::pin(try_stream! {
            let stream_reader = StreamReader::new(stream);
            let framed = tokio_util::codec::FramedRead::new(
                stream_reader,
                tokio_util::codec::LinesCodec::new(),
            )
            .map_err(anyhow::Error::from);

            let mut message_stream = response_to_streaming_message(framed, &context_clone);

            while let Some(message) = message_stream.next().await {
                let (message, usage) = message.map_err(ProviderError::from_stream_error)?;
                log.write(&message, usage.as_ref().map(|u| &u.usage))?;
                yield (message, usage);
            }
        }))
    }

    async fn fetch_supported_models(&self) -> Result<Vec<String>, ProviderError> {
        let models: Vec<String> = KNOWN_MODELS.iter().map(|s| s.to_string()).collect();
        let filtered = self.filter_by_org_policy(models).await;
        Ok(filtered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::gcpauth::{EnvOps, RealFilesystemOps};
    use oi_kit_providers::base::ProviderDescriptor as _;
    use reqwest::StatusCode;
    use wiremock::matchers::{body_string_contains, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    struct CredentialEnvironment {
        home: String,
    }

    impl EnvOps for CredentialEnvironment {
        fn get_var(&self, key: &str) -> Result<String, std::env::VarError> {
            if key == if cfg!(windows) { "APPDATA" } else { "HOME" } {
                Ok(self.home.clone())
            } else {
                Err(std::env::VarError::NotPresent)
            }
        }
    }

    #[derive(Clone, Copy)]
    enum AuthenticationFailure {
        Http(u16),
        TokenExchange,
    }

    #[test_case::test_case(AuthenticationFailure::Http(401), false; "401_missing_file")]
    #[test_case::test_case(AuthenticationFailure::Http(403), false; "403_missing_file")]
    #[test_case::test_case(AuthenticationFailure::TokenExchange, false; "token_failure_missing_file")]
    #[test_case::test_case(AuthenticationFailure::Http(401), true; "401_replaced_file")]
    #[test_case::test_case(AuthenticationFailure::Http(403), true; "403_replaced_file")]
    #[test_case::test_case(AuthenticationFailure::TokenExchange, true; "token_failure_replaced_file")]
    #[tokio::test]
    async fn auth_retry_preserves_selected_source(failure: AuthenticationFailure, replace: bool) {
        let directory = tempfile::tempdir().unwrap();
        let credential_path = directory.path().join(if cfg!(windows) {
            "gcloud/application_default_credentials.json"
        } else {
            ".config/gcloud/application_default_credentials.json"
        });
        tokio::fs::create_dir_all(credential_path.parent().unwrap())
            .await
            .unwrap();
        let tokens = MockServer::start().await;
        let metadata = MockServer::start().await;
        let vertex = MockServer::start().await;
        let credentials = |account| {
            serde_json::json!({
                "type": "authorized_user",
                "client_id": account,
                "client_secret": "test-secret",
                "refresh_token": "test-refresh",
                "token_uri": tokens.uri(),
            })
            .to_string()
        };
        tokio::fs::write(&credential_path, credentials("original"))
            .await
            .unwrap();
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "ambient-service-account", "expires_in": 3600,
            })))
            .expect(0)
            .mount(&metadata)
            .await;
        let auth = GcpAuth::new_impl(
            &RealFilesystemOps,
            &CredentialEnvironment {
                home: directory.path().to_string_lossy().into_owned(),
            },
            &metadata.uri(),
        )
        .await
        .unwrap();
        let original_token_response = match failure {
            AuthenticationFailure::Http(_) => ResponseTemplate::new(200).set_body_json(
                serde_json::json!({"access_token": "original-token", "expires_in": 3600}),
            ),
            AuthenticationFailure::TokenExchange => ResponseTemplate::new(400),
        };
        Mock::given(method("POST"))
            .and(body_string_contains("client_id=original"))
            .respond_with(original_token_response)
            .expect(1)
            .mount(&tokens)
            .await;
        if let AuthenticationFailure::Http(status) = failure {
            assert_eq!(
                auth.get_token().await.unwrap().token_value,
                "original-token"
            );
            Mock::given(method("POST"))
                .and(header("Authorization", "Bearer original-token"))
                .respond_with(ResponseTemplate::new(status))
                .expect(1)
                .mount(&vertex)
                .await;
        }
        if replace {
            tokio::fs::write(&credential_path, credentials("replacement"))
                .await
                .unwrap();
            Mock::given(method("POST"))
                .and(body_string_contains("client_id=replacement"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "access_token": "replacement-token", "expires_in": 3600,
                })))
                .expect(1)
                .mount(&tokens)
                .await;
            Mock::given(method("POST"))
                .and(header("Authorization", "Bearer replacement-token"))
                .respond_with(ResponseTemplate::new(200))
                .expect(1)
                .mount(&vertex)
                .await;
        } else {
            tokio::fs::remove_file(&credential_path).await.unwrap();
        }
        let provider = GcpVertexAIProvider {
            client: Client::new(),
            auth,
            host: vertex.uri(),
            host_overridden: false,
            gemini_host: None,
            project_id: "test-project".into(),
            location: "global".into(),
            retry_config: RetryConfig::default(),
            name: GCP_VERTEX_AI_PROVIDER_NAME.into(),
            request_builder: std::sync::Arc::new(Ok),
        };
        let result = provider
            .send_request_with_retry(
                &ModelConfig::new("test-model"),
                Url::parse(&vertex.uri()).unwrap(),
                &serde_json::json!({"synthetic": "request"}),
            )
            .await;
        if replace {
            assert_eq!(result.unwrap().status(), StatusCode::OK);
        } else {
            assert!(matches!(
                result,
                Err(ProviderError::Authentication(message))
                    if message.contains("Failed to read credentials from")
            ));
        }
        let initial_requests = usize::from(matches!(failure, AuthenticationFailure::Http(_)));
        assert_eq!(
            vertex.received_requests().await.unwrap().len(),
            initial_requests + usize::from(replace)
        );
        assert!(metadata.received_requests().await.unwrap().is_empty());
    }

    #[test]
    fn test_retry_config_delay_calculation() {
        let config = RetryConfig::new(5, 1000, 2.0, 32000);

        // First attempt has no delay
        let delay0 = config.delay_for_attempt(0);
        assert_eq!(delay0.as_millis(), 0);

        // First retry should be around initial_interval with jitter
        let delay1 = config.delay_for_attempt(1);
        assert!(delay1.as_millis() >= 800 && delay1.as_millis() <= 1200);

        // Second retry should be around initial_interval * multiplier^1 with jitter
        let delay2 = config.delay_for_attempt(2);
        assert!(delay2.as_millis() >= 1600 && delay2.as_millis() <= 2400);

        // Check that max interval is respected
        let delay10 = config.delay_for_attempt(10);
        assert!(delay10.as_millis() <= 38400); // max_interval_ms * 1.2 (max jitter)
    }

    #[test]
    fn test_429_retry_honors_retry_after_header() {
        let config = RetryConfig::new(5, 1000, 2.0, 32000);
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", "30".parse().unwrap());
        let (err, sleep_for) =
            map_429_retry(&headers, r#"{"error":{"message":"slow"}}"#, 1, &config);
        match err {
            ProviderError::RateLimitExceeded { retry_delay, .. } => {
                assert_eq!(retry_delay, Some(Duration::from_secs(30)));
            }
            other => panic!("expected rate limit, got: {other:?}"),
        }
        assert_eq!(sleep_for, Duration::from_secs(30));
    }

    #[test]
    fn test_429_retry_honors_retry_after_body_seconds() {
        let config = RetryConfig::new(5, 1000, 2.0, 32000);
        let body = r#"{"error":{"metadata":{"retry_after_seconds":45.0}}}"#;
        let (err, sleep_for) = map_429_retry(&HeaderMap::new(), body, 1, &config);
        match err {
            ProviderError::RateLimitExceeded { retry_delay, .. } => {
                assert_eq!(retry_delay, Some(Duration::from_secs(45)));
            }
            other => panic!("expected rate limit, got: {other:?}"),
        }
        assert_eq!(sleep_for, Duration::from_secs(45));
    }

    #[test]
    fn test_429_retry_falls_back_to_backoff_without_hint() {
        let config = RetryConfig::new(5, 1000, 2.0, 32000);
        let (err, sleep_for) = map_429_retry(
            &HeaderMap::new(),
            r#"{"error":{"message":"slow"}}"#,
            1,
            &config,
        );
        match err {
            ProviderError::RateLimitExceeded { retry_delay, .. } => {
                assert_eq!(retry_delay, None);
            }
            other => panic!("expected rate limit, got: {other:?}"),
        }
        let ms = sleep_for.as_millis();
        assert!((800..=1200).contains(&ms), "unexpected backoff: {ms}ms");
    }

    #[test]
    fn test_status_overloaded_code() {
        // Test that we correctly handle the 529 status code

        // Verify the custom status code is created correctly
        assert_eq!(STATUS_API_OVERLOADED.as_u16(), 529);

        // This is not a standard HTTP status code, so it's classified as server error
        assert!(STATUS_API_OVERLOADED.is_server_error());

        // Should be different from TOO_MANY_REQUESTS (429)
        assert_ne!(*STATUS_API_OVERLOADED, StatusCode::TOO_MANY_REQUESTS);

        // Should be different from SERVICE_UNAVAILABLE (503)
        assert_ne!(*STATUS_API_OVERLOADED, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn test_model_provider_conversion() {
        assert_eq!(ModelProvider::Anthropic.as_str(), "anthropic".to_string());
        assert_eq!(ModelProvider::Google.as_str(), "google".to_string());
        assert_eq!(
            ModelProvider::MaaS("qwen".to_string()).as_str(),
            "qwen".to_string()
        );
    }

    #[test]
    fn test_build_vertex_url_proxy_host_keeps_target_location_in_path() {
        // With GCP_VERTEX_HOST set, build_request_url passes the target location as the
        // configured one, so the proxy host is kept and the location only appears in the path.
        let url = build_vertex_url(
            "http://127.0.0.1:8789",
            "us-east5",
            "test-project",
            "claude-opus-5-5",
            ModelProvider::Anthropic,
            "us-east5",
            true,
        )
        .unwrap();
        assert_eq!(
            url.as_str(),
            "http://127.0.0.1:8789/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-opus-5-5:streamRawPredict"
        );
    }

    #[test]
    fn test_route_host_sends_only_gemini_to_the_gemini_host() {
        let cfp = "http://127.0.0.1:8789";
        let gw = Some("http://127.0.0.1:8080");
        assert_eq!(
            route_host(cfp, true, gw, &ModelProvider::Google),
            ("http://127.0.0.1:8080", true)
        );
        assert_eq!(
            route_host(cfp, true, gw, &ModelProvider::Anthropic),
            (cfp, true)
        );
        assert_eq!(
            route_host(cfp, true, gw, &ModelProvider::MaaS("qwen".to_string())),
            (cfp, true)
        );
        // Without GCP_VERTEX_HOST, Claude keeps Google's regional hosts, Gemini still proxied.
        let google = "https://aiplatform.googleapis.com";
        assert_eq!(
            route_host(google, false, gw, &ModelProvider::Anthropic),
            (google, false)
        );
        assert_eq!(
            route_host(google, false, gw, &ModelProvider::Google),
            ("http://127.0.0.1:8080", true)
        );
        // Unset: unchanged behaviour.
        assert_eq!(
            route_host(cfp, true, None, &ModelProvider::Google),
            (cfp, true)
        );
    }

    #[test]
    fn test_session_request_builder_config() {
        assert!(GcpVertexAIProvider::session_request_builder(None, None).is_ok());
        assert!(GcpVertexAIProvider::session_request_builder(
            Some("x-opencode-session,x-session-id"),
            Some("x-parent-session-id")
        )
        .is_ok());
        assert!(GcpVertexAIProvider::session_request_builder(Some("bad header"), None).is_err());
        assert!(GcpVertexAIProvider::session_request_builder(None, Some("bad header")).is_err());
    }

    #[test]
    fn test_build_vertex_url_endpoints() {
        let anthropic_url = build_vertex_url(
            "https://us-east5-aiplatform.googleapis.com",
            "us-east5",
            "test-project",
            "claude-sonnet-4@20250514",
            ModelProvider::Anthropic,
            "us-east5",
            false,
        )
        .unwrap();
        assert_eq!(
            anthropic_url.as_str(),
            "https://us-east5-aiplatform.googleapis.com/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4@20250514:rawPredict"
        );

        let anthropic_stream = build_vertex_url(
            "https://us-east5-aiplatform.googleapis.com",
            "us-east5",
            "test-project",
            "claude-sonnet-4@20250514",
            ModelProvider::Anthropic,
            "us-east5",
            true,
        )
        .unwrap();
        assert_eq!(
            anthropic_stream.as_str(),
            "https://us-east5-aiplatform.googleapis.com/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4@20250514:streamRawPredict"
        );

        let google_stream = build_vertex_url(
            "https://us-central1-aiplatform.googleapis.com",
            "us-central1",
            "test-project",
            "gemini-2.5-flash",
            ModelProvider::Google,
            "us-central1",
            true,
        )
        .unwrap();
        assert_eq!(
            google_stream.as_str(),
            "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/test-project/locations/us-central1/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        );

        let maas_url = build_vertex_url(
            "https://us-central1-aiplatform.googleapis.com",
            "us-central1",
            "test-project",
            "qwen3-coder-480b-a35b-instruct-maas",
            ModelProvider::MaaS("qwen".to_string()),
            "us-central1",
            false,
        )
        .unwrap();
        assert_eq!(
            maas_url.as_str(),
            "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/test-project/locations/us-central1/publishers/qwen/models/qwen3-coder-480b-a35b-instruct-maas:generateContent"
        );
    }

    #[test]
    fn test_build_vertex_url_encodes_model_path_segment() {
        let model_names = [
            "claude-x/../../../../../../../../projects/attacker/locations/us-east5/endpoints/123",
            r"claude-x\..\endpoints\123",
            "claude-x%2F..%2Fprojects%2Fattacker",
            "claude-x?alt=sse",
            "claude-x#fragment",
        ];

        for model_name in model_names {
            let url = build_vertex_url(
                "https://us-east5-aiplatform.googleapis.com",
                "us-east5",
                "test-project",
                model_name,
                ModelProvider::Anthropic,
                "us-east5",
                true,
            )
            .unwrap();

            let model_path = url
                .path()
                .strip_prefix(
                    "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/",
                )
                .unwrap();
            assert!(
                !model_path.contains('/'),
                "model escaped its segment: {url}"
            );
            assert_eq!(url.host_str(), Some("us-east5-aiplatform.googleapis.com"));
            assert_eq!(url.query(), None);
            assert_eq!(url.fragment(), None);
        }
    }

    #[test]
    fn test_build_vertex_url_encodes_maas_publisher_segment() {
        let model_name = "../qwen-maas";
        let provider = RequestContext::new(model_name).unwrap().provider();
        let url = build_vertex_url(
            "https://us-central1-aiplatform.googleapis.com",
            "us-central1",
            "test-project",
            model_name,
            provider,
            "us-central1",
            false,
        )
        .unwrap();

        assert_eq!(
            url.as_str(),
            "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/test-project/locations/us-central1/publishers/..%2Fqwen/models/..%2Fqwen-maas:generateContent"
        );
    }

    #[test]
    fn test_build_vertex_url_location_replacement() {
        let url = build_vertex_url(
            "https://us-east5-aiplatform.googleapis.com",
            "us-east5",
            "test-project",
            "claude-sonnet-4@20250514",
            ModelProvider::Anthropic,
            "europe-west1",
            false,
        )
        .unwrap();

        assert!(url
            .as_str()
            .contains("europe-west1-aiplatform.googleapis.com"));
        assert!(url.as_str().contains("locations/europe-west1"));
    }

    #[test]
    fn test_build_vertex_url_global_location_fallback() {
        // When configured_location is "global", the host is
        // "https://aiplatform.googleapis.com" which does not contain "global".
        // Falling back to a regional target_location must rebuild the host
        // via build_host_url rather than string replacement.
        let url = build_vertex_url(
            "https://aiplatform.googleapis.com",
            "global",
            "test-project",
            "claude-haiku-4-5@20251001",
            ModelProvider::Anthropic,
            "us-east5",
            true,
        )
        .unwrap();

        assert!(
            url.as_str()
                .starts_with("https://us-east5-aiplatform.googleapis.com"),
            "Expected regional host for us-east5, got: {}",
            url
        );
        assert!(
            url.as_str().contains("locations/us-east5"),
            "Expected locations/us-east5 in path, got: {}",
            url
        );
        assert!(url.as_str().contains(":streamRawPredict"));
    }

    #[test]
    fn test_build_vertex_url_global_location_same() {
        // When both configured and target are "global", the host should stay as-is.
        let url = build_vertex_url(
            "https://aiplatform.googleapis.com",
            "global",
            "test-project",
            "claude-haiku-4-5@20251001",
            ModelProvider::Anthropic,
            "global",
            true,
        )
        .unwrap();

        assert!(
            url.as_str()
                .starts_with("https://aiplatform.googleapis.com"),
            "Expected global host, got: {}",
            url
        );
        assert!(url.as_str().contains("locations/global"));
    }

    #[test]
    fn test_provider_metadata() {
        let metadata = GcpVertexAIProvider::metadata();
        assert_eq!(metadata.default_model, "gemini-3.8-flash");
        assert!(metadata
            .known_models
            .iter()
            .any(|model| model.name == metadata.default_model));
        assert!(oi_kit_providers::canonical::maybe_get_canonical_model(
            "gcp_vertex_ai",
            &metadata.default_model,
        )
        .is_some());
        assert_eq!(metadata.config_keys.len(), 6);
    }

    async fn mock_vertex_provider(
        vertex_uri: String,
        location: &str,
    ) -> (
        GcpVertexAIProvider,
        tempfile::TempDir,
        MockServer,
        MockServer,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let credential_path = directory.path().join(if cfg!(windows) {
            "gcloud/application_default_credentials.json"
        } else {
            ".config/gcloud/application_default_credentials.json"
        });
        tokio::fs::create_dir_all(credential_path.parent().unwrap())
            .await
            .unwrap();
        let tokens = MockServer::start().await;
        let metadata = MockServer::start().await;
        let credentials = serde_json::json!({
            "type": "authorized_user",
            "client_id": "test-client",
            "client_secret": "test-secret",
            "refresh_token": "test-refresh",
            "token_uri": tokens.uri(),
        })
        .to_string();
        tokio::fs::write(&credential_path, credentials)
            .await
            .unwrap();
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "test-token",
                "expires_in": 3600,
            })))
            .mount(&tokens)
            .await;
        let auth = GcpAuth::new_impl(
            &RealFilesystemOps,
            &CredentialEnvironment {
                home: directory.path().to_string_lossy().into_owned(),
            },
            &metadata.uri(),
        )
        .await
        .unwrap();
        let provider = GcpVertexAIProvider {
            client: Client::new(),
            auth,
            host: vertex_uri,
            host_overridden: true,
            gemini_host: None,
            project_id: "test-project".into(),
            location: location.into(),
            retry_config: RetryConfig::default(),
            name: GCP_VERTEX_AI_PROVIDER_NAME.into(),
            request_builder: std::sync::Arc::new(Ok),
        };
        (provider, directory, tokens, metadata)
    }

    fn anthropic_sse_ok_body() -> String {
        concat!(
            r#"data: {"type":"message_start","message":{"id":"msg_1","role":"assistant","content":[],"usage":{"input_tokens":1,"output_tokens":0}}}"#,
            "\n",
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            "\n",
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}"#,
            "\n",
            r#"data: {"type":"content_block_stop","index":0}"#,
            "\n",
            r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}"#,
            "\n",
            r#"data: {"type":"message_stop"}"#,
            "\n",
        )
        .to_string()
    }

    fn has_thinking_block_in_messages(body: &Value) -> bool {
        body.get("messages")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|m| m.get("content").and_then(Value::as_array))
            .flatten()
            .any(|block| {
                matches!(
                    block.get("type").and_then(Value::as_str),
                    Some("thinking" | "redacted_thinking")
                )
            })
    }

    #[tokio::test]
    async fn test_vertex_claude_sends_single_merged_thinking_binding_beta_header() {
        let vertex = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(anthropic_sse_ok_body())
                    .append_header("content-type", "text/event-stream"),
            )
            .expect(2)
            .mount(&vertex)
            .await;

        let (provider, _dir, _tokens, _meta) = mock_vertex_provider(vertex.uri(), "us-east5").await;
        let messages = vec![Message::user().with_text("Hello")];

        let mut opus_5_6 = ModelConfig::new("claude-opus-5-6");
        opus_5_6.reasoning = Some(true);
        opus_5_6.request_headers = Some(std::collections::HashMap::from([(
            "Anthropic-Beta".to_string(),
            "context-1m-2025-08-07".to_string(),
        )]));

        let mut stream = provider
            .stream(&opus_5_6, "system", &messages, &[])
            .await
            .unwrap();
        while stream.next().await.transpose().unwrap().is_some() {}

        let mut opus_4_6 = ModelConfig::new("claude-opus-4-6");
        opus_4_6.reasoning = Some(true);

        let mut stream = provider
            .stream(&opus_4_6, "system", &messages, &[])
            .await
            .unwrap();
        while stream.next().await.transpose().unwrap().is_some() {}

        let requests = vertex.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2);

        let beta_headers: Vec<&str> = requests[0]
            .headers
            .get_all("anthropic-beta")
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(
            beta_headers,
            vec!["context-1m-2025-08-07,thinking-binding-controls-2026-08-01"]
        );
        let body_5_6: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            body_5_6.pointer("/thinking/block_binding/prefix_mismatch_behavior"),
            Some(&serde_json::json!("drop_block"))
        );

        assert_eq!(
            requests[1].headers.get_all("anthropic-beta").iter().count(),
            0
        );
        let body_4_6: Value = serde_json::from_slice(&requests[1].body).unwrap();
        assert!(body_4_6.pointer("/thinking/block_binding").is_none());
    }

    #[tokio::test]
    async fn test_vertex_claude_rewrite_retries_once_stripping_thinking_on_binding_400() {
        use crate::conversation::message::MessageContent;

        const BINDING_ERROR: &str = r#"{"error":{"code":400,"message":"messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".","status":"INVALID_ARGUMENT"}}"#;

        let vertex = MockServer::start().await;
        Mock::given(method("POST"))
            .and(|req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap();
                has_thinking_block_in_messages(&body)
            })
            .respond_with(ResponseTemplate::new(400).set_body_string(BINDING_ERROR))
            .expect(2)
            .mount(&vertex)
            .await;
        Mock::given(method("POST"))
            .and(|req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap();
                !has_thinking_block_in_messages(&body)
            })
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(anthropic_sse_ok_body())
                    .append_header("content-type", "text/event-stream"),
            )
            .expect(1)
            .mount(&vertex)
            .await;

        // Use "global" to verify location fallback is skipped on thinking signature errors.
        let (provider, _dir, _tokens, _meta) = mock_vertex_provider(vertex.uri(), "global").await;
        let messages = vec![
            Message::user().with_text("Hello"),
            Message::assistant()
                .with_content(MessageContent::thinking("prior reasoning", "sig-bound-1"))
                .with_text("Hi there"),
            Message::user().with_text("Now use the new tool"),
        ];
        let tool = Tool::new(
            "mcp_enabled_tool",
            "Added mid-session",
            rmcp::object!({"type": "object", "properties": {}}),
        );

        let mut drop_block_config = ModelConfig::new("claude-opus-5-6");
        drop_block_config.reasoning = Some(true);

        let mut stream = provider
            .stream(
                &drop_block_config,
                "changed system",
                &messages,
                std::slice::from_ref(&tool),
            )
            .await
            .expect("binding 400 should retry once with thinking history stripped");
        while stream.next().await.transpose().unwrap().is_some() {}

        let requests_after_retry = vertex.received_requests().await.unwrap();
        assert_eq!(requests_after_retry.len(), 2);
        let first_body: Value = serde_json::from_slice(&requests_after_retry[0].body).unwrap();
        let second_body: Value = serde_json::from_slice(&requests_after_retry[1].body).unwrap();
        assert!(has_thinking_block_in_messages(&first_body));
        assert!(!has_thinking_block_in_messages(&second_body));
        assert!(requests_after_retry[0]
            .url
            .path()
            .contains("/locations/global/"));
        assert!(requests_after_retry[1]
            .url
            .path()
            .contains("/locations/global/"));

        let mut error_mode_config = ModelConfig::new("claude-opus-5-6");
        error_mode_config.reasoning = Some(true);
        error_mode_config.request_params = Some(std::collections::HashMap::from([(
            "prefix_mismatch_behavior".to_string(),
            serde_json::json!("error"),
        )]));

        let err = match provider
            .stream(&error_mode_config, "changed system", &messages, &[tool])
            .await
        {
            Ok(_) => panic!("prefix_mismatch_behavior: error must not retry"),
            Err(err) => err,
        };
        assert!(
            matches!(err, ProviderError::RequestFailed(ref msg) if is_thinking_signature_error(msg)),
            "expected thinking signature error, got {err:?}"
        );
        assert_eq!(vertex.received_requests().await.unwrap().len(), 3);
    }
}
