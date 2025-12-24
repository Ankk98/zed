use anyhow::{Result, anyhow};
use collections::HashMap;
use futures::Stream;
use futures::{FutureExt, StreamExt, future::BoxFuture, stream::BoxStream};
use gpui::{AnyView, App, AsyncApp, Context, Entity, Subscription, Task};
use http_client::HttpClient;
use language_model::{
    AuthenticateError, LanguageModelCompletionError, LanguageModelCompletionEvent,
    LanguageModelToolChoice, LanguageModelToolResultContent, LanguageModelToolUse, MessageContent,
    StopReason, TokenUsage,
};
use language_model::{
    IconOrSvg, LanguageModel, LanguageModelId, LanguageModelName, LanguageModelProvider,
    LanguageModelProviderId, LanguageModelProviderName, LanguageModelProviderState,
    LanguageModelRequest, RateLimiter, Role,
};
use lmstudio::{ModelType, get_models, responses};
pub use settings::LmStudioAvailableModel as AvailableModel;
use settings::{Settings, SettingsStore};
use std::pin::Pin;
use std::str::FromStr;
use std::{collections::BTreeMap, sync::Arc};
use ui::{ButtonLike, Indicator, List, ListBulletItem, prelude::*};
use util::ResultExt;

use crate::AllLanguageModelSettings;

const LMSTUDIO_DOWNLOAD_URL: &str = "https://lmstudio.ai/download";
const LMSTUDIO_CATALOG_URL: &str = "https://lmstudio.ai/models";
const LMSTUDIO_SITE: &str = "https://lmstudio.ai/";

const PROVIDER_ID: LanguageModelProviderId = LanguageModelProviderId::new("lmstudio");
const PROVIDER_NAME: LanguageModelProviderName = LanguageModelProviderName::new("LM Studio");

#[derive(Default, Debug, Clone, PartialEq)]
pub struct LmStudioSettings {
    pub api_url: String,
    pub available_models: Vec<AvailableModel>,
}

pub struct LmStudioLanguageModelProvider {
    http_client: Arc<dyn HttpClient>,
    state: Entity<State>,
}

pub struct State {
    http_client: Arc<dyn HttpClient>,
    available_models: Vec<lmstudio::Model>,
    fetch_model_task: Option<Task<Result<()>>>,
    _subscription: Subscription,
}

impl State {
    fn is_authenticated(&self) -> bool {
        !self.available_models.is_empty()
    }

    fn fetch_models(&mut self, cx: &mut Context<Self>) -> Task<Result<()>> {
        let settings = &AllLanguageModelSettings::get_global(cx).lmstudio;
        let http_client = self.http_client.clone();
        let api_url = settings.api_url.clone();

        // As a proxy for the server being "authenticated", we'll check if its up by fetching the models
        cx.spawn(async move |this, cx| {
            let models = get_models(http_client.as_ref(), &api_url, None).await?;

            let mut models: Vec<lmstudio::Model> = models
                .into_iter()
                .filter(|model| model.r#type != ModelType::Embeddings)
                .map(|model| {
                    lmstudio::Model::new(
                        &model.id,
                        None,
                        model
                            .loaded_context_length
                            .or_else(|| model.max_context_length),
                        model.capabilities.supports_tool_calls(),
                        model.capabilities.supports_images() || model.r#type == ModelType::Vlm,
                    )
                })
                .collect();

            models.sort_by(|a, b| a.name.cmp(&b.name));

            this.update(cx, |this, cx| {
                this.available_models = models;
                cx.notify();
            })
        })
    }

    fn restart_fetch_models_task(&mut self, cx: &mut Context<Self>) {
        let task = self.fetch_models(cx);
        self.fetch_model_task.replace(task);
    }

    fn authenticate(&mut self, cx: &mut Context<Self>) -> Task<Result<(), AuthenticateError>> {
        if self.is_authenticated() {
            return Task::ready(Ok(()));
        }

        let fetch_models_task = self.fetch_models(cx);
        cx.spawn(async move |_this, _cx| {
            match fetch_models_task.await {
                Ok(()) => Ok(()),
                Err(err) => {
                    // If any cause in the error chain is an std::io::Error with
                    // ErrorKind::ConnectionRefused, treat this as "credentials not found"
                    // (i.e. LM Studio not running).
                    let mut connection_refused = false;
                    for cause in err.chain() {
                        if let Some(io_err) = cause.downcast_ref::<std::io::Error>() {
                            if io_err.kind() == std::io::ErrorKind::ConnectionRefused {
                                connection_refused = true;
                                break;
                            }
                        }
                    }
                    if connection_refused {
                        Err(AuthenticateError::ConnectionRefused)
                    } else {
                        Err(AuthenticateError::Other(err))
                    }
                }
            }
        })
    }
}

impl LmStudioLanguageModelProvider {
    pub fn new(http_client: Arc<dyn HttpClient>, cx: &mut App) -> Self {
        let this = Self {
            http_client: http_client.clone(),
            state: cx.new(|cx| {
                let subscription = cx.observe_global::<SettingsStore>({
                    let mut settings = AllLanguageModelSettings::get_global(cx).lmstudio.clone();
                    move |this: &mut State, cx| {
                        let new_settings = &AllLanguageModelSettings::get_global(cx).lmstudio;
                        if &settings != new_settings {
                            settings = new_settings.clone();
                            this.restart_fetch_models_task(cx);
                            cx.notify();
                        }
                    }
                });

                State {
                    http_client,
                    available_models: Default::default(),
                    fetch_model_task: None,
                    _subscription: subscription,
                }
            }),
        };
        this.state
            .update(cx, |state, cx| state.restart_fetch_models_task(cx));
        this
    }
}

impl LanguageModelProviderState for LmStudioLanguageModelProvider {
    type ObservableEntity = State;

    fn observable_entity(&self) -> Option<Entity<Self::ObservableEntity>> {
        Some(self.state.clone())
    }
}

impl LanguageModelProvider for LmStudioLanguageModelProvider {
    fn id(&self) -> LanguageModelProviderId {
        PROVIDER_ID
    }

    fn name(&self) -> LanguageModelProviderName {
        PROVIDER_NAME
    }

    fn icon(&self) -> IconOrSvg {
        IconOrSvg::Icon(IconName::AiLmStudio)
    }

    fn default_model(&self, _: &App) -> Option<Arc<dyn LanguageModel>> {
        // We shouldn't try to select default model, because it might lead to a load call for an unloaded model.
        // In a constrained environment where user might not have enough resources it'll be a bad UX to select something
        // to load by default.
        None
    }

    fn default_fast_model(&self, _: &App) -> Option<Arc<dyn LanguageModel>> {
        // See explanation for default_model.
        None
    }

    fn provided_models(&self, cx: &App) -> Vec<Arc<dyn LanguageModel>> {
        let mut models: BTreeMap<String, lmstudio::Model> = BTreeMap::default();

        // Add models from the LM Studio API
        for model in self.state.read(cx).available_models.iter() {
            models.insert(model.name.clone(), model.clone());
        }

        // Override with available models from settings
        for model in AllLanguageModelSettings::get_global(cx)
            .lmstudio
            .available_models
            .iter()
        {
            models.insert(
                model.name.clone(),
                lmstudio::Model {
                    name: model.name.clone(),
                    display_name: model.display_name.clone(),
                    max_tokens: model.max_tokens,
                    supports_tool_calls: model.supports_tool_calls,
                    supports_images: model.supports_images,
                },
            );
        }

        models
            .into_values()
            .map(|model| {
                Arc::new(LmStudioLanguageModel {
                    id: LanguageModelId::from(model.name.clone()),
                    model,
                    http_client: self.http_client.clone(),
                    request_limiter: RateLimiter::new(4),
                }) as Arc<dyn LanguageModel>
            })
            .collect()
    }

    fn is_authenticated(&self, cx: &App) -> bool {
        self.state.read(cx).is_authenticated()
    }

    fn authenticate(&self, cx: &mut App) -> Task<Result<(), AuthenticateError>> {
        self.state.update(cx, |state, cx| state.authenticate(cx))
    }

    fn configuration_view(
        &self,
        _target_agent: language_model::ConfigurationViewTargetAgent,
        _window: &mut Window,
        cx: &mut App,
    ) -> AnyView {
        let state = self.state.clone();
        cx.new(|cx| ConfigurationView::new(state, cx)).into()
    }

    fn reset_credentials(&self, cx: &mut App) -> Task<Result<()>> {
        self.state.update(cx, |state, cx| state.fetch_models(cx))
    }
}

pub struct LmStudioLanguageModel {
    id: LanguageModelId,
    model: lmstudio::Model,
    http_client: Arc<dyn HttpClient>,
    request_limiter: RateLimiter,
}

impl LmStudioLanguageModel {
    /// Check if this model should use the /v1/responses endpoint
    fn uses_responses_endpoint(&self) -> bool {
        responses::is_gpt_oss_model(&self.model.name)
    }

    /// Get the base URL for /v1/responses endpoint
    /// The /v1/responses endpoint is at the base URL, not under /api/v0
    fn base_url_for_responses(api_url: &str) -> String {
        api_url
            .trim_end_matches('/')
            .trim_end_matches("/api/v0")
            .trim_end_matches("/api")
            .to_string()
    }

    /// Convert LanguageModelRequest to /v1/responses format
    fn to_response_request(
        &self,
        request: LanguageModelRequest,
        previous_response_id: Option<String>,
    ) -> responses::ResponseRequest {
        // Extract the last user message as input
        // For /v1/responses, we only send the new input, not the full conversation
        let input = request
            .messages
            .iter()
            .rev()
            .find(|msg| matches!(msg.role, Role::User))
            .and_then(|msg| {
                msg.content
                    .iter()
                    .find_map(|c| match c {
                        MessageContent::Text(text) => Some(text.clone()),
                        _ => None,
                    })
            })
            .unwrap_or_default();

        // Convert tools
        // LM Studio's /v1/responses endpoint requires parameters to always be present
        // Filter out tools with empty names to avoid validation errors
        let original_tools_count = request.tools.len();
        let tools: Vec<_> = request
            .tools
            .into_iter()
            .filter_map(|tool| {
                // Skip tools with empty names or invalid names
                let name = tool.name.trim();
                if name.is_empty() {
                    log::warn!("Skipping tool with empty name in /v1/responses request");
                    return None;
                }
                // Ensure parameters is always present, use empty object if null
                let parameters = if tool.input_schema.is_null() {
                    serde_json::json!({})
                } else {
                    tool.input_schema
                };
                Some(responses::ToolDefinition::Function {
                    function: responses::FunctionDefinition {
                        name: name.to_string(),
                        description: if tool.description.trim().is_empty() {
                            None
                        } else {
                            Some(tool.description)
                        },
                        parameters,
                    },
                })
            })
            .collect();
        
        // Log if we filtered out all tools
        if original_tools_count > 0 && tools.is_empty() {
            log::warn!("All tools were filtered out in /v1/responses request - this may cause validation errors if tools were expected");
        }

        // Convert tool choice
        let tool_choice = request.tool_choice.map(|choice| match choice {
            LanguageModelToolChoice::Auto => responses::ToolChoice::Auto,
            LanguageModelToolChoice::Any => responses::ToolChoice::Required,
            LanguageModelToolChoice::None => responses::ToolChoice::None,
        });

        // Convert reasoning effort
        let reasoning = request.reasoning_effort.map(|effort| {
            responses::ReasoningConfig {
                effort: effort.to_lowercase(),
            }
        });

        responses::ResponseRequest {
            model: self.model.name.clone(),
            input,
            previous_response_id,
            stream: true,
            reasoning,
            tools,
            tool_choice,
            temperature: request.temperature,
            stop: if request.stop.is_empty() {
                None
            } else {
                Some(request.stop)
            },
        }
    }

    fn to_lmstudio_request(
        &self,
        request: LanguageModelRequest,
    ) -> lmstudio::ChatCompletionRequest {
        let mut messages = Vec::new();

        for message in request.messages {
            for content in message.content {
                match content {
                    MessageContent::Text(text) => add_message_content_part(
                        lmstudio::MessagePart::Text { text },
                        message.role,
                        &mut messages,
                    ),
                    MessageContent::Thinking { .. } => {}
                    MessageContent::RedactedThinking(_) => {}
                    MessageContent::Image(image) => {
                        add_message_content_part(
                            lmstudio::MessagePart::Image {
                                image_url: lmstudio::ImageUrl {
                                    url: image.to_base64_url(),
                                    detail: None,
                                },
                            },
                            message.role,
                            &mut messages,
                        );
                    }
                    MessageContent::ToolUse(tool_use) => {
                        let tool_call = lmstudio::ToolCall {
                            id: tool_use.id.to_string(),
                            content: lmstudio::ToolCallContent::Function {
                                function: lmstudio::FunctionContent {
                                    name: tool_use.name.to_string(),
                                    arguments: serde_json::to_string(&tool_use.input)
                                        .unwrap_or_default(),
                                },
                            },
                        };

                        if let Some(lmstudio::ChatMessage::Assistant { tool_calls, .. }) =
                            messages.last_mut()
                        {
                            tool_calls.push(tool_call);
                        } else {
                            messages.push(lmstudio::ChatMessage::Assistant {
                                content: None,
                                tool_calls: vec![tool_call],
                            });
                        }
                    }
                    MessageContent::ToolResult(tool_result) => {
                        let content = match &tool_result.content {
                            LanguageModelToolResultContent::Text(text) => {
                                vec![lmstudio::MessagePart::Text {
                                    text: text.to_string(),
                                }]
                            }
                            LanguageModelToolResultContent::Image(image) => {
                                vec![lmstudio::MessagePart::Image {
                                    image_url: lmstudio::ImageUrl {
                                        url: image.to_base64_url(),
                                        detail: None,
                                    },
                                }]
                            }
                        };

                        messages.push(lmstudio::ChatMessage::Tool {
                            content: content.into(),
                            tool_call_id: tool_result.tool_use_id.to_string(),
                        });
                    }
                }
            }
        }

        lmstudio::ChatCompletionRequest {
            model: self.model.name.clone(),
            messages,
            stream: true,
            max_tokens: Some(-1),
            stop: Some(request.stop),
            // In LM Studio you can configure specific settings you'd like to use for your model.
            // For example Qwen3 is recommended to be used with 0.7 temperature.
            // It would be a bad UX to silently override these settings from Zed, so we pass no temperature as a default.
            temperature: request.temperature.or(None),
            tools: request
                .tools
                .into_iter()
                .map(|tool| lmstudio::ToolDefinition::Function {
                    function: lmstudio::FunctionDefinition {
                        name: tool.name,
                        description: Some(tool.description),
                        parameters: Some(tool.input_schema),
                    },
                })
                .collect(),
            tool_choice: request.tool_choice.map(|choice| match choice {
                LanguageModelToolChoice::Auto => lmstudio::ToolChoice::Auto,
                LanguageModelToolChoice::Any => lmstudio::ToolChoice::Required,
                LanguageModelToolChoice::None => lmstudio::ToolChoice::None,
            }),
        }
    }

    fn stream_completion(
        &self,
        request: lmstudio::ChatCompletionRequest,
        cx: &AsyncApp,
    ) -> BoxFuture<
        'static,
        Result<futures::stream::BoxStream<'static, Result<lmstudio::ResponseStreamEvent>>>,
    > {
        let http_client = self.http_client.clone();
        let Ok(api_url) = cx.update(|cx| {
            let settings = &AllLanguageModelSettings::get_global(cx).lmstudio;
            settings.api_url.clone()
        }) else {
            return futures::future::ready(Err(anyhow!("App state dropped"))).boxed();
        };

        let future = self.request_limiter.stream(async move {
            let request = lmstudio::stream_chat_completion(http_client.as_ref(), &api_url, request);
            let response = request.await?;
            Ok(response)
        });

        async move { Ok(future.await?.boxed()) }.boxed()
    }
}

impl LanguageModel for LmStudioLanguageModel {
    fn id(&self) -> LanguageModelId {
        self.id.clone()
    }

    fn name(&self) -> LanguageModelName {
        LanguageModelName::from(self.model.display_name().to_string())
    }

    fn provider_id(&self) -> LanguageModelProviderId {
        PROVIDER_ID
    }

    fn provider_name(&self) -> LanguageModelProviderName {
        PROVIDER_NAME
    }

    fn supports_tools(&self) -> bool {
        self.model.supports_tool_calls()
    }

    fn supports_tool_choice(&self, choice: LanguageModelToolChoice) -> bool {
        self.supports_tools()
            && match choice {
                LanguageModelToolChoice::Auto => true,
                LanguageModelToolChoice::Any => true,
                LanguageModelToolChoice::None => true,
            }
    }

    fn supports_images(&self) -> bool {
        self.model.supports_images
    }

    fn telemetry_id(&self) -> String {
        format!("lmstudio/{}", self.model.id())
    }

    fn max_token_count(&self) -> u64 {
        self.model.max_token_count()
    }

    fn count_tokens(
        &self,
        request: LanguageModelRequest,
        _cx: &App,
    ) -> BoxFuture<'static, Result<u64>> {
        // Endpoint for this is coming soon. In the meantime, hacky estimation
        let token_count = request
            .messages
            .iter()
            .map(|msg| msg.string_contents().split_whitespace().count())
            .sum::<usize>();

        let estimated_tokens = (token_count as f64 * 0.75) as u64;
        async move { Ok(estimated_tokens) }.boxed()
    }

    fn stream_completion(
        &self,
        request: LanguageModelRequest,
        cx: &AsyncApp,
    ) -> BoxFuture<
        'static,
        Result<
            BoxStream<'static, Result<LanguageModelCompletionEvent, LanguageModelCompletionError>>,
            LanguageModelCompletionError,
        >,
    > {
        // Route to appropriate endpoint based on model
        if self.uses_responses_endpoint() {
            // Use /v1/responses endpoint for gpt-oss models
            let previous_response_id = request.previous_response_id.clone();
            let response_request = self.to_response_request(request, previous_response_id);
            let http_client = self.http_client.clone();
            let request_limiter = self.request_limiter.clone();
            let Ok(api_url) = cx.update(|cx| {
                let settings = &AllLanguageModelSettings::get_global(cx).lmstudio;
                settings.api_url.clone()
            }) else {
                return futures::future::ready(Err(LanguageModelCompletionError::from(anyhow!("App state dropped")))).boxed();
            };
            let base_url = Self::base_url_for_responses(&api_url);
            async move {
                let stream = request_limiter.stream(async move {
                    responses::stream_response(http_client.as_ref(), &base_url, response_request)
                        .await
                        .map_err(|e| LanguageModelCompletionError::from(e))
                }).await?;
                let mapper = LmStudioResponseEventMapper::new();
                Ok(mapper.map_stream(Box::pin(stream)).boxed())
            }
            .boxed()
        } else {
            // Use /chat/completions endpoint for other models
            let request = self.to_lmstudio_request(request);
            let completions = self.stream_completion(request, cx);
            async move {
                let mapper = LmStudioEventMapper::new();
                Ok(mapper.map_stream(completions.await?).boxed())
            }
            .boxed()
        }
    }
}

/// Event mapper for /v1/responses endpoint (gpt-oss models)
struct LmStudioResponseEventMapper {
    response_id: Option<String>,
    tool_calls_by_id: HashMap<String, RawToolCall>,
    current_text: String,
    current_item_id: Option<String>,
}

impl LmStudioResponseEventMapper {
    /// Get the response ID if available (for K-V cache)
    #[cfg(test)]
    pub fn response_id(&self) -> Option<&String> {
        self.response_id.as_ref()
    }
}

impl LmStudioResponseEventMapper {
    fn new() -> Self {
        Self {
            response_id: None,
            tool_calls_by_id: HashMap::default(),
            current_text: String::new(),
            current_item_id: None,
        }
    }

    pub fn map_stream(
        mut self,
        events: Pin<Box<dyn Send + Stream<Item = Result<responses::StreamEvent>>>>,
    ) -> impl Stream<Item = Result<LanguageModelCompletionEvent, LanguageModelCompletionError>> {
        events.flat_map(move |event| {
            futures::stream::iter(match event {
                Ok(event) => self.map_event(event),
                Err(error) => vec![Err(LanguageModelCompletionError::from(error))],
            })
        })
    }

    pub fn map_event(
        &mut self,
        event: responses::StreamEvent,
    ) -> Vec<Result<LanguageModelCompletionEvent, LanguageModelCompletionError>> {
        let mut events = Vec::new();

        match event {
            responses::StreamEvent::Created { response } => {
                // Store response ID for K-V cache
                let response_id = response.id.clone();
                if let Some(id) = response_id {
                    self.response_id = Some(id.clone());
                    // Emit StartMessage with response_id so thread can store it
                    events.push(Ok(LanguageModelCompletionEvent::StartMessage {
                        message_id: "response".to_string(),
                        response_id: Some(id),
                    }));
                }
                // Handle initial usage if present
                if let Some(usage) = response.usage {
                    events.push(Ok(LanguageModelCompletionEvent::UsageUpdate(TokenUsage {
                        input_tokens: usage.input_tokens.unwrap_or(0),
                        output_tokens: usage.output_tokens.unwrap_or(0),
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    })));
                }
            }
            responses::StreamEvent::OutputTextDelta {
                item_id,
                delta,
                ..
            } => {
                // Track which item we're currently streaming
                if self.current_item_id.as_ref() != Some(&item_id) {
                    // New item started, flush previous text if any
                    if !self.current_text.is_empty() {
                        events.push(Ok(LanguageModelCompletionEvent::Text(
                            std::mem::take(&mut self.current_text),
                        )));
                    }
                    self.current_item_id = Some(item_id);
                }
                self.current_text.push_str(&delta);
            }
            responses::StreamEvent::OutputItemAdded { item, .. } => {
                match item {
                    responses::ResponseOutputItem::Message { .. } => {
                        // Message item added, text will come via deltas
                    }
                    responses::ResponseOutputItem::FunctionCall {
                        call_id,
                        name,
                        arguments,
                        thought_signature: _,
                        ..
                    } => {
                        // Start tracking tool call
                        self.tool_calls_by_id.insert(
                            call_id.clone(),
                            RawToolCall {
                                id: call_id,
                                name,
                                arguments,
                            },
                        );
                        // Note: thought_signature could be used for reasoning
                    }
                    responses::ResponseOutputItem::Reasoning {
                        summary,
                        encrypted_content: _,
                        ..
                    } => {
                        // Handle reasoning content
                        if let Some(summary) = summary {
                            for item in summary {
                                events.push(Ok(LanguageModelCompletionEvent::Thinking {
                                    text: item.text,
                                    signature: None,
                                }));
                            }
                        }
                        // encrypted_content would need special handling
                    }
                }
            }
            responses::StreamEvent::OutputItemDone { item, .. } => {
                match item {
                    responses::ResponseOutputItem::Message { .. } => {
                        // Flush any remaining text
                        if !self.current_text.is_empty() {
                            events.push(Ok(LanguageModelCompletionEvent::Text(
                                std::mem::take(&mut self.current_text),
                            )));
                        }
                        self.current_item_id = None;
                    }
                    responses::ResponseOutputItem::FunctionCall { call_id, .. } => {
                        // Tool call complete
                        if let Some(tool_call) = self.tool_calls_by_id.remove(&call_id) {
                            match serde_json::Value::from_str(&tool_call.arguments) {
                                Ok(input) => {
                                    events.push(Ok(LanguageModelCompletionEvent::ToolUse(
                                        LanguageModelToolUse {
                                            id: tool_call.id.into(),
                                            name: tool_call.name.into(),
                                            is_input_complete: true,
                                            input,
                                            raw_input: tool_call.arguments,
                                            thought_signature: None,
                                        },
                                    )));
                                    events.push(Ok(LanguageModelCompletionEvent::Stop(
                                        StopReason::ToolUse,
                                    )));
                                }
                                Err(error) => {
                                    events.push(Ok(
                                        LanguageModelCompletionEvent::ToolUseJsonParseError {
                                            id: tool_call.id.into(),
                                            tool_name: tool_call.name.into(),
                                            raw_input: tool_call.arguments.into(),
                                            json_parse_error: error.to_string(),
                                        },
                                    ));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            responses::StreamEvent::Completed { response } => {
                // Flush any remaining text
                if !self.current_text.is_empty() {
                    events.push(Ok(LanguageModelCompletionEvent::Text(
                        std::mem::take(&mut self.current_text),
                    )));
                }
                // Final usage update
                if let Some(usage) = response.usage {
                    events.push(Ok(LanguageModelCompletionEvent::UsageUpdate(TokenUsage {
                        input_tokens: usage.input_tokens.unwrap_or(0),
                        output_tokens: usage.output_tokens.unwrap_or(0),
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    })));
                }
                // Check if we have pending tool calls
                if self.tool_calls_by_id.is_empty() {
                    events.push(Ok(LanguageModelCompletionEvent::Stop(StopReason::EndTurn)));
                }
            }
            responses::StreamEvent::Incomplete { response } => {
                // Similar to completed but incomplete
                if !self.current_text.is_empty() {
                    events.push(Ok(LanguageModelCompletionEvent::Text(
                        std::mem::take(&mut self.current_text),
                    )));
                }
                if let Some(usage) = response.usage {
                    events.push(Ok(LanguageModelCompletionEvent::UsageUpdate(TokenUsage {
                        input_tokens: usage.input_tokens.unwrap_or(0),
                        output_tokens: usage.output_tokens.unwrap_or(0),
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    })));
                }
                events.push(Ok(LanguageModelCompletionEvent::Stop(StopReason::EndTurn)));
            }
            responses::StreamEvent::Failed { response } => {
                events.push(Err(LanguageModelCompletionError::from(anyhow!(
                    "Response failed: {:?}",
                    response.error
                ))));
            }
            responses::StreamEvent::Error { error } => {
                events.push(Err(LanguageModelCompletionError::from(anyhow!(
                    "Stream error: {}",
                    error.message
                ))));
            }
            responses::StreamEvent::Unknown => {
                // Ignore unknown events
            }
        }

        events
    }
}

struct LmStudioEventMapper {
    tool_calls_by_index: HashMap<usize, RawToolCall>,
}

impl LmStudioEventMapper {
    fn new() -> Self {
        Self {
            tool_calls_by_index: HashMap::default(),
        }
    }

    pub fn map_stream(
        mut self,
        events: Pin<Box<dyn Send + Stream<Item = Result<lmstudio::ResponseStreamEvent>>>>,
    ) -> impl Stream<Item = Result<LanguageModelCompletionEvent, LanguageModelCompletionError>>
    {
        events.flat_map(move |event| {
            futures::stream::iter(match event {
                Ok(event) => self.map_event(event),
                Err(error) => vec![Err(LanguageModelCompletionError::from(error))],
            })
        })
    }

    pub fn map_event(
        &mut self,
        event: lmstudio::ResponseStreamEvent,
    ) -> Vec<Result<LanguageModelCompletionEvent, LanguageModelCompletionError>> {
        let Some(choice) = event.choices.into_iter().next() else {
            return vec![Err(LanguageModelCompletionError::from(anyhow!(
                "Response contained no choices"
            )))];
        };

        let mut events = Vec::new();
        if let Some(content) = choice.delta.content {
            events.push(Ok(LanguageModelCompletionEvent::Text(content)));
        }

        if let Some(reasoning_content) = choice.delta.reasoning_content {
            events.push(Ok(LanguageModelCompletionEvent::Thinking {
                text: reasoning_content,
                signature: None,
            }));
        }

        if let Some(tool_calls) = choice.delta.tool_calls {
            for tool_call in tool_calls {
                let entry = self.tool_calls_by_index.entry(tool_call.index).or_default();

                if let Some(tool_id) = tool_call.id {
                    entry.id = tool_id;
                }

                if let Some(function) = tool_call.function {
                    if let Some(name) = function.name {
                        // At the time of writing this code LM Studio (0.3.15) is incompatible with the OpenAI API:
                        // 1. It sends function name in the first chunk
                        // 2. It sends empty string in the function name field in all subsequent chunks for arguments
                        // According to https://platform.openai.com/docs/guides/function-calling?api-mode=responses#streaming
                        // function name field should be sent only inside the first chunk.
                        if !name.is_empty() {
                            entry.name = name;
                        }
                    }

                    if let Some(arguments) = function.arguments {
                        entry.arguments.push_str(&arguments);
                    }
                }
            }
        }

        if let Some(usage) = event.usage {
            events.push(Ok(LanguageModelCompletionEvent::UsageUpdate(TokenUsage {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            })));
        }

        match choice.finish_reason.as_deref() {
            Some("stop") => {
                events.push(Ok(LanguageModelCompletionEvent::Stop(StopReason::EndTurn)));
            }
            Some("tool_calls") => {
                events.extend(self.tool_calls_by_index.drain().map(|(_, tool_call)| {
                    match serde_json::Value::from_str(&tool_call.arguments) {
                        Ok(input) => Ok(LanguageModelCompletionEvent::ToolUse(
                            LanguageModelToolUse {
                                id: tool_call.id.into(),
                                name: tool_call.name.into(),
                                is_input_complete: true,
                                input,
                                raw_input: tool_call.arguments,
                                thought_signature: None,
                            },
                        )),
                        Err(error) => Ok(LanguageModelCompletionEvent::ToolUseJsonParseError {
                            id: tool_call.id.into(),
                            tool_name: tool_call.name.into(),
                            raw_input: tool_call.arguments.into(),
                            json_parse_error: error.to_string(),
                        }),
                    }
                }));

                events.push(Ok(LanguageModelCompletionEvent::Stop(StopReason::ToolUse)));
            }
            Some(stop_reason) => {
                log::error!("Unexpected LMStudio stop_reason: {stop_reason:?}",);
                events.push(Ok(LanguageModelCompletionEvent::Stop(StopReason::EndTurn)));
            }
            None => {}
        }

        events
    }
}

#[derive(Default)]
struct RawToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn add_message_content_part(
    new_part: lmstudio::MessagePart,
    role: Role,
    messages: &mut Vec<lmstudio::ChatMessage>,
) {
    match (role, messages.last_mut()) {
        (Role::User, Some(lmstudio::ChatMessage::User { content }))
        | (
            Role::Assistant,
            Some(lmstudio::ChatMessage::Assistant {
                content: Some(content),
                ..
            }),
        )
        | (Role::System, Some(lmstudio::ChatMessage::System { content })) => {
            content.push_part(new_part);
        }
        _ => {
            messages.push(match role {
                Role::User => lmstudio::ChatMessage::User {
                    content: lmstudio::MessageContent::from(vec![new_part]),
                },
                Role::Assistant => lmstudio::ChatMessage::Assistant {
                    content: Some(lmstudio::MessageContent::from(vec![new_part])),
                    tool_calls: Vec::new(),
                },
                Role::System => lmstudio::ChatMessage::System {
                    content: lmstudio::MessageContent::from(vec![new_part]),
                },
            });
        }
    }
}

struct ConfigurationView {
    state: Entity<State>,
    loading_models_task: Option<Task<()>>,
}

impl ConfigurationView {
    pub fn new(state: Entity<State>, cx: &mut Context<Self>) -> Self {
        let loading_models_task = Some(cx.spawn({
            let state = state.clone();
            async move |this, cx| {
                if let Some(task) = state
                    .update(cx, |state, cx| state.authenticate(cx))
                    .log_err()
                {
                    task.await.log_err();
                }
                this.update(cx, |this, cx| {
                    this.loading_models_task = None;
                    cx.notify();
                })
                .log_err();
            }
        }));

        Self {
            state,
            loading_models_task,
        }
    }

    fn retry_connection(&self, cx: &mut App) {
        self.state
            .update(cx, |state, cx| state.fetch_models(cx))
            .detach_and_log_err(cx);
    }
}

impl Render for ConfigurationView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_authenticated = self.state.read(cx).is_authenticated();

        let lmstudio_intro = "Run local LLMs like Llama, Phi, and Qwen.";

        if self.loading_models_task.is_some() {
            div().child(Label::new("Loading models...")).into_any()
        } else {
            v_flex()
                .gap_2()
                .child(
                    v_flex().gap_1().child(Label::new(lmstudio_intro)).child(
                        List::new()
                            .child(ListBulletItem::new(
                                "LM Studio needs to be running with at least one model downloaded.",
                            ))
                            .child(
                                ListBulletItem::new("")
                                    .child(Label::new("To get your first model, try running"))
                                    .child(Label::new("lms get qwen2.5-coder-7b").inline_code(cx)),
                            ),
                    ),
                )
                .child(
                    h_flex()
                        .w_full()
                        .justify_between()
                        .gap_2()
                        .child(
                            h_flex()
                                .w_full()
                                .gap_2()
                                .map(|this| {
                                    if is_authenticated {
                                        this.child(
                                            Button::new("lmstudio-site", "LM Studio")
                                                .style(ButtonStyle::Subtle)
                                                .icon(IconName::ArrowUpRight)
                                                .icon_size(IconSize::Small)
                                                .icon_color(Color::Muted)
                                                .on_click(move |_, _window, cx| {
                                                    cx.open_url(LMSTUDIO_SITE)
                                                })
                                                .into_any_element(),
                                        )
                                    } else {
                                        this.child(
                                            Button::new(
                                                "download_lmstudio_button",
                                                "Download LM Studio",
                                            )
                                            .style(ButtonStyle::Subtle)
                                            .icon(IconName::ArrowUpRight)
                                            .icon_size(IconSize::Small)
                                            .icon_color(Color::Muted)
                                            .on_click(move |_, _window, cx| {
                                                cx.open_url(LMSTUDIO_DOWNLOAD_URL)
                                            })
                                            .into_any_element(),
                                        )
                                    }
                                })
                                .child(
                                    Button::new("view-models", "Model Catalog")
                                        .style(ButtonStyle::Subtle)
                                        .icon(IconName::ArrowUpRight)
                                        .icon_size(IconSize::Small)
                                        .icon_color(Color::Muted)
                                        .on_click(move |_, _window, cx| {
                                            cx.open_url(LMSTUDIO_CATALOG_URL)
                                        }),
                                ),
                        )
                        .map(|this| {
                            if is_authenticated {
                                this.child(
                                    ButtonLike::new("connected")
                                        .disabled(true)
                                        .cursor_style(gpui::CursorStyle::Arrow)
                                        .child(
                                            h_flex()
                                                .gap_2()
                                                .child(Indicator::dot().color(Color::Success))
                                                .child(Label::new("Connected"))
                                                .into_any_element(),
                                        ),
                                )
                            } else {
                                this.child(
                                    Button::new("retry_lmstudio_models", "Connect")
                                        .icon_position(IconPosition::Start)
                                        .icon_size(IconSize::XSmall)
                                        .icon(IconName::PlayFilled)
                                        .on_click(cx.listener(move |this, _, _window, cx| {
                                            this.retry_connection(cx)
                                        })),
                                )
                            }
                        }),
                )
                .into_any()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use language_model::{LanguageModelRequestMessage, MessageContent};

    fn create_test_model(http_client: Arc<dyn HttpClient>) -> LmStudioLanguageModel {
        LmStudioLanguageModel {
            id: LanguageModelId::from("gpt-oss-1".to_string()),
            model: lmstudio::Model {
                name: "gpt-oss-1".to_string(),
                display_name: Some("GPT-OSS 1".to_string()),
                max_tokens: 4096,
                supports_tool_calls: true,
                supports_images: false,
            },
            http_client,
            request_limiter: RateLimiter::new(4),
        }
    }

    #[test]
    fn test_uses_responses_endpoint_for_gpt_oss() {
        // We can test this without an HTTP client since it only checks the model name
        assert!(responses::is_gpt_oss_model("gpt-oss-1"));
        assert!(responses::is_gpt_oss_model("gpt-oss-2.5"));
        assert!(!responses::is_gpt_oss_model("llama-3"));
    }

    #[test]
    fn test_base_url_for_responses() {
        // Test URL normalization for /v1/responses endpoint
        assert_eq!(
            LmStudioLanguageModel::base_url_for_responses("http://localhost:1234/api/v0"),
            "http://localhost:1234"
        );
        assert_eq!(
            LmStudioLanguageModel::base_url_for_responses("http://localhost:1234/api/v0/"),
            "http://localhost:1234"
        );
        assert_eq!(
            LmStudioLanguageModel::base_url_for_responses("http://localhost:1234/api"),
            "http://localhost:1234"
        );
        assert_eq!(
            LmStudioLanguageModel::base_url_for_responses("http://localhost:1234"),
            "http://localhost:1234"
        );
        assert_eq!(
            LmStudioLanguageModel::base_url_for_responses("http://localhost:1234/"),
            "http://localhost:1234"
        );
    }

    #[test]
    fn test_to_response_request_with_reasoning_effort() {
        // Create a minimal model just for testing request conversion
        let http_client = http_client::FakeHttpClient::with_404_response();
        let model = create_test_model(http_client.clone());
        let request = LanguageModelRequest {
            thread_id: Some("thread_123".to_string()),
            prompt_id: Some("prompt_456".to_string()),
            intent: None,
            mode: None,
            messages: vec![LanguageModelRequestMessage {
                role: Role::User,
                content: vec![MessageContent::Text("Hello".to_string())],
                cache: false,
                reasoning_details: None,
            }],
            tools: vec![],
            tool_choice: None,
            stop: vec![],
            temperature: Some(0.7),
            thinking_allowed: true,
            reasoning_effort: Some("high".to_string()),
            previous_response_id: None,
        };

        let response_request = model.to_response_request(request, None);
        assert_eq!(response_request.model, "gpt-oss-1");
        assert!(response_request.stream);
        assert_eq!(response_request.reasoning.as_ref().map(|r| &r.effort), Some(&"high".to_string()));
        assert_eq!(response_request.previous_response_id, None);
    }

    #[test]
    fn test_to_response_request_with_previous_response_id() {
        let http_client = http_client::FakeHttpClient::with_404_response();
        let model = create_test_model(http_client.clone());
        let request = LanguageModelRequest {
            thread_id: Some("thread_123".to_string()),
            prompt_id: Some("prompt_456".to_string()),
            intent: None,
            mode: None,
            messages: vec![LanguageModelRequestMessage {
                role: Role::User,
                content: vec![MessageContent::Text("Follow up".to_string())],
                cache: false,
                reasoning_details: None,
            }],
            tools: vec![],
            tool_choice: None,
            stop: vec![],
            temperature: None,
            thinking_allowed: true,
            reasoning_effort: Some("medium".to_string()),
            previous_response_id: Some("resp_789".to_string()),
        };

        let response_request = model.to_response_request(request, Some("resp_789".to_string()));
        assert_eq!(response_request.previous_response_id, Some("resp_789".to_string()));
        assert_eq!(response_request.reasoning.as_ref().map(|r| &r.effort), Some(&"medium".to_string()));
    }

    #[test]
    fn test_to_response_request_without_reasoning_effort() {
        let http_client = http_client::FakeHttpClient::with_404_response();
        let model = create_test_model(http_client.clone());
        let request = LanguageModelRequest {
            thread_id: Some("thread_123".to_string()),
            prompt_id: Some("prompt_456".to_string()),
            intent: None,
            mode: None,
            messages: vec![LanguageModelRequestMessage {
                role: Role::User,
                content: vec![MessageContent::Text("Hello".to_string())],
                cache: false,
                reasoning_details: None,
            }],
            tools: vec![],
            tool_choice: None,
            stop: vec![],
            temperature: None,
            thinking_allowed: true,
            reasoning_effort: None,
            previous_response_id: None,
        };

        let response_request = model.to_response_request(request, None);
        assert_eq!(response_request.reasoning, None);
    }

    #[test]
    fn test_response_event_mapper_created_event() {
        let mut mapper = LmStudioResponseEventMapper::new();
        let event = responses::StreamEvent::Created {
            response: responses::Response {
                id: Some("resp_123".to_string()),
                status: Some("in_progress".to_string()),
                usage: Some(responses::ResponseUsage {
                    input_tokens: Some(10),
                    output_tokens: Some(5),
                    total_tokens: Some(15),
                }),
                output: vec![],
                incomplete_details: None,
                error: None,
            },
        };

        let mapped = mapper.map_event(event);
        assert_eq!(mapped.len(), 2); // StartMessage + UsageUpdate
        assert!(matches!(
            mapped[0],
            Ok(LanguageModelCompletionEvent::StartMessage { .. })
        ));
        assert!(matches!(
            mapped[1],
            Ok(LanguageModelCompletionEvent::UsageUpdate(_))
        ));
        assert_eq!(mapper.response_id(), Some(&"resp_123".to_string()));
    }

    #[test]
    fn test_response_event_mapper_output_text_delta() {
        let mut mapper = LmStudioResponseEventMapper::new();
        
        // First, create the response
        let created = responses::StreamEvent::Created {
            response: responses::Response {
                id: Some("resp_123".to_string()),
                status: None,
                usage: None,
                output: vec![],
                incomplete_details: None,
                error: None,
            },
        };
        mapper.map_event(created);

        // Add output text delta (text is buffered)
        let delta = responses::StreamEvent::OutputTextDelta {
            item_id: "item_1".to_string(),
            output_index: 0,
            delta: "Hello".to_string(),
        };
        let mapped = mapper.map_event(delta);
        // Text is buffered, not emitted yet
        assert_eq!(mapped.len(), 0);

        // Complete the item to flush the text
        let item_done = responses::StreamEvent::OutputItemDone {
            output_index: 0,
            sequence_number: None,
            item: responses::ResponseOutputItem::Message {
                id: "item_1".to_string(),
                role: "assistant".to_string(),
                content: None,
            },
        };
        let mapped = mapper.map_event(item_done);
        assert_eq!(mapped.len(), 1);
        assert!(matches!(
            mapped[0],
            Ok(LanguageModelCompletionEvent::Text(ref text)) if text == "Hello"
        ));
    }

    #[test]
    fn test_response_event_mapper_tool_call() {
        let mut mapper = LmStudioResponseEventMapper::new();
        
        // Create response
        let created = responses::StreamEvent::Created {
            response: responses::Response {
                id: Some("resp_123".to_string()),
                status: None,
                usage: None,
                output: vec![],
                incomplete_details: None,
                error: None,
            },
        };
        mapper.map_event(created);

        // Add function call item
        let item_added = responses::StreamEvent::OutputItemAdded {
            output_index: 0,
            sequence_number: None,
            item: responses::ResponseOutputItem::FunctionCall {
                id: Some("call_1".to_string()),
                call_id: "call_1".to_string(),
                name: "test_function".to_string(),
                arguments: r#"{"arg":"value"}"#.to_string(),
                status: None,
                thought_signature: None,
            },
        };
        mapper.map_event(item_added);

        // Complete the function call
        let item_done = responses::StreamEvent::OutputItemDone {
            output_index: 0,
            sequence_number: None,
            item: responses::ResponseOutputItem::FunctionCall {
                id: Some("call_1".to_string()),
                call_id: "call_1".to_string(),
                name: "test_function".to_string(),
                arguments: r#"{"arg":"value"}"#.to_string(),
                status: Some("completed".to_string()),
                thought_signature: None,
            },
        };
        let mapped = mapper.map_event(item_done);
        
        // Should emit ToolUse and Stop events
        assert!(mapped.len() >= 1);
        assert!(mapped.iter().any(|e| matches!(
            e,
            Ok(LanguageModelCompletionEvent::ToolUse(_))
        )));
    }

    #[test]
    fn test_response_event_mapper_completed() {
        let mut mapper = LmStudioResponseEventMapper::new();
        
        // Create response
        let created = responses::StreamEvent::Created {
            response: responses::Response {
                id: Some("resp_123".to_string()),
                status: None,
                usage: None,
                output: vec![],
                incomplete_details: None,
                error: None,
            },
        };
        mapper.map_event(created);

        // Add some text
        let delta = responses::StreamEvent::OutputTextDelta {
            item_id: "item_1".to_string(),
            output_index: 0,
            delta: "Hello".to_string(),
        };
        mapper.map_event(delta);

        // Complete the response
        let completed = responses::StreamEvent::Completed {
            response: responses::Response {
                id: Some("resp_123".to_string()),
                status: Some("completed".to_string()),
                usage: Some(responses::ResponseUsage {
                    input_tokens: Some(10),
                    output_tokens: Some(5),
                    total_tokens: Some(15),
                }),
                output: vec![],
                incomplete_details: None,
                error: None,
            },
        };
        let mapped = mapper.map_event(completed);
        
        // Should emit Stop event and final UsageUpdate
        assert!(mapped.iter().any(|e| matches!(
            e,
            Ok(LanguageModelCompletionEvent::Stop(_))
        )));
        assert!(mapped.iter().any(|e| matches!(
            e,
            Ok(LanguageModelCompletionEvent::UsageUpdate(_))
        )));
    }

    #[test]
    fn test_response_event_mapper_reasoning_item() {
        let mut mapper = LmStudioResponseEventMapper::new();
        
        // Create response
        let created = responses::StreamEvent::Created {
            response: responses::Response {
                id: Some("resp_123".to_string()),
                status: None,
                usage: None,
                output: vec![],
                incomplete_details: None,
                error: None,
            },
        };
        mapper.map_event(created);

        // Add reasoning item (handled in OutputItemAdded, not OutputItemDone)
        let reasoning_item = responses::StreamEvent::OutputItemAdded {
            output_index: 0,
            sequence_number: None,
            item: responses::ResponseOutputItem::Reasoning {
                id: "reasoning_1".to_string(),
                summary: Some(vec![responses::ResponseReasoningItem {
                    kind: "text".to_string(),
                    text: "Thinking step by step...".to_string(),
                }]),
                encrypted_content: Some("encrypted_data".to_string()),
            },
        };
        let mapped = mapper.map_event(reasoning_item);
        
        // Should emit Thinking events from summary
        assert!(mapped.iter().any(|e| matches!(
            e,
            Ok(LanguageModelCompletionEvent::Thinking { text, .. }) if text == "Thinking step by step..."
        )));
    }

    #[test]
    fn test_response_event_mapper_error() {
        let mut mapper = LmStudioResponseEventMapper::new();
        let event = responses::StreamEvent::Error {
            error: responses::ResponseError {
                code: "429".to_string(),
                message: "Rate limit exceeded".to_string(),
            },
        };

        let mapped = mapper.map_event(event);
        assert_eq!(mapped.len(), 1);
        // Error events are converted to appropriate error types
        assert!(mapped[0].is_err());
    }
}
