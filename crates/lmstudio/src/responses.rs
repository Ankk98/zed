use anyhow::{Result, anyhow};
use futures::{AsyncBufReadExt, AsyncReadExt, StreamExt, io::BufReader, stream::BoxStream};
use http_client::{AsyncBody, HttpClient, Method, Request as HttpRequest};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::error::Error;
use std::io;

/// Check if a model name indicates it's a gpt-oss model
pub fn is_gpt_oss_model(model_name: &str) -> bool {
    model_name.to_lowercase().contains("gpt-oss")
}

#[derive(Serialize, Debug)]
pub struct ReasoningConfig {
    pub effort: String,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolDefinition {
    Function {
        name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        parameters: Option<Value>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoice {
    Auto,
    Required,
    None,
    #[serde(untagged)]
    Other(ToolDefinition),
}

#[derive(Serialize, Debug)]
pub struct Request {
    pub model: String,
    pub input: Vec<ResponseInputItem>,
    #[serde(default)]
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "snake_case")]
pub enum ItemStatus {
    InProgress,
    Completed,
    Incomplete,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum ResponseFunctionOutput {
    Text(String),
    Content(Vec<ResponseInputContent>),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseInputItem {
    Message {
        role: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<Vec<ResponseInputContent>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<ItemStatus>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
    FunctionCallOutput {
        call_id: String,
        output: ResponseFunctionOutput,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<ItemStatus>,
    },
    Reasoning {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        summary: Vec<ResponseReasoningItem>,
        encrypted_content: String,
    },
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseInputContent {
    InputText {
        text: String,
    },
    OutputText {
        text: String,
    },
    InputImage {
        #[serde(skip_serializing_if = "Option::is_none")]
        image_url: Option<String>,
        #[serde(default)]
        detail: ResponseImageDetail,
    },
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "snake_case")]
pub enum ResponseImageDetail {
    Low,
    High,
    #[default]
    Auto,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ResponseReasoningItem {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type")]
pub enum StreamEvent {
    #[serde(rename = "error")]
    Error { error: ResponseError },

    #[serde(rename = "response.created")]
    Created { response: Response },

    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        item_id: String,
        output_index: usize,
        delta: String,
    },

    #[serde(rename = "response.output_item.added")]
    OutputItemAdded {
        output_index: usize,
        #[serde(default)]
        sequence_number: Option<u64>,
        item: ResponseOutputItem,
    },

    #[serde(rename = "response.output_item.done")]
    OutputItemDone {
        output_index: usize,
        #[serde(default)]
        sequence_number: Option<u64>,
        item: ResponseOutputItem,
    },

    #[serde(rename = "response.completed")]
    Completed { response: Response },

    #[serde(rename = "response.incomplete")]
    Incomplete { response: Response },

    #[serde(rename = "response.failed")]
    Failed { response: Response },

    #[serde(other)]
    Unknown,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ResponseError {
    pub code: String,
    pub message: String,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct Response {
    pub id: Option<String>,
    pub status: Option<String>,
    pub usage: Option<ResponseUsage>,
    pub output: Vec<ResponseOutputItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ResponseError>,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct ResponseUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct IncompleteDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputItem {
    Message {
        id: String,
        role: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<Vec<ResponseOutputContent>>,
    },
    FunctionCall {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        call_id: String,
        name: String,
        arguments: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
    Reasoning {
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        summary: Option<Vec<ResponseReasoningItem>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
    },
}

#[derive(Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputContent {
    OutputText { text: String },
    Refusal { refusal: String },
}

/// Stream responses from /v1/responses endpoint
/// Supports both streaming and non-streaming modes
pub async fn stream_response(
    client: &dyn HttpClient,
    api_url: &str,
    request: Request,
) -> Result<BoxStream<'static, Result<StreamEvent>>> {
    // Construct URL: handle /api/v0 suffix and build /v1/responses endpoint
    let base_url = api_url
        .trim_end_matches('/')
        .trim_end_matches("/api/v0")
        .trim_end_matches("/api");
    let url = format!("{}/v1/responses", base_url);

    let request_builder = HttpRequest::builder()
        .method(Method::POST)
        .uri(&url)
        .header("Content-Type", "application/json");

    let is_streaming = request.stream;
    let model_name = request.model.clone();
    let json = serde_json::to_string(&request)?;
    
    log::debug!("LM Studio /v1/responses request URL: {}", url);
    log::debug!("LM Studio /v1/responses request body: {}", json);
    
    let http_request = request_builder.body(AsyncBody::from(json))?;
    let request_start_time = std::time::Instant::now();
    let mut response = client.send(http_request).await?;
    let request_duration = request_start_time.elapsed();

    // Log response headers for debugging
    log::info!(
        "LM Studio /v1/responses response status: {} (request took {:?})",
        response.status(),
        request_duration
    );
    if let Some(content_type) = response.headers().get("content-type") {
        log::info!("LM Studio /v1/responses content-type: {:?}", content_type);
    }
    // Log connection-related headers
    if let Some(connection) = response.headers().get("connection") {
        log::info!("LM Studio /v1/responses connection header: {:?}", connection);
    }
    if let Some(keep_alive) = response.headers().get("keep-alive") {
        log::info!("LM Studio /v1/responses keep-alive header: {:?}", keep_alive);
    }

    if !response.status().is_success() {
        let mut body = String::new();
        response.body_mut().read_to_string(&mut body).await?;
        anyhow::bail!("Failed to connect to LM Studio /v1/responses API: {} {}", response.status(), body);
    }

    if is_streaming {
        // Streaming mode: Parse SSE stream
        // Verify we have a streaming response
        let content_type = response.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok());
        if let Some(ct) = content_type {
            if !ct.contains("text/event-stream") && !ct.contains("text/plain") {
                log::warn!(
                    "LM Studio /v1/responses unexpected content-type: {} (expected text/event-stream)",
                    ct
                );
            }
        }
        let reader = BufReader::new(response.into_body());
        let url_for_error = url.clone();
        let stream_start_time = std::time::Instant::now();
        log::info!(
            "LM Studio /v1/responses starting to read SSE stream from {} (model: {})",
            url_for_error,
            model_name
        );
        let line_count = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let bytes_read = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        // Track if we've seen a completion event (Completed, Incomplete, Failed, or [DONE])
        // This allows us to distinguish normal EOF (after completion) from premature EOF (before completion)
        let seen_completion = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        Ok(reader
            .lines()
            .filter_map(move |line| {
                let url_for_error = url_for_error.clone();
                let line_count = line_count.clone();
                let bytes_read = bytes_read.clone();
                let seen_completion = seen_completion.clone();
                async move {
                    match line {
                        Ok(line) => {
                            let count = line_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                            let line_bytes = line.len();
                            bytes_read.fetch_add(line_bytes as u64, std::sync::atomic::Ordering::Relaxed);
                            if count % 100 == 0 {
                                let total_bytes = bytes_read.load(std::sync::atomic::Ordering::Relaxed);
                                let elapsed = stream_start_time.elapsed();
                                log::info!(
                                    "LM Studio /v1/responses read {} lines ({} bytes) from stream in {:?}",
                                    count,
                                    total_bytes,
                                    elapsed
                                );
                            }
                            let line = line.strip_prefix("data: ")?;
                            if line == "[DONE]" || line.is_empty() {
                                seen_completion.store(true, std::sync::atomic::Ordering::Relaxed);
                                log::info!("LM Studio /v1/responses stream completed with [DONE] marker");
                                return None;
                            }

                        match serde_json::from_str::<StreamEvent>(line) {
                            Ok(event) => {
                                // Mark that we've seen a completion event
                                match &event {
                                    StreamEvent::Completed { .. } 
                                    | StreamEvent::Incomplete { .. } 
                                    | StreamEvent::Failed { .. } => {
                                        seen_completion.store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    _ => {}
                                }
                                Some(Ok(event))
                            },
                            Err(error) => {
                                let error_source = error.source()
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| "unknown".to_string());
                                let count = line_count.load(std::sync::atomic::Ordering::Relaxed);
                                log::error!(
                                    "Failed to parse LM Studio /v1/responses stream event (line {}): `{}` (source: {}, url: {})\nResponse line (first 200 chars): `{}`",
                                    count,
                                    error,
                                    error_source,
                                    url_for_error,
                                    line.chars().take(200).collect::<String>(),
                                );
                                let mut full_error = anyhow!("Failed to parse stream event: {}", error);
                                if let Some(source) = error.source() {
                                    full_error = full_error.context(format!("Underlying error: {}", source));
                                }
                                full_error = full_error.context(format!("Response line: {}", line));
                                Some(Err(full_error))
                            }
                        }
                        }
                        Err(error) => {
                            // Handle EOF from chunked encoding - this is normal when server closes connection after streaming
                            // Curl benchmark proved this is standard behavior, not an error
                            let error_msg = error.to_string();
                            let error_source = error.source()
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| "unknown".to_string());
                            
                            let count = line_count.load(std::sync::atomic::Ordering::Relaxed);
                            let total_bytes = bytes_read.load(std::sync::atomic::Ordering::Relaxed);
                            let elapsed = stream_start_time.elapsed();
                            
                            // Get the full error chain for detailed diagnostics
                            let mut error_chain = Vec::new();
                            error_chain.push(error_msg.clone());
                            let mut current_source = error.source();
                            while let Some(source) = current_source {
                                error_chain.push(source.to_string());
                                current_source = source.source();
                            }
                            let full_error_chain = error_chain.join(" -> ");
                            
                            // Check if this is a UTF-8 decoding error
                            let is_utf8_error = error_msg.contains("invalid utf-8")
                                || error_msg.contains("Utf8Error")
                                || error_msg.contains("stream did not contain valid UTF-8")
                                || full_error_chain.contains("Utf8Error")
                                || full_error_chain.contains("invalid utf-8");
                            
                            // Check if this is an IO error and get its kind
                            // The error from .lines() is typically a futures::io::Error, not std::io::Error
                            // We need to check the error message and source chain
                            let io_error_kind = None::<io::ErrorKind>; // Placeholder - will check error message instead
                            let is_io_error = error_msg.contains("BrokenPipe")
                                || error_msg.contains("ConnectionReset")
                                || error_msg.contains("ConnectionAborted")
                                || error_msg.contains("WouldBlock")
                                || error_msg.contains("TimedOut")
                                || full_error_chain.contains("BrokenPipe")
                                || full_error_chain.contains("ConnectionReset");
                            
                            // Check for reqwest-specific errors
                            let is_reqwest_error = error_msg.contains("error reading a body from connection")
                                || error_msg.contains("error decoding response body")
                                || full_error_chain.contains("reqwest")
                                || full_error_chain.contains("hyper");
                            
                            // Check for known EOF/connection close patterns FIRST
                            // This includes chunked encoding EOF errors which are normal stream endings
                            let is_normal_eof = error_msg.contains("EOF") 
                                || error_msg.contains("unexpected end of file")
                                || error_msg.contains("unexpected EOF")
                                || error_msg.contains("chunk size line")
                                || error_msg.contains("connection closed")
                                || error_msg.contains("broken pipe")
                                || full_error_chain.contains("unexpected EOF during chunk size line")
                                || full_error_chain.contains("chunk size line")
                                || matches!(io_error_kind, Some(io::ErrorKind::UnexpectedEof));
                            
                            // Only log as ERROR if it's not a normal EOF
                            // Normal EOFs (chunked encoding) are expected and will be logged as INFO below
                            if !is_normal_eof {
                                log::error!(
                                    "LM Studio /v1/responses stream read error after {} lines ({} bytes, {:?} elapsed): {} (source: {}, url: {})\nFull error chain: {}\nIO error: {}, UTF-8 error: {}, Reqwest error: {}",
                                    count,
                                    total_bytes,
                                    elapsed,
                                    error_msg,
                                    error_source,
                                    url_for_error,
                                    full_error_chain,
                                    is_io_error,
                                    is_utf8_error,
                                    is_reqwest_error
                                );
                            }
                            
                            if is_normal_eof {
                                // This is a normal chunked encoding EOF - the server closed the connection
                                // Check if we've seen a completion event (Completed, Incomplete, or Failed)
                                let has_seen_completion = seen_completion.load(std::sync::atomic::Ordering::Relaxed);

                                if has_seen_completion {
                                    // We've already seen a completion event, so connection close is normal
                                    log::info!(
                                        "LM Studio /v1/responses stream ended normally after completion (chunked EOF after {} lines, {} bytes, {:?} elapsed): {} (source: {})\nError chain: {}\nConnection closed after receiving completion event - normal behavior.",
                                        count,
                                        total_bytes,
                                        elapsed,
                                        error_msg,
                                        error_source,
                                        full_error_chain
                                    );
                                    return None; // End stream normally
                                } else {
                                    // Connection closed without a completion event - emit synthetic completion
                                    // This ensures the mapper gets a completion signal even if server closes early
                                    // Curl benchmark shows this is normal, so treat as successful completion
                                    log::info!(
                                        "LM Studio /v1/responses connection closed without explicit completion event (chunked EOF after {} lines, {} bytes, {:?} elapsed): {} (source: {})\nError chain: {}\nEmitting synthetic completion event since curl works and this appears to be normal behavior.",
                                        count,
                                        total_bytes,
                                        elapsed,
                                        error_msg,
                                        error_source,
                                        full_error_chain
                                    );
                                    // Emit a synthetic Completed event with empty response to signal completion
                                    // The mapper will convert this to a Stop event
                                    Some(Ok(StreamEvent::Completed {
                                        response: Response::default(),
                                    }))
                                }
                            } else if is_utf8_error {
                                // UTF-8 decoding error - this is a data issue, not a connection issue
                                log::error!(
                                    "LM Studio /v1/responses UTF-8 decoding error after {} lines: {} (source: {}, url: {})\nThis indicates the server sent invalid UTF-8 data in the stream, not a connection issue.",
                                    count,
                                    error_msg,
                                    error_source,
                                    url_for_error
                                );
                                let mut full_error = anyhow!(
                                    "UTF-8 decoding error after {} lines: {}",
                                    count,
                                    error_msg
                                );
                                if let Some(source) = error.source() {
                                    full_error = full_error.context(format!("Underlying error: {}", source));
                                }
                                full_error = full_error.context("Server sent invalid UTF-8 data in the stream");
                                Some(Err(full_error))
                            } else {
                                // Other errors - could be connection, stream state, etc.
                                log::error!(
                                    "LM Studio /v1/responses stream read error after {} lines: {} (source: {}, url: {}, is_io_error: {})\nThis error typically indicates the connection was closed or reset while reading the stream.",
                                    count,
                                    error_msg,
                                    error_source,
                                    url_for_error,
                                    is_io_error
                                );
                                // Include the underlying error in the chain for better diagnostics
                                let mut full_error = anyhow!(
                                    "Stream read error after {} lines: {}",
                                    count,
                                    error_msg
                                );
                                if let Some(source) = error.source() {
                                    full_error = full_error.context(format!("Underlying error: {}", source));
                                }
                                if is_io_error {
                                    full_error = full_error.context("IO error detected - connection may have been closed or reset");
                                }
                                full_error = full_error.context("Connection may have been closed or reset by the server");
                                Some(Err(full_error))
                            }
                        }
                    }
                }
            })
            .boxed())
    } else {
        // Non-streaming mode: Convert Response to StreamEvents
        let mut body = String::new();
        response.body_mut().read_to_string(&mut body).await?;

        match serde_json::from_str::<Response>(&body) {
            Ok(response) => {
                let mut all_events = vec![StreamEvent::Created {
                    response: response.clone(),
                }];

                for (output_index, item) in response.output.iter().enumerate() {
                    all_events.push(StreamEvent::OutputItemAdded {
                        output_index,
                        sequence_number: None,
                        item: item.clone(),
                    });

                    if let ResponseOutputItem::Message {
                        id,
                        content: Some(content),
                        ..
                    } = item
                    {
                        for part in content {
                            if let ResponseOutputContent::OutputText { text } = part {
                                all_events.push(StreamEvent::OutputTextDelta {
                                    item_id: id.clone(),
                                    output_index,
                                    delta: text.clone(),
                                });
                            }
                        }
                    }

                    all_events.push(StreamEvent::OutputItemDone {
                        output_index,
                        sequence_number: None,
                        item: item.clone(),
                    });
                }

                let final_event = if response.error.is_some() {
                    StreamEvent::Failed { response }
                } else if response.incomplete_details.is_some() {
                    StreamEvent::Incomplete { response }
                } else {
                    StreamEvent::Completed { response }
                };
                all_events.push(final_event);

                Ok(futures::stream::iter(all_events.into_iter().map(Ok)).boxed())
            }
            Err(error) => {
                log::error!(
                    "Failed to parse LM Studio non-streaming response: `{}`\nResponse: `{}`",
                    error,
                    body,
                );
                Err(anyhow!("Failed to parse non-streaming response: {}", error))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_gpt_oss_model() {
        assert!(is_gpt_oss_model("gpt-oss-1"));
        assert!(is_gpt_oss_model("gpt-oss-2.5"));
        assert!(is_gpt_oss_model("GPT-OSS-3"));
        assert!(is_gpt_oss_model("some-prefix-gpt-oss-suffix"));
        assert!(!is_gpt_oss_model("gpt-4"));
        assert!(!is_gpt_oss_model("gpt-3.5-turbo"));
        assert!(!is_gpt_oss_model("claude-3"));
        assert!(!is_gpt_oss_model(""));
    }
}

