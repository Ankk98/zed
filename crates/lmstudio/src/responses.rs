use anyhow::{Result, anyhow};
use futures::{AsyncBufReadExt, AsyncReadExt, StreamExt, io::BufReader, stream::BoxStream};
use http_client::{AsyncBody, HttpClient, Method, http};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Check if a model name indicates it's a gpt-oss model
pub fn is_gpt_oss_model(model_name: &str) -> bool {
    model_name.to_lowercase().contains("gpt-oss")
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Clone)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
}

impl From<&str> for ReasoningEffort {
    fn from(value: &str) -> Self {
        match value.to_lowercase().as_str() {
            "low" => Self::Low,
            "high" => Self::High,
            _ => Self::Medium,
        }
    }
}

impl From<ReasoningEffort> for String {
    fn from(value: ReasoningEffort) -> Self {
        match value {
            ReasoningEffort::Low => "low".to_string(),
            ReasoningEffort::Medium => "medium".to_string(),
            ReasoningEffort::High => "high".to_string(),
        }
    }
}

#[derive(Serialize, Debug, PartialEq, Clone)]
pub struct ReasoningConfig {
    pub effort: String,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolDefinition {
    Function {
        function: FunctionDefinition,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    // LM Studio's /v1/responses endpoint requires parameters to always be present
    pub parameters: Value,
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
pub struct ResponseRequest {
    pub model: String,
    pub input: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub stream: bool,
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

#[derive(Deserialize, Debug, Clone)]
pub struct ResponseReasoningItem {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
}

pub async fn stream_response(
    client: &dyn HttpClient,
    base_url: &str,
    request: ResponseRequest,
) -> Result<BoxStream<'static, Result<StreamEvent>>> {
    let uri = format!("{}/v1/responses", base_url.trim_end_matches('/'));
    let request_builder = http::Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("Content-Type", "application/json");

    let request_json = serde_json::to_string(&request)?;
    // Debug: print the actual request being sent
    eprintln!("LM Studio /v1/responses request: {}", request_json);
    let request = request_builder.body(AsyncBody::from(request_json))?;
    let mut response = client.send(request).await?;

    if !response.status().is_success() {
        let mut body = String::new();
        response.body_mut().read_to_string(&mut body).await?;
        anyhow::bail!(
            "Failed to connect to LM Studio /v1/responses API: {} {}",
            response.status(),
            body,
        );
    }

    let reader = BufReader::new(response.into_body());
    Ok(reader
        .lines()
        .filter_map(|line| async move {
            match line {
                Ok(line) => {
                    let line = line.strip_prefix("data: ")?;
                    if line == "[DONE]" || line.is_empty() {
                        return None;
                    }

                        match serde_json::from_str::<StreamEvent>(line) {
                            Ok(event) => Some(Ok(event)),
                            Err(error) => {
                                eprintln!(
                                    "Failed to parse LM Studio /v1/responses stream event: `{}`\nResponse: `{}`",
                                    error,
                                    line,
                                );
                                Some(Err(anyhow!(error)))
                            }
                        }
                }
                Err(error) => Some(Err(anyhow!(error))),
            }
        })
        .boxed())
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

    #[test]
    fn test_reasoning_effort_from_str() {
        assert!(matches!(ReasoningEffort::from("low"), ReasoningEffort::Low));
        assert!(matches!(ReasoningEffort::from("LOW"), ReasoningEffort::Low));
        assert!(matches!(ReasoningEffort::from("medium"), ReasoningEffort::Medium));
        assert!(matches!(ReasoningEffort::from("MEDIUM"), ReasoningEffort::Medium));
        assert!(matches!(ReasoningEffort::from("high"), ReasoningEffort::High));
        assert!(matches!(ReasoningEffort::from("HIGH"), ReasoningEffort::High));
        assert!(matches!(ReasoningEffort::from("unknown"), ReasoningEffort::Medium));
        assert!(matches!(ReasoningEffort::from(""), ReasoningEffort::Medium));
    }

    #[test]
    fn test_reasoning_effort_to_string() {
        assert_eq!(String::from(ReasoningEffort::Low), "low");
        assert_eq!(String::from(ReasoningEffort::Medium), "medium");
        assert_eq!(String::from(ReasoningEffort::High), "high");
    }

    #[test]
    fn test_response_request_serialization() {
        let request = ResponseRequest {
            model: "gpt-oss-1".to_string(),
            input: "Hello".to_string(),
            previous_response_id: Some("resp_123".to_string()),
            stream: true,
            reasoning: Some(ReasoningConfig {
                effort: "medium".to_string(),
            }),
            tools: vec![],
            tool_choice: None,
            temperature: Some(0.7),
            stop: Some(vec!["stop".to_string()]),
        };

        let json = serde_json::to_string(&request).unwrap();
        assert!(json.contains("\"model\":\"gpt-oss-1\""));
        assert!(json.contains("\"input\":\"Hello\""));
        assert!(json.contains("\"previous_response_id\":\"resp_123\""));
        assert!(json.contains("\"stream\":true"));
        assert!(json.contains("\"reasoning\":{\"effort\":\"medium\"}"));
        assert!(json.contains("\"temperature\":0.7"));
    }

    #[test]
    fn test_response_request_without_optional_fields() {
        let request = ResponseRequest {
            model: "gpt-oss-1".to_string(),
            input: "Hello".to_string(),
            previous_response_id: None,
            stream: false,
            reasoning: None,
            tools: vec![],
            tool_choice: None,
            temperature: None,
            stop: None,
        };

        let json = serde_json::to_string(&request).unwrap();
        assert!(!json.contains("previous_response_id"));
        assert!(!json.contains("reasoning"));
        assert!(!json.contains("temperature"));
        assert!(!json.contains("stop"));
    }

    #[test]
    fn test_response_request_with_tools() {
        let request = ResponseRequest {
            model: "gpt-oss-1".to_string(),
            input: "Hello".to_string(),
            previous_response_id: None,
            stream: true,
            reasoning: None,
            tools: vec![ToolDefinition::Function {
                function: FunctionDefinition {
                    name: "test_function".to_string(),
                    description: Some("Test description".to_string()),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "param1": {
                                "type": "string"
                            }
                        }
                    }),
                },
            }],
            tool_choice: None,
            temperature: None,
            stop: None,
        };

        let json = serde_json::to_string(&request).unwrap();
        println!("Serialized request with tools: {}", json);
        // Verify the tool structure
        assert!(json.contains("\"type\":\"function\""));
        assert!(json.contains("\"function\":"));
        assert!(json.contains("\"name\":\"test_function\""));
        assert!(json.contains("\"description\":\"Test description\""));
        assert!(json.contains("\"parameters\":"));
    }

}

