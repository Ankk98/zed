// Harmony Adapter - Provider-agnostic Harmony format handling for gpt-oss models
//
// This module provides a clean abstraction for handling Harmony format across
// any LLM provider (LM Studio, Ollama, vLLM, etc.)
//
// Architecture:
// 1. HarmonyConfig - per-model configuration (auto-detect or manual)
// 2. HarmonyRequestTransformer - converts LanguageModelRequest to Harmony format
// 3. HarmonyResponseParser - parses streaming Harmony responses back to events
// 4. HarmonyAdapter - wraps any LanguageModel to add Harmony support

use anyhow::Result;
use crate::{
    LanguageModelCompletionEvent, LanguageModelRequest, LanguageModelToolUse,
    MessageContent, ReasoningLevel, Role,
};
use openai_harmony::chat::{
    Author, Content, Conversation, DeveloperContent, Message, Role as HarmonyRole, 
    SystemContent, ToolDescription,
};
use openai_harmony::{HarmonyEncoding, HarmonyEncodingName, load_harmony_encoding};
use serde_json::Value as JsonValue;
use std::str::FromStr;

/// Configuration for Harmony format handling
#[derive(Debug, Clone)]
pub struct HarmonyConfig {
    /// How to detect if a model uses Harmony format
    pub detection_mode: HarmonyDetectionMode,
    /// Reasoning effort level
    pub reasoning_level: ReasoningLevel,
    /// Whether to auto-drop analysis (reasoning) content from previous turns
    /// Set to false when tool calls are in progress
    pub auto_drop_analysis: bool,
}

impl Default for HarmonyConfig {
    fn default() -> Self {
        Self {
            detection_mode: HarmonyDetectionMode::AutoDetect,
            reasoning_level: ReasoningLevel::Medium,
            auto_drop_analysis: true,
        }
    }
}

/// How to detect if a model uses Harmony format
#[derive(Debug, Clone, Default)]
pub enum HarmonyDetectionMode {
    /// Auto-detect based on model name containing "gpt-oss"
    #[default]
    AutoDetect,
    /// Always use Harmony format
    Always,
    /// Never use Harmony format (provider handles it)
    Never,
}

/// Checks if a model should use Harmony format based on its name
pub fn should_use_harmony(model_name: &str, config: &HarmonyConfig) -> bool {
    match config.detection_mode {
        HarmonyDetectionMode::Always => true,
        HarmonyDetectionMode::Never => false,
        HarmonyDetectionMode::AutoDetect => {
            let name_lower = model_name.to_lowercase();
            name_lower.contains("gpt-oss")
        }
    }
}

/// Transforms a Zed LanguageModelRequest into Harmony format
pub struct HarmonyRequestTransformer {
    encoder: HarmonyEncoding,
}

impl HarmonyRequestTransformer {
    pub fn new() -> Result<Self> {
        let encoder = load_harmony_encoding(HarmonyEncodingName::HarmonyGptOss)?;
        Ok(Self { encoder })
    }

    /// Transform a request to Harmony-formatted text
    ///
    /// This handles:
    /// - System messages → Harmony System + Developer messages
    /// - User messages → Harmony User messages  
    /// - Assistant messages with tool use → Harmony tool call format
    /// - Tool results → Harmony tool response format
    pub fn transform(
        &self,
        request: &LanguageModelRequest,
        config: &HarmonyConfig,
    ) -> Result<String> {
        let mut messages = Vec::new();

        // 1. Create Harmony System message with reasoning effort
        let harmony_effort = match config.reasoning_level {
            ReasoningLevel::Low => openai_harmony::chat::ReasoningEffort::Low,
            ReasoningLevel::Medium => openai_harmony::chat::ReasoningEffort::Medium,
            ReasoningLevel::High => openai_harmony::chat::ReasoningEffort::High,
        };

        let system_content = SystemContent::new().with_reasoning_effort(harmony_effort);
        messages.push(Message::from_role_and_content(
            HarmonyRole::System,
            system_content,
        ));

        // 2. Collect all system instructions for Developer message
        let mut developer_instructions = Vec::new();
        let mut tool_descriptions = Vec::new();

        // Add EXPLICIT tool call protocol instructions at the TOP
        if !request.tools.is_empty() {
            developer_instructions.push(
                "# Harmony Tool Call Protocol\n\
                \n\
                When calling a tool, you MUST follow these three rules strictly:\n\
                1. Recipient MUST be in the start tag: <|start|>assistant to=functions.TOOL_NAME\n\
                2. Channel MUST be 'commentary': <|channel|>commentary\n\
                3. Content MUST be JSON: <|constrain|>json<|message|>{\"args\":...}\n\
                \n\
                CORRECT EXAMPLE:\n\
                <|start|>assistant to=functions.read_file<|channel|>commentary<|constrain|>json<|message|>{\"path\":\"src/main.rs\"}<|call|>\n\
                \n\
                INCORRECT (DO NOT DO THIS):\n\
                <|channel|>analysis to=functions.read_file ... (Recipient is in wrong place, channel is wrong)".to_string()
            );
        }

        for message in &request.messages {
            if message.role == Role::System {
                for content in &message.content {
                    if let MessageContent::Text(text) = content {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() && !Self::is_harmony_formatted(trimmed) {
                            developer_instructions.push(trimmed.to_string());
                        }
                    }
                }
            }
        }

        // 3. Convert tools to Harmony ToolDescription format
        for tool in &request.tools {
            tool_descriptions.push(ToolDescription::new(
                &tool.name,
                &tool.description,
                Some(tool.input_schema.clone()),
            ));
        }

        // 4. Create Developer message with instructions and tools
        if !developer_instructions.is_empty() || !tool_descriptions.is_empty() {
            let mut dev_content = DeveloperContent::new();
            
            if !developer_instructions.is_empty() {
                // Ensure our high-priority instructions are first
                dev_content = dev_content.with_instructions(developer_instructions.join("\n\n"));
            }
            
            if !tool_descriptions.is_empty() {
                dev_content = dev_content.with_function_tools(tool_descriptions);
            }

            messages.push(Message::from_role_and_content(
                HarmonyRole::Developer,
                dev_content,
            ));
        }

        // 5. Convert conversation messages (non-System)
        for message in &request.messages {
            if message.role == Role::System {
                continue; // Already handled above
            }

            self.convert_message(message, &mut messages)?;
        }

        // 6. Render the conversation for completion
        let conversation = Conversation::from_messages(messages);
        let tokens = self.encoder.render_conversation_for_completion(
            &conversation,
            HarmonyRole::Assistant,
            None,
        )?;

        let text = self.encoder.tokenizer().decode_utf8(&tokens)?;
        Ok(text)
    }

    /// Convert a single Zed message to Harmony message(s)
    fn convert_message(
        &self,
        message: &crate::LanguageModelRequestMessage,
        output: &mut Vec<Message>,
    ) -> Result<()> {
        match message.role {
            Role::User => {
                // User messages may contain tool results
                let mut text_parts = Vec::new();
                let mut tool_results = Vec::new();

                for content in &message.content {
                    match content {
                        MessageContent::Text(text) => {
                            text_parts.push(text.clone());
                        }
                        MessageContent::ToolResult(result) => {
                            tool_results.push(result.clone());
                        }
                        _ => {}
                    }
                }

                // Add tool result messages BEFORE user text
                for result in tool_results {
                    let result_text = match &result.content {
                        crate::LanguageModelToolResultContent::Text(t) => t.to_string(),
                        crate::LanguageModelToolResultContent::Image(_) => "[Image]".to_string(),
                    };

                    // Format: <|start|>functions.{name} to=assistant<|channel|>commentary<|message|>{result}<|end|>
                    let tool_author = Author::new(
                        HarmonyRole::Tool,
                        &format!("functions.{}", result.tool_name),
                    );

                    output.push(Message {
                        author: tool_author,
                        recipient: Some("assistant".to_string()),
                        content: vec![Content::from(result_text)],
                        channel: Some("commentary".to_string()),
                        content_type: None,
                    });
                }

                // Add user text
                if !text_parts.is_empty() {
                    let text = text_parts.join("\n\n");
                    output.push(Message::from_role_and_content(HarmonyRole::User, text));
                }
            }

            Role::Assistant => {
                // Assistant messages may contain thinking and tool uses
                let mut thinking_text = String::new();
                let mut response_text = String::new();
                let mut tool_uses = Vec::new();

                for content in &message.content {
                    match content {
                        MessageContent::Text(text) => {
                            response_text.push_str(text);
                        }
                        MessageContent::Thinking { text, .. } => {
                            thinking_text.push_str(text);
                        }
                        MessageContent::ToolUse(tool_use) => {
                            tool_uses.push(tool_use.clone());
                        }
                        _ => {}
                    }
                }

                // Add thinking/analysis message if present
                if !thinking_text.is_empty() {
                    output.push(
                        Message::from_role_and_content(HarmonyRole::Assistant, thinking_text)
                            .with_channel("analysis"),
                    );
                }

                // Add response text if present
                if !response_text.is_empty() {
                    let channel = if tool_uses.is_empty() { "final" } else { "commentary" };
                    output.push(
                        Message::from_role_and_content(HarmonyRole::Assistant, response_text)
                            .with_channel(channel),
                    );
                }

                // Add tool calls
                for tool_use in tool_uses {
                    let args_json = serde_json::to_string(&tool_use.input).unwrap_or_default();
                    
                    output.push(
                        Message::from_role_and_content(HarmonyRole::Assistant, args_json)
                            .with_channel("commentary")
                            .with_recipient(&format!("functions.{}", tool_use.name))
                            .with_content_type("<|constrain|>json"),
                    );
                }
            }

            Role::System => {}
        }

        Ok(())
    }

    fn is_harmony_formatted(text: &str) -> bool {
        text.contains("<|start|>") || 
        text.contains("<|end|>") || 
        text.contains("<|channel|>") || 
        text.contains("<|message|>")
    }
}

/// Parses Harmony-formatted responses into Zed events
pub struct HarmonyResponseParser {
    encoder: HarmonyEncoding,
    buffer: String,
}

impl HarmonyResponseParser {
    pub fn new() -> Result<Self> {
        let encoder = load_harmony_encoding(HarmonyEncodingName::HarmonyGptOss)?;
        Ok(Self {
            encoder,
            buffer: String::new(),
        })
    }

    /// Accumulate streaming content
    pub fn push(&mut self, text: &str) {
        self.buffer.push_str(text);
    }

    /// Parse the accumulated buffer into events
    pub fn parse(&self) -> Result<HarmonyParseResult> {
        if self.buffer.is_empty() {
            return Ok(HarmonyParseResult {
                events: vec![],
                has_tool_calls: false,
            });
        }

        // Check if this looks like Harmony format
        if !self.buffer.contains("<|") {
            return Ok(HarmonyParseResult {
                events: vec![LanguageModelCompletionEvent::Text(self.buffer.clone())],
                has_tool_calls: false,
            });
        }

        // 1. Try standard Harmony parse first with strict: false
        let tokens = self.encoder.tokenizer().encode_with_special_tokens(&self.buffer);
        let options = openai_harmony::ParseOptions { strict: false };
        let parse_result = self.encoder.parse_messages_from_completion_tokens_with_options(
            tokens.iter().copied(),
            Some(HarmonyRole::Assistant),
            options,
        );

        match parse_result {
            Ok(messages) => self.process_messages(messages),
            Err(e) => {
                // 2. Fallback: If standard parse fails, it's often due to misplaced header tokens like 
                // "analysis to=functions.read_file". We'll try a more lenient segmented parse.
                log::warn!("Standard Harmony parse failed: {}. Attempting resilient fallback.", e);
                self.resilient_parse()
            }
        }
    }

    fn process_messages(&self, messages: Vec<Message>) -> Result<HarmonyParseResult> {
        let mut events = Vec::new();
        let mut has_tool_calls = false;
        let mut tool_call_counter = 0u64;

        for message in messages {
            for content in &message.content {
                if let Content::Text(text_content) = content {
                    // Check if this is a tool call
                    if let Some(recipient) = &message.recipient {
                        if recipient != "assistant" {
                            has_tool_calls = true;
                            tool_call_counter += 1;

                            let tool_name = recipient.strip_prefix("functions.")
                                .unwrap_or(recipient);

                            if let Ok(input) = JsonValue::from_str(&text_content.text) {
                                events.push(LanguageModelCompletionEvent::ToolUse(
                                    LanguageModelToolUse {
                                        id: format!("harmony_{}_{}", tool_name, tool_call_counter).into(),
                                        name: tool_name.to_string().into(),
                                        is_input_complete: true,
                                        input,
                                        raw_input: text_content.text.clone(),
                                        thought_signature: None,
                                    },
                                ));
                            }
                            continue;
                        }
                    }

                    // Regular content - check channel
                    match message.channel.as_deref() {
                        Some("analysis") => {
                            events.push(LanguageModelCompletionEvent::Thinking {
                                text: text_content.text.clone(),
                                signature: None,
                            });
                        }
                        _ => {
                            events.push(LanguageModelCompletionEvent::Text(
                                text_content.text.clone(),
                            ));
                        }
                    }
                }
            }
        }

        // Ensure at least one event
        if events.is_empty() && !self.buffer.is_empty() {
            events.push(LanguageModelCompletionEvent::Text(self.buffer.clone()));
        }

        Ok(HarmonyParseResult {
            events,
            has_tool_calls,
        })
    }

    /// A more resilient parser that handles common gpt-oss misformatting
    fn resilient_parse(&self) -> Result<HarmonyParseResult> {
        // Split by start tag to handle messages individually
        let segments: Vec<&str> = self.buffer.split("<|start|>").collect();
        let mut events = Vec::new();
        let mut has_tool_calls = false;
        let mut tool_call_counter = 0u64;

        for segment in segments {
            if segment.is_empty() { continue; }
            
            // Try to extract content between <|message|> and <|end|> or <|call|>
            let msg_start = segment.find("<|message|>");
            let msg_end = segment.find("<|end|>").or_else(|| segment.find("<|call|>"));
            
            if let (Some(start), Some(end)) = (msg_start, msg_end) {
                let text = segment[start + 11..end].to_string();
                let header = &segment[..start];
                
                // Heuristic for channel and recipient
                let is_analysis = header.contains("analysis");
                let recipient = if let Some(to_pos) = header.find("to=") {
                    let to_part = &header[to_pos + 3..];
                    let end_pos = to_part.find(' ').unwrap_or(to_part.len());
                    Some(&to_part[..end_pos])
                } else {
                    None
                };

                if let Some(recipient) = recipient {
                    if recipient != "assistant" {
                        has_tool_calls = true;
                        tool_call_counter += 1;
                        let tool_name = recipient.strip_prefix("functions.").unwrap_or(recipient);
                        
                        if let Ok(input) = JsonValue::from_str(&text) {
                            events.push(LanguageModelCompletionEvent::ToolUse(
                                LanguageModelToolUse {
                                    id: format!("harmony_{}_{}", tool_name, tool_call_counter).into(),
                                    name: tool_name.to_string().into(),
                                    is_input_complete: true,
                                    input,
                                    raw_input: text,
                                    thought_signature: None,
                                },
                            ));
                            continue;
                        }
                    }
                }

                if is_analysis {
                    events.push(LanguageModelCompletionEvent::Thinking {
                        text,
                        signature: None,
                    });
                } else {
                    events.push(LanguageModelCompletionEvent::Text(text));
                }
            }
        }

        if events.is_empty() {
             events.push(LanguageModelCompletionEvent::Text(self.buffer.clone()));
        }

        Ok(HarmonyParseResult {
            events,
            has_tool_calls,
        })
    }

    /// Clear the buffer
    pub fn clear(&mut self) {
        self.buffer.clear();
    }
}

/// Result of parsing Harmony response
pub struct HarmonyParseResult {
    pub events: Vec<LanguageModelCompletionEvent>,
    pub has_tool_calls: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_use_harmony() {
        let config = HarmonyConfig::default();
        
        assert!(should_use_harmony("gpt-oss-20b", &config));
        assert!(should_use_harmony("openai/gpt-oss-120b", &config));
        assert!(!should_use_harmony("llama-3", &config));
        assert!(!should_use_harmony("gpt-4", &config));
    }

    #[test]
    fn test_detection_modes() {
        let always = HarmonyConfig {
            detection_mode: HarmonyDetectionMode::Always,
            ..Default::default()
        };
        let never = HarmonyConfig {
            detection_mode: HarmonyDetectionMode::Never,
            ..Default::default()
        };

        assert!(should_use_harmony("llama-3", &always));
        assert!(!should_use_harmony("gpt-oss-20b", &never));
    }
}
