use serde::Deserialize;
use serde_json::Value;

/// A raw line from a Claude Code JSONL session file.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum RawMessage {
    #[serde(rename = "user")]
    User {
        message: MessageBody,
        timestamp: String,
        uuid: String,
        #[serde(default)]
        #[serde(rename = "isMeta")]
        is_meta: bool,
        #[serde(rename = "sessionId")]
        session_id: Option<String>,
    },
    #[serde(rename = "assistant")]
    Assistant {
        message: AssistantMessageBody,
        timestamp: String,
        uuid: String,
        #[serde(rename = "sessionId")]
        session_id: Option<String>,
    },
    #[serde(rename = "progress")]
    Progress {},
    #[serde(rename = "system")]
    System {},
    #[serde(rename = "file-history-snapshot")]
    FileHistorySnapshot {},
}

#[derive(Debug, Deserialize)]
pub struct MessageBody {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Deserialize)]
pub struct AssistantMessageBody {
    pub role: String,
    pub content: Value,
    #[allow(dead_code)]
    pub model: Option<String>,
}

/// A cleaned, displayable message extracted from JSONL.
#[derive(Debug, Clone)]
pub struct ParsedMessage {
    pub role: String,
    pub text: String,
    pub timestamp: String,
    pub line_number: usize,
}

/// Parse a single JSONL line into a ParsedMessage, if it contains displayable content.
pub fn parse_line(line: &str, line_number: usize) -> Option<ParsedMessage> {
    let raw: RawMessage = serde_json::from_str(line).ok()?;
    match raw {
        RawMessage::User { message, timestamp, is_meta, .. } => {
            if is_meta {
                return None;
            }
            let text = extract_user_text(&message.content)?;
            if text.trim_start().starts_with("<command-name>") || text.trim().is_empty() {
                return None;
            }
            Some(ParsedMessage {
                role: "user".to_string(),
                text,
                timestamp,
                line_number,
            })
        }
        RawMessage::Assistant { message, timestamp, .. } => {
            let text = extract_assistant_text(&message.content)?;
            if text.trim().is_empty() {
                return None;
            }
            Some(ParsedMessage {
                role: "assistant".to_string(),
                text,
                timestamp,
                line_number,
            })
        }
        _ => None,
    }
}

fn extract_user_text(content: &Value) -> Option<String> {
    match content {
        Value::String(s) => Some(s.clone()),
        Value::Array(arr) => {
            let texts: Vec<String> = arr.iter().filter_map(|block| {
                if block.get("type")?.as_str()? == "text" {
                    block.get("text")?.as_str().map(|s| s.to_string())
                } else {
                    None
                }
            }).collect();
            if texts.is_empty() { None } else { Some(texts.join("\n")) }
        }
        _ => None,
    }
}

fn extract_assistant_text(content: &Value) -> Option<String> {
    match content {
        Value::Array(arr) => {
            let texts: Vec<String> = arr.iter().filter_map(|block| {
                if block.get("type")?.as_str()? == "text" {
                    block.get("text")?.as_str().map(|s| s.to_string())
                } else {
                    None
                }
            }).collect();
            if texts.is_empty() { None } else { Some(texts.join("\n")) }
        }
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

pub fn parse_session(content: &str) -> Vec<ParsedMessage> {
    content
        .lines()
        .enumerate()
        .filter_map(|(i, line)| parse_line(line, i + 1))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_user_message() {
        let line = r#"{"type":"user","message":{"role":"user","content":"How do I test this?"},"timestamp":"2026-03-11T22:27:28.324Z","uuid":"abc-123","sessionId":"sess-1","isMeta":false}"#;
        let msg = parse_line(line, 1).unwrap();
        assert_eq!(msg.role, "user");
        assert_eq!(msg.text, "How do I test this?");
        assert_eq!(msg.timestamp, "2026-03-11T22:27:28.324Z");
    }

    #[test]
    fn test_skip_meta_message() {
        let line = r#"{"type":"user","message":{"role":"user","content":"meta stuff"},"timestamp":"2026-03-11T22:27:28.324Z","uuid":"abc-123","sessionId":"sess-1","isMeta":true}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_skip_command_message() {
        let line = r#"{"type":"user","message":{"role":"user","content":"<command-name>/clear</command-name>"},"timestamp":"2026-03-11T22:27:28.324Z","uuid":"abc-123","sessionId":"sess-1","isMeta":false}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_parse_assistant_text_block() {
        let line = r#"{"type":"assistant","message":{"role":"assistant","model":"claude-opus-4-6","type":"message","content":[{"type":"text","text":"Here is the answer."}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:28:00.000Z","uuid":"def-456","sessionId":"sess-1"}"#;
        let msg = parse_line(line, 2).unwrap();
        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.text, "Here is the answer.");
    }

    #[test]
    fn test_skip_assistant_tool_use_only() {
        let line = r#"{"type":"assistant","message":{"role":"assistant","model":"claude-opus-4-6","type":"message","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{}}],"stop_reason":"tool_use","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:28:00.000Z","uuid":"def-456","sessionId":"sess-1"}"#;
        assert!(parse_line(line, 2).is_none());
    }

    #[test]
    fn test_skip_progress() {
        let line = r#"{"type":"progress","data":{"type":"hook_progress"}}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_skip_file_history_snapshot() {
        let line = r#"{"type":"file-history-snapshot","messageId":"abc","snapshot":{}}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_parse_session_filters_correctly() {
        let content = [
            r#"{"type":"progress","data":{}}"#,
            r#"{"type":"user","message":{"role":"user","content":"Hello"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"tool_use","id":"t","name":"Bash","input":{}}],"stop_reason":"tool_use","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:01.000Z","uuid":"a1","sessionId":"s1"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"text","text":"Hi there!"}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:02.000Z","uuid":"a2","sessionId":"s1"}"#,
        ].join("\n");
        let msgs = parse_session(&content);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].text, "Hello");
        assert_eq!(msgs[1].text, "Hi there!");
    }
}
