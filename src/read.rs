use crate::jsonl::{self, ParsedMessage};
use anyhow::{Context, Result};
use std::path::Path;

/// Format a ParsedMessage for display.
fn format_message(msg: &ParsedMessage) -> String {
    let display_time = msg.timestamp
        .get(..16)
        .unwrap_or(&msg.timestamp)
        .replace('T', " ");
    format!("[{}] {}:\n{}", display_time, msg.role, msg.text)
}

/// Read and display a session's conversation.
pub fn read_session(
    file_path: &Path,
    include_assistant: bool,
    around_lines: Option<&[(i64, i64)]>,
) -> Result<String> {
    let content = std::fs::read_to_string(file_path)
        .with_context(|| format!("Failed to read {}", file_path.display()))?;
    let messages = jsonl::parse_session(&content);

    let filtered: Vec<&ParsedMessage> = messages
        .iter()
        .filter(|msg| {
            if !include_assistant && msg.role == "assistant" {
                return false;
            }
            if let Some(ranges) = around_lines {
                let line = msg.line_number as i64;
                let window = 5;
                return ranges.iter().any(|(start, end)| {
                    line >= (start - window) && line <= (end + window)
                });
            }
            true
        })
        .collect();

    let output: Vec<String> = filtered.iter().map(|msg| format_message(msg)).collect();
    Ok(output.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_message() {
        let msg = ParsedMessage {
            role: "user".to_string(),
            text: "Hello world".to_string(),
            timestamp: "2026-03-11T22:27:28.324Z".to_string(),
            line_number: 1,
        };
        let formatted = format_message(&msg);
        assert_eq!(formatted, "[2026-03-11 22:27] user:\nHello world");
    }

    #[test]
    fn test_read_session_user_only() {
        let dir = std::env::temp_dir().join("chs_test_read");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jsonl");
        let content = [
            r#"{"type":"user","message":{"role":"user","content":"Question?"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"text","text":"Answer."}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:01.000Z","uuid":"a1","sessionId":"s1"}"#,
        ].join("\n");
        std::fs::write(&path, &content).unwrap();

        let output = read_session(&path, false, None).unwrap();
        assert!(output.contains("Question?"));
        assert!(!output.contains("Answer."));
    }

    #[test]
    fn test_read_session_verbose() {
        let dir = std::env::temp_dir().join("chs_test_read_verbose");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jsonl");
        let content = [
            r#"{"type":"user","message":{"role":"user","content":"Question?"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"text","text":"Answer."}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:01.000Z","uuid":"a1","sessionId":"s1"}"#,
        ].join("\n");
        std::fs::write(&path, &content).unwrap();

        let output = read_session(&path, true, None).unwrap();
        assert!(output.contains("Question?"));
        assert!(output.contains("Answer."));
    }

    #[test]
    fn test_read_session_around_filter() {
        let dir = std::env::temp_dir().join("chs_test_read_around");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jsonl");
        let content = [
            r#"{"type":"user","message":{"role":"user","content":"First message"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"user","message":{"role":"user","content":"Second message"},"timestamp":"2026-03-11T22:28:00.000Z","uuid":"u2","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"user","message":{"role":"user","content":"Third message"},"timestamp":"2026-03-11T22:29:00.000Z","uuid":"u3","sessionId":"s1","isMeta":false}"#,
        ].join("\n");
        std::fs::write(&path, &content).unwrap();

        let ranges = vec![(1i64, 1i64)];
        let output = read_session(&path, false, Some(&ranges)).unwrap();
        assert!(output.contains("First message"));
    }
}
