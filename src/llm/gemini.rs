use super::{Llm, LlmRequest, check, env};
use crate::engine::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

const BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";

// Gemini 호출, 음성을 직접 받을 수 있다.
pub struct GeminiLlm {
    client: reqwest::Client,
    api_key: String,
    model: String,
}

impl GeminiLlm {
    pub fn new(api_key: &str, model: &str) -> Self {
        Self {
            client: reqwest::Client::new(),
            api_key: api_key.into(),
            model: model.into(),
        }
    }

    // GEMINI_API_KEY와 model_var가 가리키는 환경변수 조회
    pub fn from_env(model_var: &str) -> Result<Self> {
        Ok(Self::new(&env("GEMINI_API_KEY")?, &env(model_var)?))
    }
}

// 요청 본문을 만든다. (네트워크 없이 테스트하기 위한 용도)
fn build_body(req: &LlmRequest) -> Value {
    let mut parts = vec![json!({ "text": req.prompt })];
    if let Some(a) = &req.audio {
        parts.push(
            json!({ "inlineData": { "mimeType": a.mime, "data": STANDARD.encode(&a.data) } }),
        );
    }
    json!({
        "contents": [{ "parts": parts }],
        "generationConfig": { "responseMimeType": "application/json"}
    })
}

// 응답에서 글을 꺼내고 이어 붙인다. (생각과정제외)
fn extract_text(resp: &Value) -> Result<String> {
    let parts = resp["candidates"][0]["content"]["parts"]
        .as_array()
        .ok_or("Gemini 응답에 글이 없습니다.")?;
    let text: String = parts
        .iter()
        .filter(|p| p["thought"] != true)
        .filter_map(|p| p["text"].as_str())
        .collect();
    if text.is_empty() {
        return Err("Gemini 응답의 글이 비어 있습니다.".into());
    }
    Ok(text)
}

impl Llm for GeminiLlm {
    async fn complete(&self, req: LlmRequest) -> Result<String> {
        let started = std::time::Instant::now();
        let resp = self
            .client
            .post(format!("{BASE}/{}:generateContent", self.model))
            .header("x-goog-api-key", &self.api_key)
            .json(&build_body(&req))
            .send()
            .await?;
        // 모델 이름, 응답 코드, 걸린 시간만 남긴다. 프롬프트, 음성, 답 내용, 키는 남기지 않는다.
        tracing::info!(
            model = %self.model,
            status = resp.status().as_u16(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "모델 응답"
        );
        extract_text(&check(resp).await?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::Audio;

    #[test]
    fn body_has_prompt_audio_and_json_mode() {
        let req = LlmRequest {
            prompt: "듣고 정리해".into(),
            audio: Some(Audio {
                mime: "audio/mp3".into(),
                data: vec![1, 2, 3],
            }),
        };
        let b = build_body(&req);
        assert_eq!(b["contents"][0]["parts"][0]["text"], "듣고 정리해");
        assert_eq!(
            b["contents"][0]["parts"][1]["inlineData"]["mimeType"],
            "audio/mp3"
        );
        assert_eq!(b["contents"][0]["parts"][1]["inlineData"]["data"], "AQID"); // [1,2,3]의 base64
        assert_eq!(
            b["generationConfig"]["responseMimeType"],
            "application/json"
        );
    }

    #[test]
    fn text_only_body_has_one_part() {
        let b = build_body(&LlmRequest::text("hi"));
        assert_eq!(b["contents"][0]["parts"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn extracts_text_and_skips_thoughts() {
        let r = json!({ "candidates": [{ "content": { "parts": [
            { "text": "생각", "thought": true }, { "text": "{\"a\":" }, { "text": "1}" }
        ] } }] });
        assert_eq!(extract_text(&r).unwrap(), "{\"a\":1}");
    }

    #[test]
    fn empty_response_is_an_error() {
        assert!(extract_text(&json!({ "candidates": [] })).is_err());
    }
}
