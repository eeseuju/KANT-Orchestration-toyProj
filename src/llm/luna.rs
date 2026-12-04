use super::{Llm, LlmRequest, check, env};
use crate::engine::Result;
use serde_json::{Value, json};

// gpt-6-luna 호출
pub struct LunaLlm {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
}

impl LunaLlm {
    pub fn new(base_url: &str, api_key: &str, model: &str) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').into(),
            api_key: api_key.into(),
            model: model.into(),
        }
    }

    // 환경변수조회
    pub fn from_env(model_var: &str) -> Result<Self> {
        Ok(Self::new(
            &env("LUNA_BASE_URL")?,
            &env("LUNA_API_KEY")?,
            &env(model_var)?,
        ))
    }
}

fn build_body(model: &str, req: &LlmRequest) -> Result<Value> {
    if req.audio.is_some() {
        return Err("gpt-6-luna는 글만 적습니다.".into());
    }
    Ok(json!({ "model": model, "messages": [{ "role": "user", "content": req.prompt}] }))
}

fn extract_text(resp: &Value) -> Result<String> {
    let text = resp["choices"][0]["message"]["content"]
        .as_str()
        .ok_or("luna 응답에 글이 없습니다.")?;
    Ok(text.to_string())
}

impl Llm for LunaLlm {
    async fn complete(&self, req: LlmRequest) -> Result<String> {
        let started = std::time::Instant::now();
        let resp = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&build_body(&self.model, &req)?)
            .send()
            .await?;
        // 모델 이름, 응답 코드, 걸린 시간만 남긴다. 프롬프트, 답 내용, 키는 남기지 않는다.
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
    fn body_is_openai_chat_shape() {
        let b = build_body("m", &LlmRequest::text("안녕")).unwrap();
        assert_eq!(b["model"], "m");
        assert_eq!(b["messages"][0]["role"], "user");
        assert_eq!(b["messages"][0]["content"], "안녕");
    }

    #[test]
    fn audio_is_rejected() {
        let req = LlmRequest {
            prompt: "x".into(),
            audio: Some(Audio {
                mime: "audio/mp3".into(),
                data: vec![],
            }),
        };
        assert!(build_body("m", &req).is_err());
    }

    #[test]
    fn extracts_message_content() {
        let r = json!({ "choices": [{ "message": { "content": "{\"score\":4}" } }] });
        assert_eq!(extract_text(&r).unwrap(), "{\"score\":4}");
        assert!(extract_text(&json!({ "choices": [] })).is_err());
    }

    #[test]
    fn base_url_trailing_slash_is_trimmed() {
        assert_eq!(
            LunaLlm::new("http://x/v1/", "k", "m").base_url,
            "http://x/v1"
        );
    }
}
