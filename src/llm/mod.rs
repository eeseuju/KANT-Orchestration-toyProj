pub mod gemini;
pub mod luna;
pub mod mock;

use crate::engine::Result;
use std::future::Future;

// 모델에게 보내는 음성
#[derive(Debug, Clone)]
pub struct Audio {
    pub mime: String,
    pub data: Vec<u8>,
}

// 모델에게 보내는 요청: 글(프롬프트)과, 있으면 음성
#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub prompt: String,
    pub audio: Option<Audio>,
}

impl LlmRequest {
    pub fn text(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            audio: None,
        }
    }
}

// 모델 하나를 부르는 방법
pub trait Llm: Send + Sync {
    fn complete(&self, req: LlmRequest) -> impl Future<Output = Result<String>> + Send;
}

// 환경변수 조회
pub(crate) fn env(name: &str) -> Result<String> {
    std::env::var(name).map_err(|_| format!("환경변수 {name}가 없습니다.").into())
}

// HTTP 응답이 실패하면 상태 코드와 앞부분을 에러로 돌려준다.
pub(crate) async fn check(resp: reqwest::Response) -> Result<serde_json::Value> {
    let status = resp.status();
    let text = resp.text().await?;

    if !status.is_success() {
        let head: String = text.chars().take(300).collect();
        return Err(format!("LLM 호출 실패 {status}: {head}").into());
    }
    Ok(serde_json::from_str(&text)?)
}
