use super::{Llm, LlmRequest};
use crate::engine::Result;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

// 개발과 테스트용 가짜 모델 -> 정해둔 답을 순서대로 돌려주고 받은 프롬프트를 기록
#[derive(Clone)]
pub struct MockLlm {
    replies: Arc<Mutex<VecDeque<String>>>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl MockLlm {
    pub fn new(replies: &[&str]) -> Self {
        let replies = replies.iter().map(|s| s.to_string()).collect();
        Self {
            replies: Arc::new(Mutex::new(replies)),
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }

    // 지금까지 받은 프롬프트들
    pub fn prompts(&self) -> Vec<String> {
        self.seen.lock().unwrap().clone()
    }
}

impl Llm for MockLlm {
    async fn complete(&self, req: LlmRequest) -> Result<String> {
        self.seen.lock().unwrap().push(req.prompt);
        let next = self.replies.lock().unwrap().pop_front();
        next.ok_or_else(|| "MockLlm: 준비한 답이 모두 소진됐습니다.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn returns_replies_in_order_and_records_prompts() {
        let m = MockLlm::new(&["첫째", "둘째"]);
        assert_eq!(m.complete(LlmRequest::text("p1")).await.unwrap(), "첫째");
        assert_eq!(m.complete(LlmRequest::text("p2")).await.unwrap(), "둘째");
        assert_eq!(m.prompts(), vec!["p1", "p2"]);
    }

    #[tokio::test]
    async fn errors_when_replies_run_out() {
        let m = MockLlm::new(&[]);
        assert!(m.complete(LlmRequest::text("p")).await.is_err());
    }
}
