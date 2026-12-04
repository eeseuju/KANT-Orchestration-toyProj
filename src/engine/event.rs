use std::sync::Arc;

// 엔진이 실행 중에 알리는 사건: 사용자에게 진행 상황과 오류를 보여주는 용도
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    // 노드 시작
    NodeStarted {
        thread_id: String,
        node: String,
        step: u32,
    },
    // 노드 종료 (체크포인트 저장)
    NodeFinished {
        thread_id: String,
        node: String,
        step: u32,
    },
    // 노드 에러 (체크포인트 버림)
    NodeFailed {
        thread_id: String,
        node: String,
        step: u32,
        error: String,
    },
    // 입력 대기 (실행 대기 노드)
    Paused {
        thread_id: String,
        node: String,
    },
    // 그래프 종료점 도달
    Finished {
        thread_id: String,
    },
    // 재귀 제한 초과 -> 중단
    LimitReached {
        thread_id: String,
        limit: u32,
    },
}

// 이벤트를 받는 함수
// 엔진이 노드 실행 사이에 직접 호출하므로 오래 걸리는 일은 넣지 않는다.
pub type EventFn = Arc<dyn Fn(&Event) + Send + Sync>;