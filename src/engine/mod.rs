pub mod checkpoint;
pub mod event;
pub mod graph;
pub mod postgres;

use serde::{de::DeserializeOwned, Deserialize, Serialize};

// 엔진 전체에서 쓰는 결과 타입. 에러는 "아무 에러나 담는 상자"로 둔다.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

// 그래프가 들고 다니는 상태. 아래 조건을 만족하는 타입이면 자동으로 State가 된다.
pub trait State: Serialize + DeserializeOwned + Clone + Send + Sync + 'static {}
impl<T> State for T where T: Serialize + DeserializeOwned + Clone + Send + Sync + 'static {}

// 노드가 끝난 뒤 향할 곳
#[derive(Debug, Clone, PartialEq)]
pub enum Next {
    Node(String),
    End,
    Pause,
}

// 체크포인트에 기록하는 실행 상태
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Status {
    Running,
    Waiting,
    Done,
}

// DB에는 글자로 저장한다. (running / waiting / done)
impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Running => "running",
            Status::Waiting => "waiting",
            Status::Done => "done",
        }
    }

    pub fn parse(s: &str) -> Result<Status> {
        match s {
            "running" => Ok(Status::Running),
            "waiting" => Ok(Status::Waiting),
            "done" => Ok(Status::Done),
            other => Err(format!("알 수 없는 상태: {other}").into()),
        }
    }
}