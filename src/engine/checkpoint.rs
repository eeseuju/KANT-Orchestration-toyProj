use super::{Result, Status};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::sync::{Arc, Mutex};

// 노드 하나가 끝날 때마다 남기는 기록
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    pub thread_id: String,
    pub step: u32,
    pub node: String,
    pub next_node: Option<String>, // 값이 있거나 없거나. 값이 없으면 END
    pub status: Status,
    pub state: serde_json::Value,
}

pub trait Checkpointer: Send + Sync {
    fn save(&self, cp: Checkpoint) -> impl Future<Output = Result<()>> + Send;
    fn load_latest(&self, thread_id: &str) -> impl Future<Output = Result<Option<Checkpoint>>> + Send;
    fn list(&self, thread_id: &str) -> impl Future<Output = Result<Vec<Checkpoint>>> + Send;
}

// 메모리에만 저장하는 체크포인터. (프로그램 종료 시 소멸)
#[derive(Clone, Default)]
pub struct MemorySaver {
    items: Arc<Mutex<Vec<Checkpoint>>>,
}

impl MemorySaver {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Checkpointer for MemorySaver {
    async fn save(&self, cp: Checkpoint) -> Result<()> {
        self.items.lock().unwrap().push(cp);
        Ok(())
    }
    async fn load_latest(&self, thread_id: &str) -> Result<Option<Checkpoint>> {
        let items = self.items.lock().unwrap();
        Ok(items.iter().filter(|c| c.thread_id == thread_id).last().cloned())
    }
    async fn list(&self, thread_id: &str) -> Result<Vec<Checkpoint>> {
        let items = self.items.lock().unwrap();
        Ok(items.iter().filter(|c| c.thread_id == thread_id).cloned().collect())
    }
}

