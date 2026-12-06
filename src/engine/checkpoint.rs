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
    // 모든 실행(thread)의 마지막 기록 하나씩. 순서는 정해져 있지 않다. (실행기록 화면용)
    fn latest_of_all(&self) -> impl Future<Output = Result<Vec<Checkpoint>>> + Send;
    // 한 실행의 기록을 전부 지운다. (없어도 오류가 아니다)
    fn delete_thread(&self, thread_id: &str) -> impl Future<Output = Result<()>> + Send;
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
        Ok(items.iter().rfind(|c| c.thread_id == thread_id).cloned())
    }
    async fn list(&self, thread_id: &str) -> Result<Vec<Checkpoint>> {
        let items = self.items.lock().unwrap();
        Ok(items.iter().filter(|c| c.thread_id == thread_id).cloned().collect())
    }
    async fn latest_of_all(&self) -> Result<Vec<Checkpoint>> {
        // 나중에 저장된 것이 앞서 저장된 것을 덮어쓴다.
        let items = self.items.lock().unwrap();
        let mut last = std::collections::HashMap::new();
        for c in items.iter() {
            last.insert(c.thread_id.clone(), c.clone());
        }
        Ok(last.into_values().collect())
    }
    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        self.items.lock().unwrap().retain(|c| c.thread_id != thread_id);
        Ok(())
    }
}

