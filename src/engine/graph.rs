use super::checkpoint::{Checkpoint, Checkpointer};
use super::{Next, Result, State, Status};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

pub const END: &str = "__end__";

type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;
type NodeFn<S> = Arc<dyn Fn(S) -> BoxFuture<Result<S>> + Send + Sync>;
type RouterFn<S> = Arc<dyn Fn(&S) -> Next + Send + Sync>;

pub struct StateGraph<S: State> {
    nodes: HashMap<String, NodeFn<S>>,
    routers: HashMap<String, RouterFn<S>>,
    entry: Option<String>,
}

impl <S: State> StateGraph<S> {
    pub fn new() -> Self {
        Self { nodes: HashMap::new(), routers: HashMap::new(), entry: None }
    }

    // 노드 = 상태를 받아 새 상태를 돌려주는 async 함수
    pub fn add_node<F, Fut>(&mut self, name: &str, f: F)
    where
        F: Fn(S) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<S>> + Send + 'static,
    {
        self.nodes.insert(name.to_string(), Arc::new(move |s| Box::pin(f(s))));
    }

    // from 다음엔 항상 to로 가고, to에 END를 쓰면 종료한다.
    pub fn add_edge(&mut self, from: &str, to: &str) {
        let next = if to == END { Next::End } else { Next::Node(to.to_string()) };
        self.routers.insert(from.to_string(), Arc::new(move |_| next.clone()));
    }

    // from 다음엔 상태를 보고 router가 정한 곳으로 간다.
    pub fn add_conditional_edges<R>(&mut self, from: &str, router: R)
    where
        R: Fn(&S) -> Next + Send + Sync + 'static,
    {
        self.routers.insert(from.to_string(), Arc::new(router));
    }

    pub fn set_entry_point(&mut self, name: &str) {
        self.entry = Some(name.to_string());
    }

    // 그래프를 검사하고 실행 가능한 형태로 만든다.
    // 조건부 엣지의 도착지는 미리 알 수 없어서 실행할 때 검사한다.
    pub fn compile<C: Checkpointer>(self, saver: C) -> Result<CompiledGraph<S, C>> {
        let entry = self.entry.ok_or("set_entry_point를 호출하지 않았습니다")?;

        if !self.nodes.contains_key(&entry) {
            return Err(format!("시작 노드 '{entry}'가 없습니다").into());
        }
        
        for name in self.nodes.keys() {
            if !self.routers.contains_key(name) {
                return Err(format!("노드 '{name}'에서 나가는 엣지가 없습니다").into());
            }
        }
        
        for from in self.routers.keys() {
            if !self.nodes.contains_key(from) {
                return Err(format!("엣지의 출발 노드 '{from}'가 없습니다").into());
            }
        }
        Ok(CompiledGraph { nodes: self.nodes, routers: self.routers, entry, saver, recursion_limit: 25 })
    }
}

pub struct CompiledGraph<S: State, C: Checkpointer> {
    nodes: HashMap<String, NodeFn<S>>,
    routers: HashMap<String, RouterFn<S>>,
    entry: String,
    saver: C,
    recursion_limit: u32,
}


impl<S: State, C: Checkpointer> CompiledGraph<S, C> {
    pub fn with_recursion_limit(mut self, limit: u32) -> Self {
        self.recursion_limit = limit;
        self
    }

    // 처음부터 실행한다.
    pub async fn invoke(&self, thread_id: &str, state: S) -> Result<S> {
        self.run(thread_id, self.entry.clone(), state, 1).await
    }

    // 저장된 마지막 체크포인트에서 이어서 실행한다.
    pub async fn resume(&self, thread_id: &str) -> Result<S> {
        let cp = self.saver.load_latest(thread_id).await?.ok_or("저장된 체크포인트가 없습니다.")?;
        let node = cp.next_node.ok_or("이미 끝난 실행입니다.")?;
        let state: S = serde_json::from_value(cp.state)?;
        self.run(thread_id, node, state, cp.step + 1).await
    }

    // 노드를 하나씩 실행한다. 노드가 끝날 떄마다 체크포인트를 저장한다.
    async fn run(&self, thread_id: &str, mut node: String, mut state: S, first_step: u32) -> Result<S> {
        for step in first_step..first_step + self.recursion_limit {
            let run = self.nodes.get(&node).ok_or_else(|| format!("노드 '{node}'가 없습니다."))?;
            state = run(state).await?;
            let next = (self.routers[&node])(&state);
            let (next_node, status) = match &next {
                Next::Node(n) => (Some(n.clone()), Status::Running),
                Next::End => (None, Status::Done),
                Next::Pause => (Some(node.clone()), Status::Waiting),
            };
            self.saver.save(Checkpoint {
                thread_id: thread_id.to_string(),
                step,
                node: node.clone(),
                next_node,
                status,
                state: serde_json::to_value(&state)?,
            })
            .await?;
            match next {
                Next::Node(n) => node = n,
                Next::End | Next::Pause => return Ok(state),
            }
        }
        Err(format!("재귀 제한 {}번을 넘었습니다.", self.recursion_limit).into())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::checkpoint::MemorySaver;
    use serde::{Deserialize, Serialize};

    #[derive(Clone, Serialize, Deserialize)]
    struct Counter {
        n: u32,
    }

    async fn inc(mut s: Counter) -> Result<Counter> {
        s.n += 1;
        Ok(s)
    }

    fn graph(router: impl Fn(&Counter) -> Next + Send + Sync + 'static) -> StateGraph<Counter> {
        let mut g = StateGraph::new();
        g.add_node("inc", inc);
        g.add_conditional_edges("inc", router);
        g.set_entry_point("inc");
        g
    }

    fn loop_until_3(s: &Counter) -> Next {
        if s.n >= 3 { Next::End } else { Next::Node("inc".into()) }
    }

    #[tokio::test]
    async fn loops_until_condition() {
        let saver = MemorySaver::new();
        let app = graph(loop_until_3).compile(saver.clone()).unwrap();
        let out = app.invoke("t1", Counter { n: 0 }).await.unwrap();
        assert_eq!(out.n, 3);

        let cps = saver.list("t1").await.unwrap();
        assert_eq!(cps.len(), 3);
        assert_eq!(cps[0].step, 1);
        assert_eq!(cps[0].status, Status::Running);
        assert_eq!(cps[2].status, Status::Done);
        assert_eq!(cps[2].next_node, None);
    }

    #[tokio::test]
    async fn stops_at_recursion_limit() {
        let app = graph(|_| Next::Node("inc".into())).compile(MemorySaver::new())
                                                     .unwrap()
                                                     .with_recursion_limit(5);
        assert!(app.invoke("t2", Counter { n: 0 }).await.is_err());
    }

    #[tokio::test]
    async fn pause_is_saved_as_waiting() {
        let saver = MemorySaver::new();
        let app = graph(|s| if s.n >= 2 { Next::Pause } else { Next::Node("inc".into()) })
            .compile(saver.clone())
            .unwrap();
        app.invoke("t3", Counter { n: 0 }).await.unwrap();
        let last = saver.load_latest("t3").await.unwrap().unwrap();
        assert_eq!(last.status, Status::Waiting);
        assert_eq!(last.next_node.as_deref(), Some("inc"));
    }

    #[test]
    fn compile_rejects_missing_edge() {
        let mut g:StateGraph<Counter> = StateGraph::new();
        g.add_node("inc", inc);
        g.set_entry_point("inc");
        assert!(g.compile(MemorySaver::new()).is_err());
    }
}