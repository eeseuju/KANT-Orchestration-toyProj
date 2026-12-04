use super::checkpoint::{Checkpoint, Checkpointer};
use super::event::{Event, EventFn};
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

impl<S: State> StateGraph<S> {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            routers: HashMap::new(),
            entry: None,
        }
    }

    // 노드 = 상태를 받아 새 상태를 돌려주는 async 함수
    pub fn add_node<F, Fut>(&mut self, name: &str, f: F)
    where
        F: Fn(S) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<S>> + Send + 'static,
    {
        self.nodes
            .insert(name.to_string(), Arc::new(move |s| Box::pin(f(s))));
    }

    // from 다음엔 항상 to로 가고, to에 END를 쓰면 종료한다.
    pub fn add_edge(&mut self, from: &str, to: &str) {
        let next = if to == END {
            Next::End
        } else {
            Next::Node(to.to_string())
        };
        self.routers
            .insert(from.to_string(), Arc::new(move |_| next.clone()));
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
        Ok(CompiledGraph {
            nodes: self.nodes,
            routers: self.routers,
            entry,
            saver,
            recursion_limit: 25,
            on_event: None,
        })
    }
}

pub struct CompiledGraph<S: State, C: Checkpointer> {
    nodes: HashMap<String, NodeFn<S>>,
    routers: HashMap<String, RouterFn<S>>,
    entry: String,
    saver: C,
    recursion_limit: u32,
    on_event: Option<EventFn>,
}

impl<S: State, C: Checkpointer> CompiledGraph<S, C> {
    pub fn with_recursion_limit(mut self, limit: u32) -> Self {
        self.recursion_limit = limit;
        self
    }

    // 실행 중 일어나는 일(노드 시작/끝/실패, 일시정지, 종료)을 받을 함수를 단다.
    // shortcut: 함수가 패닉하면 실행도 같이 죽는다. 사용자 코드를 믿는 단순한 방식이고, 필요해지면 막는다.
    pub fn with_on_event<F>(mut self, f: F) -> Self
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        self.on_event = Some(Arc::new(f));
        self
    }

    // 함수가 달려 있을 때만 알린다.
    fn emit(&self, e: Event) {
        if let Some(f) = &self.on_event {
            f(&e);
        }
    }

    // 처음부터 실행한다.
    pub async fn invoke(&self, thread_id: &str, state: S) -> Result<S> {
        self.run(thread_id, self.entry.clone(), state, 1).await
    }

    // 저장된 마지막 체크포인트에서 이어서 실행한다.
    pub async fn resume(&self, thread_id: &str) -> Result<S> {
        let cp = self
            .saver
            .load_latest(thread_id)
            .await?
            .ok_or("저장된 체크포인트가 없습니다.")?;
        let node = cp.next_node.ok_or("이미 끝난 실행입니다.")?;
        let state: S = serde_json::from_value(cp.state)?;
        self.run(thread_id, node, state, cp.step + 1).await
    }

    // 노드를 하나씩 실행한다. 노드가 끝날 때마다 체크포인트를 저장한다.
    // shortcut: 저장 실패나 없는 노드 이름 같은 엔진 내부 에러는 이벤트 없이 Err로만 돌려준다.
    async fn run(
        &self,
        thread_id: &str,
        mut node: String,
        mut state: S,
        first_step: u32,
    ) -> Result<S> {
        let tid = || thread_id.to_string();
        for step in first_step..first_step + self.recursion_limit {
            let run = self
                .nodes
                .get(&node)
                .ok_or_else(|| format!("노드 '{node}'가 없습니다."))?;
            self.emit(Event::NodeStarted {
                thread_id: tid(),
                node: node.clone(),
                step,
            });
            state = match run(state).await {
                Ok(s) => s,
                Err(e) => {
                    self.emit(Event::NodeFailed {
                        thread_id: tid(),
                        node: node.clone(),
                        step,
                        error: e.to_string(),
                    });
                    return Err(e);
                }
            };
            let next = (self.routers[&node])(&state);
            let (next_node, status) = match &next {
                Next::Node(n) => (Some(n.clone()), Status::Running),
                Next::End => (None, Status::Done),
                Next::Pause => (Some(node.clone()), Status::Waiting),
            };
            self.saver
                .save(Checkpoint {
                    thread_id: thread_id.to_string(),
                    step,
                    node: node.clone(),
                    next_node,
                    status,
                    state: serde_json::to_value(&state)?,
                })
                .await?;
            self.emit(Event::NodeFinished {
                thread_id: tid(),
                node: node.clone(),
                step,
            });
            match next {
                Next::Node(n) => node = n,
                Next::End => {
                    self.emit(Event::Finished { thread_id: tid() });
                    return Ok(state);
                }
                Next::Pause => {
                    self.emit(Event::Paused {
                        thread_id: tid(),
                        node,
                    });
                    return Ok(state);
                }
            }
        }
        self.emit(Event::LimitReached {
            thread_id: tid(),
            limit: self.recursion_limit,
        });
        Err(format!("재귀 제한 {}번을 넘었습니다.", self.recursion_limit).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::checkpoint::MemorySaver;
    use serde::{Deserialize, Serialize};
    use std::sync::Mutex;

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
        if s.n >= 3 {
            Next::End
        } else {
            Next::Node("inc".into())
        }
    }

    // 받은 이벤트를 모아 두는 함수와 그 모음 통
    fn recorder() -> (Arc<Mutex<Vec<Event>>>, impl Fn(&Event) + Send + Sync) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let sink = log.clone();
        (log, move |e: &Event| sink.lock().unwrap().push(e.clone()))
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
        let app = graph(|_| Next::Node("inc".into()))
            .compile(MemorySaver::new())
            .unwrap()
            .with_recursion_limit(5);
        assert!(app.invoke("t2", Counter { n: 0 }).await.is_err());
    }

    #[tokio::test]
    async fn pause_is_saved_as_waiting() {
        let saver = MemorySaver::new();
        let app = graph(|s| {
            if s.n >= 2 {
                Next::Pause
            } else {
                Next::Node("inc".into())
            }
        })
        .compile(saver.clone())
        .unwrap();
        app.invoke("t3", Counter { n: 0 }).await.unwrap();
        let last = saver.load_latest("t3").await.unwrap().unwrap();
        assert_eq!(last.status, Status::Waiting);
        assert_eq!(last.next_node.as_deref(), Some("inc"));
    }

    #[test]
    fn compile_rejects_missing_edge() {
        let mut g: StateGraph<Counter> = StateGraph::new();
        g.add_node("inc", inc);
        g.set_entry_point("inc");
        assert!(g.compile(MemorySaver::new()).is_err());
    }

    fn started(step: u32) -> Event {
        Event::NodeStarted {
            thread_id: "e1".into(),
            node: "inc".into(),
            step,
        }
    }

    fn finished(step: u32) -> Event {
        Event::NodeFinished {
            thread_id: "e1".into(),
            node: "inc".into(),
            step,
        }
    }

    #[tokio::test]
    async fn events_follow_the_run_in_order() {
        let (log, f) = recorder();
        let app = graph(|s| {
            if s.n >= 2 {
                Next::End
            } else {
                Next::Node("inc".into())
            }
        })
        .compile(MemorySaver::new())
        .unwrap()
        .with_on_event(f);
        app.invoke("e1", Counter { n: 0 }).await.unwrap();

        let want = vec![
            started(1),
            finished(1),
            started(2),
            finished(2),
            Event::Finished {
                thread_id: "e1".into(),
            },
        ];
        assert_eq!(*log.lock().unwrap(), want);
    }

    #[tokio::test]
    async fn failed_node_is_reported_and_not_saved() {
        async fn boom(_: Counter) -> Result<Counter> {
            Err("터졌습니다".into())
        }
        let mut g = StateGraph::new();
        g.add_node("boom", boom);
        g.add_edge("boom", END);
        g.set_entry_point("boom");
        let saver = MemorySaver::new();
        let (log, f) = recorder();
        let app = g.compile(saver.clone()).unwrap().with_on_event(f);

        assert!(app.invoke("e2", Counter { n: 0 }).await.is_err());
        let events = log.lock().unwrap().clone();
        assert_eq!(events.len(), 2); // 시작, 실패 (끝남/종료 이벤트는 없다)
        assert_eq!(
            events[1],
            Event::NodeFailed {
                thread_id: "e2".into(),
                node: "boom".into(),
                step: 1,
                error: "터졌습니다".into(),
            }
        );
        assert!(saver.list("e2").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn pause_and_limit_are_reported() {
        let (log, f) = recorder();
        let app = graph(|_| Next::Pause)
            .compile(MemorySaver::new())
            .unwrap()
            .with_on_event(f);
        app.invoke("e3", Counter { n: 0 }).await.unwrap();
        assert_eq!(
            log.lock().unwrap().last(),
            Some(&Event::Paused {
                thread_id: "e3".into(),
                node: "inc".into(),
            })
        );

        let (log, f) = recorder();
        let app = graph(|_| Next::Node("inc".into()))
            .compile(MemorySaver::new())
            .unwrap()
            .with_recursion_limit(2)
            .with_on_event(f);
        assert!(app.invoke("e4", Counter { n: 0 }).await.is_err());
        assert_eq!(
            log.lock().unwrap().last(),
            Some(&Event::LimitReached {
                thread_id: "e4".into(),
                limit: 2,
            })
        );
    }
}
