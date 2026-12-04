use super::checkpoint::{Checkpoint, Checkpointer};
use super::event::{Event, EventFn};
use super::{Next, Result, State, Status};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tracing::Instrument;

pub const END: &str = "__end__";

type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;
type NodeFn<S> = Arc<dyn Fn(S) -> BoxFuture<Result<S>> + Send + Sync>;
type RouterFn<S> = Arc<dyn Fn(&S) -> Next + Send + Sync>;

pub struct StateGraph<S: State> {
    nodes: HashMap<String, NodeFn<S>>,
    routers: HashMap<String, RouterFn<S>>,
    entry: Option<String>,
    // 그림(Mermaid)용 기록. 실행에는 쓰이지 않는다.
    edges: Vec<(String, String)>,    // add_edge로 이은 길 (실선)
    possible: Vec<(String, String)>, // 조건부 엣지가 갈 수 있다고 알려 준 곳 (점선)
}

impl<S: State> StateGraph<S> {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            routers: HashMap::new(),
            entry: None,
            edges: Vec::new(),
            possible: Vec::new(),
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
        self.edges.push((from.to_string(), to.to_string()));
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

    // 조건부 엣지는 함수라서 어디로 갈 수 있는지 밖에서 알 수 없다.
    // 그림에 점선으로 그리려고 갈 수 있는 곳을 직접 알려 준다. (END도 쓸 수 있다.)
    // shortcut: 라우터 코드와 이 목록이 맞는지는 사람이 맞춘다. compile은 없는 노드 이름만 잡는다.
    pub fn declare_targets(&mut self, from: &str, targets: &[&str]) {
        for to in targets {
            self.possible.push((from.to_string(), to.to_string()));
        }
    }

    // Mermaid 흐름도 글을 만든다. 실선은 항상 가는 길, 점선은 조건에 따라 가는 길이다.
    pub fn to_mermaid(&self) -> String {
        let name = |n: &str| {
            if n == END {
                "__end__([끝])".to_string()
            } else {
                n.to_string()
            }
        };
        let mut out = String::from("flowchart TD\n");
        if let Some(entry) = &self.entry {
            out += &format!("    __start__([시작]) --> {entry}\n");
        }
        for (from, to) in &self.edges {
            out += &format!("    {from} --> {}\n", name(to));
        }
        for (from, to) in &self.possible {
            out += &format!("    {from} -.-> {}\n", name(to));
        }
        out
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
        // 점선 도착지가 실제 노드(또는 END)인지 검사
        for (from, to) in &self.possible {
            if !self.nodes.contains_key(from) {
                return Err(format!("declare_targets의 출발 노드 '{from}'가 없습니다").into());
            }
            if to != END && !self.nodes.contains_key(to) {
                return Err(format!("declare_targets의 도착 노드 '{to}'가 없습니다").into());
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

    // 개발자용 기록(tracing)을 남기고, 함수가 달려 있을 때만 알린다.
    fn emit(&self, e: Event) {
        match &e {
            Event::NodeFailed { .. } => tracing::error!(event = ?e),
            Event::LimitReached { .. } => tracing::warn!(event = ?e),
            _ => tracing::debug!(event = ?e),
        }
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

    // 타임트래블: thread_id의 step 지점까지의 기록을 새 thread_id로 복사하고,
    // 그 지점의 상태를 edit으로 고쳐 둔다. 이어서 resume(new_thread_id)을 부르면 그 지점부터 다시 실행된다.
    // 원래 기록은 건드리지 않는다. (같은 thread_id에 덮어쓰면 (thread_id, step) 키가 겹친다.)
    // shortcut: 복사 도중 저장이 실패하면 새 thread_id에 일부만 남는다. 다른 이름으로 다시 해야 한다.
    pub async fn fork<F>(
        &self,
        thread_id: &str,
        step: u32,
        new_thread_id: &str,
        edit: F,
    ) -> Result<()>
    where
        F: FnOnce(S) -> S,
    {
        if self.saver.load_latest(new_thread_id).await?.is_some() {
            return Err(format!("thread_id '{new_thread_id}'는 이미 사용됐습니다.").into());
        }
        let mut cps: Vec<Checkpoint> = self
            .saver
            .list(thread_id)
            .await?
            .into_iter()
            .filter(|c| c.step <= step)
            .collect();
        let Some(last) = cps.last_mut().filter(|c| c.step == step) else {
            return Err(format!("'{thread_id}'에 step {step} 기록이 없습니다.").into());
        };
        if last.next_node.is_none() {
            return Err("끝난 지점에서는 이어서 실행할 곳이 없습니다.".into());
        }
        let state: S = serde_json::from_value(last.state.clone())?;
        last.state = serde_json::to_value(edit(state))?;

        for mut cp in cps {
            cp.thread_id = new_thread_id.to_string();
            self.saver.save(cp).await?;
        }
        Ok(())
    }

    // 실행 한 번을 "run" 구간(span)으로 감싼다. 그 안에서 남기는 기록에는 thread_id가 자동으로 붙는다.
    async fn run(
        &self,
        thread_id: &str,
        node: String,
        state: S,
        first_step: u32,
    ) -> Result<S> {
        self.run_inner(thread_id, node, state, first_step)
            .instrument(tracing::info_span!("run", thread_id))
            .await
    }

    // 노드를 하나씩 실행한다. 노드가 끝날 때마다 체크포인트를 저장한다.
    // shortcut: 저장 실패나 없는 노드 이름 같은 엔진 내부 에러는 이벤트 없이 Err로만 돌려준다.
    async fn run_inner(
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

    // ---- Mermaid ----

    #[test]
    fn mermaid_draws_solid_and_dotted_edges() {
        let mut g = StateGraph::<Counter>::new();
        g.add_node("a", inc);
        g.add_node("b", inc);
        g.set_entry_point("a");
        g.add_edge("a", "b");
        g.add_conditional_edges("b", loop_until_3);
        g.declare_targets("b", &["a", END]);

        let want = "flowchart TD\n\
                    \x20   __start__([시작]) --> a\n\
                    \x20   a --> b\n\
                    \x20   b -.-> a\n\
                    \x20   b -.-> __end__([끝])\n";
        assert_eq!(g.to_mermaid(), want);
    }

    #[test]
    fn mermaid_draws_end_for_add_edge_to_end() {
        let mut g = StateGraph::<Counter>::new();
        g.add_node("a", inc);
        g.set_entry_point("a");
        g.add_edge("a", END);
        assert!(g.to_mermaid().contains("    a --> __end__([끝])\n"));
    }

    #[test]
    fn compile_rejects_declared_target_that_does_not_exist() {
        let mut g = graph(loop_until_3);
        g.declare_targets("inc", &["oops"]);
        let err = g.compile(MemorySaver::new()).err().unwrap().to_string();
        assert!(err.contains("oops"), "{err}");

        let mut g = graph(loop_until_3);
        g.declare_targets("ghost", &["inc"]);
        let err = g.compile(MemorySaver::new()).err().unwrap().to_string();
        assert!(err.contains("ghost"), "{err}");

        // END와 실제 노드는 통과한다.
        let mut g = graph(loop_until_3);
        g.declare_targets("inc", &["inc", END]);
        assert!(g.compile(MemorySaver::new()).is_ok());
    }

    // ---- 타임트래블 ----

    #[tokio::test]
    async fn fork_copies_history_and_resumes_with_the_edited_state() {
        let saver = MemorySaver::new();
        let app = graph(loop_until_3).compile(saver.clone()).unwrap();
        app.invoke("t1", Counter { n: 0 }).await.unwrap(); // n: 1, 2, 3

        // step 1(n=1)로 돌아가서 n에 10을 더한 뒤 새 갈래로 이어서 실행한다.
        app.fork("t1", 1, "t2", |mut s| {
            s.n += 10;
            s
        })
        .await
        .unwrap();
        let copied = saver.list("t2").await.unwrap();
        assert_eq!(copied.len(), 1);
        assert_eq!(copied[0].state["n"], 11);

        let out = app.resume("t2").await.unwrap();
        assert_eq!(out.n, 12); // 11에서 inc 한 번 더 하고 끝 (n >= 3)

        let t2 = saver.list("t2").await.unwrap();
        assert_eq!(t2.iter().map(|c| c.step).collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(t2[1].status, Status::Done);

        // 원래 기록은 그대로다.
        let t1 = saver.list("t1").await.unwrap();
        assert_eq!(t1.len(), 3);
        assert_eq!(t1[0].state["n"], 1);
        assert_eq!(t1[2].state["n"], 3);
    }

    #[tokio::test]
    async fn fork_refuses_bad_requests_and_saves_nothing() {
        let saver = MemorySaver::new();
        let app = graph(loop_until_3).compile(saver.clone()).unwrap();
        app.invoke("t1", Counter { n: 0 }).await.unwrap();
        app.invoke("used", Counter { n: 0 }).await.unwrap();

        // 이미 있는 이름
        let e = app.fork("t1", 1, "used", |s| s).await.unwrap_err().to_string();
        assert!(e.contains("이미 사용"), "{e}");
        // 없는 step
        let e = app.fork("t1", 9, "x", |s| s).await.unwrap_err().to_string();
        assert!(e.contains("step 9"), "{e}");
        // 없는 thread
        assert!(app.fork("nope", 1, "x", |s| s).await.is_err());
        // 끝난 지점(step 3)
        let e = app.fork("t1", 3, "x", |s| s).await.unwrap_err().to_string();
        assert!(e.contains("끝난 지점"), "{e}");

        assert!(saver.list("x").await.unwrap().is_empty());
    }
}
