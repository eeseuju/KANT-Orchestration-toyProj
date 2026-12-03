use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use voice_mail_agent::engine::checkpoint::Checkpointer;
use voice_mail_agent::engine::graph::{CompiledGraph, StateGraph};
use voice_mail_agent::engine::postgres::PostgresSaver;
use voice_mail_agent::engine::{Next, Result, Status};

#[derive(Clone, Serialize, Deserialize)]
struct Counter {
    n: u32,
}

async fn inc(mut s: Counter) -> Result<Counter> {
    s.n += 1;
    Ok(s)
}

// n이 2가 되면 멈추고, 4가 되면 끝낸다.
fn router(s: &Counter) -> Next {
    match s.n {
        2 => Next::Pause,
        n if n >= 4 => Next::End,
        _ => Next::Node("inc".into()),
    }
}

fn build(saver: PostgresSaver) -> CompiledGraph<Counter, PostgresSaver> {
    let mut g = StateGraph::new();
    g.add_node("inc", inc);
    g.add_conditional_edges("inc", router);
    g.set_entry_point("inc");
    g.compile(saver).unwrap()
}

// .env의 DATABASE_URL로 DB에 연결한다. 연결할 때마다 새 연결(= 프로그램을 다시 켠 것과 같다).
async fn connect() -> PostgresSaver {
    dotenvy::dotenv().ok();
    let url = std::env::var("DATABASE_URL").expect("DATABASE_URL이 없습니다 (.env를 확인하세요)");
    PostgresSaver::connect(&url).await.unwrap()
}

// 실행할 때마다 다른 thread_id를 써서, 이전 테스트 기록과 겹치지 않게 한다.
fn new_thread_id() -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    format!("test-{nanos}")
}

#[tokio::test]
async fn saves_every_step() {
    let id = new_thread_id();
    let saver = connect().await;
    build(saver.clone()).invoke(&id, Counter { n: 0 }).await.unwrap();

    let cps = saver.list(&id).await.unwrap();
    assert_eq!(cps.len(), 2); // n=1, n=2에서 멈춤
    assert_eq!(cps[0].status, Status::Running);
    assert_eq!(cps[1].status, Status::Waiting);
    assert_eq!(cps[1].next_node.as_deref(), Some("inc"));
    assert_eq!(cps[1].state["n"], 2);
}

#[tokio::test]
async fn resumes_after_restart() {
    let id = new_thread_id();
    build(connect().await).invoke(&id, Counter { n: 0 }).await.unwrap(); // 2에서 멈춤

    // "프로그램을 껐다 켠" 것처럼 새 연결, 새 그래프로 이어서 실행한다.
    let saver = connect().await;
    let out = build(saver.clone()).resume(&id).await.unwrap();
    assert_eq!(out.n, 4);

    let cps = saver.list(&id).await.unwrap();
    assert_eq!(cps.len(), 4);
    assert_eq!(cps[3].step, 4);
    assert_eq!(cps[3].status, Status::Done);
    assert_eq!(cps[3].next_node, None);
}

#[tokio::test]
async fn resume_without_checkpoint_fails() {
    let app = build(connect().await);
    assert!(app.resume(&new_thread_id()).await.is_err());
}