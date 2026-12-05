// 타임트래블과 tracing 기록을 한 번에 보는 데모. (모델은 mock이라 할당량을 쓰지 않는다.)
// 실행: cargo run --example engine_demo
use std::sync::Arc;
use voice_mail_agent::engine::Result;
use voice_mail_agent::engine::checkpoint::{Checkpointer, MemorySaver};
use voice_mail_agent::llm::mock::MockLlm;
use voice_mail_agent::prompts::Prompts;
use voice_mail_agent::voicemail::contacts::{ContactStore, MemoryContacts};
use voice_mail_agent::voicemail::graph::build_graph;
use voice_mail_agent::voicemail::state::{Answer, VoiceMailState};

// 발송 전 승인에서 멈춘 실행에 "승인" 답을 넣어 이어서 실행할 때 쓰는 고치기 함수
fn approve(mut s: VoiceMailState) -> VoiceMailState {
    s.answer = Some(Answer::Approve);
    s
}

const EXTRACT: &str = r#"{"transcript":"내일 3시 회의 확인","recipient_name":"김대리","mentioned_email":null,"subject":"회의 확인","body":"내일 3시 회의 가능하신지요."}"#;
const GOOD: &str = r#"{"score":5,"feedback":""}"#;

async fn run() -> Result<()> {
    // 기록을 터미널에 찍는다. (debug: 엔진 사건까지 모두 보인다.)
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .init();

    let store = MemoryContacts::new();
    store.add("김대리", "kim@example.com").await?;
    let saver = MemorySaver::new();

    let graph = build_graph(
        Arc::new(MockLlm::new(&[EXTRACT])),
        Arc::new(MockLlm::new(&[GOOD, GOOD])), // 처음 실행과 되돌아간 실행, 두 번 검수한다.
        Arc::new(MockLlm::new(&[])),
        Arc::new(Prompts::new()?),
        Arc::new(store),
    )
    .compile(saver.clone())?;

    // 음성 파일은 mock이 읽지 않지만, 노드가 파일을 읽으므로 빈 파일을 하나 만든다.
    let path = std::env::temp_dir().join("engine-demo.wav");
    std::fs::write(&path, [0u8; 16])?;

    println!("===== 1. 처음 실행 (thread_id: orig) =====");
    graph
        .invoke(
            "orig",
            VoiceMailState {
                thread_id: "orig".into(),
                audio_path: path.to_string_lossy().into_owned(),
                ..Default::default()
            },
        )
        .await?; // 발송 전 승인에서 멈춘다. 
    std::fs::remove_file(&path).ok();
    let first = graph.resume_with("orig", approve).await?; // 승인하고 이어서 실행

    println!("===== 2. 타임트래블: orig의 step 2로 돌아가 본문을 고치고 alt로 이어서 실행 =====");
    graph
        .fork("orig", 2, "alt", |mut s| {
            s.body = "(수정) 내일 3시 회의는 취소합니다.".into();
            s
        })
        .await?;
    graph.resume("alt").await?; // 다시 승인 단계에서 멈춘다. 
    let second = graph.resume_with("alt", approve).await?;

    println!("===== 3. 결과 비교 =====");
    for (name, out) in [("orig", &first), ("alt", &second)] {
        let steps = saver.list(name).await?;
        let nodes: Vec<&str> = steps.iter().map(|c| c.node.as_str()).collect();
        println!("{name}: {}", nodes.join(" -> "));
        println!("  본문: {}", out.body);
    }
    Ok(())
}

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        println!("에러: {e}");
    }
}
