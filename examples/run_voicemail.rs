use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use voice_mail_agent::engine::Result;
use voice_mail_agent::engine::checkpoint::Checkpointer;
use voice_mail_agent::engine::postgres::PostgresSaver;
use voice_mail_agent::llm::gemini::GeminiLlm;
use voice_mail_agent::llm::luna::LunaLlm;
use voice_mail_agent::prompts::Prompts;
use voice_mail_agent::voicemail::contacts::PgContacts;
use voice_mail_agent::voicemail::graph::build_graph;
use voice_mail_agent::voicemail::progress::describe;
use voice_mail_agent::voicemail::state::VoiceMailState;

async fn run() -> Result<()> {
    let audio_path = std::env::args()
        .nth(1)
        .ok_or("사용법: cargo run --example run_voicemail -- samples/memo1.wav")?;
    let url = std::env::var("DATABASE_URL")
        .map_err(|_| "환경변수 DATABASE_URL이 없습니다.")?;

    let saver = PostgresSaver::connect(&url).await?;
    let graph = build_graph(
        Arc::new(GeminiLlm::from_env("AUDIO_MODEL")?),
        Arc::new(LunaLlm::from_env("CRITIQUE_MODEL")?),
        Arc::new(LunaLlm::from_env("REFINE_MODEL")?),
        Arc::new(Prompts::new()?),
        Arc::new(PgContacts::connect(&url).await?),
    )
    .compile(saver.clone())?
    .with_on_event(|e| println!("[진행] {}", describe(e)));

    let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let thread_id = format!("run-{nanos}");
    println!("thread_id: {thread_id}");

    let state = VoiceMailState {
        thread_id: thread_id.clone(),
        audio_path,
        ..Default::default()
    };
    let result = graph.invoke(&thread_id, state).await;

    // 성공이든 실패든 어디까지 저장됐는지 보여준다.
    let saved = saver.list(&thread_id).await?;
    let nodes: Vec<&str> = saved.iter().map(|c| c.node.as_str()).collect();
    println!("저장된 체크포인트 {}개: {}", saved.len(), nodes.join(" -> "));

    let out = result?;
    println!("기록: {}", out.transcript);
    println!(
        "받는 사람: {} <{}> ({})",
        out.recipient_name,
        out.recipient_email.as_deref().unwrap_or("-"),
        out.contact_action.as_deref().unwrap_or("-")
    );
    println!("결과: {}", out.result_message);
    Ok(())
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    if let Err(e) = run().await {
        println!("에러: {e}");
    }
}