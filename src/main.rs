use std::path::PathBuf;
use std::sync::Arc;
use voice_mail_agent::api::{AppState, router};
use voice_mail_agent::engine::Result;
use voice_mail_agent::engine::postgres::PostgresSaver;
use voice_mail_agent::llm::gemini::GeminiLlm;
use voice_mail_agent::llm::luna::LunaLlm;
use voice_mail_agent::prompts::Prompts;
use voice_mail_agent::voicemail::contacts::PgContacts;

async fn run() -> Result<()> {
    let url = std::env::var("DATABASE_URL")
        .map_err(|_| "환경변수 DATABASE_URL이 없습니다.")?;

    // 체크포인트 저장소와 주소록이 연결 풀 하나를 같이 쓴다.
    let saver = PostgresSaver::connect(&url).await?;
    let store = PgContacts::with_pool(saver.pool().clone()).await?;

    let audio_dir = PathBuf::from(std::env::var("AUDIO_DIR").unwrap_or_else(|_| "samples".into()));
    let state = AppState {
        audio: Arc::new(GeminiLlm::from_env("AUDIO_MODEL")?),
        critique: Arc::new(LunaLlm::from_env("CRITIQUE_MODEL")?),
        refine: Arc::new(LunaLlm::from_env("REFINE_MODEL")?),
        prompts: Arc::new(Prompts::new()?),
        store: Arc::new(store),
        saver,
        audio_dir: audio_dir.clone(),
        runs: Default::default(),
    };

    // 기본은 내 컴퓨터에서만 접속된다. (인증이 없어서 바깥에 열지 않음)
    let addr = std::env::var("BIND_ADDR").unwrap_or_else(|_| "127.0.0.1:3000".into());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!(
        "서버 시작: http://{addr} (음성 폴더: {})",
        audio_dir.display()
    );
    // shortcut: Ctrl+C로 바로 꺼져 진행 중인 요청을 기다리지 않는다. 운영하려면 with_graceful_shutdown을 쓴다.
    axum::serve(listener, router(state)).await?;
    Ok(())
}

// 개발자용 기록(tracing)을 터미널에 찍도록 켠다.
// LOG_LEVEL(error, warn, info, debug, trace)로 단계를 고른다. 없거나 잘못 쓰면 info.
fn init_logging() {
    let level = std::env::var("LOG_LEVEL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(tracing::Level::INFO);
    tracing_subscriber::fmt().with_max_level(level).init();
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    init_logging();
    if let Err(e) = run().await {
        println!("에러: {e}");
    }
}