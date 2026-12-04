use voice_mail_agent::engine::Result;
use voice_mail_agent::llm::{Llm, LlmRequest, gemini::GeminiLlm, luna::LunaLlm};

async fn ask(which: &str) -> Result<String> {
    let req = LlmRequest::text("JSON으로 {\"ok\": true}만 답해.");
    match which {
        "luna" => LunaLlm::from_env("CRITIQUE_MODEL")?.complete(req).await,
        "gemini" => GeminiLlm::from_env("AUDIO_MODEL")?.complete(req).await,
        _ => Err("사용법: cargo run --example llm_check -- luna|gemini".into()),
    }
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();

    let which = std::env::args().nth(1).unwrap_or_default();
    match ask(&which).await {
        Ok(text) => println!("응답: {text}"),
        Err(e) => println!("에러: {e}"),
    }
}
