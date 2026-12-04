// 주소록에 김대리 연락처 추가
use voice_mail_agent::engine::Result;
use voice_mail_agent::voicemail::contacts::{ContactStore, PgContacts};

async  fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [name, email] = args.as_slice() else {
        return Err("사용법: cargo run --example add_contact -- 이름 이메일".into());
    };
    let url = std::env::var("DATABASE_URL")
        .map_err(|_| "환경변수 DATABASE_URL이 없습니다.")?;
    let store = PgContacts::connect(&url).await?;

    // TODO: 같은 이름이 둘이 되면 에러 발생하므로 임시 제어
    if !store.find_by_name(name).await?.is_empty() {
        return Err(format!("'{name}'은 이미 주소록에 있습니다.").into());
    }
    let c = store.add(name, email).await?;
    println!("등록: id={} 이름={} 이메일={}", c.id, c.name, c.email);
    Ok(())
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    if let Err(e) = run().await {
        println!("에러: {e}");
    }
}