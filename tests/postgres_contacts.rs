use std::time::{SystemTime, UNIX_EPOCH};
use voice_mail_agent::voicemail::contacts::{ContactStore, PgContacts};
use voice_mail_agent::voicemail::nodes::sync_contacts;
use voice_mail_agent::voicemail::state::VoiceMailState;

// .env의 DATABASE_URL로 DB에 연결한다. contacts 테이블이 없으면 만든다.
async fn connect() -> PgContacts {
    dotenvy::dotenv().ok();
    let url = std::env::var("DATABASE_URL").expect("DATABASE_URL이 없습니다 (.env를 확인하세요)");
    PgContacts::connect(&url).await.unwrap()
}

// 실행할 때마다 다른 이름을 써서, 이전 테스트 기록과 겹치지 않게 한다.
fn new_name() -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    format!("test-contact-{nanos}")
}

#[tokio::test]
async fn add_then_find() {
    let store = connect().await;
    let name = new_name();
    let added = store.add(&name, "t@example.com").await.unwrap();

    let found = store.find_by_name(&name).await.unwrap();
    assert_eq!(found, vec![added]);
    assert!(store.find_by_name(&new_name()).await.unwrap().is_empty());
}

#[tokio::test]
async fn sync_creates_once_then_finds() {
    let store = connect().await;
    let name = new_name();
    let s = VoiceMailState {
        recipient_name: name.clone(),
        mentioned_email: Some("new@example.com".into()),
        ..Default::default()
    };

    let first = sync_contacts(&store, s.clone()).await.unwrap();
    assert_eq!(first.contact_action.as_deref(), Some("created"));
    let second = sync_contacts(&store, s).await.unwrap();
    assert_eq!(second.contact_action.as_deref(), Some("existing"));
    assert_eq!(store.find_by_name(&name).await.unwrap().len(), 1);
}
