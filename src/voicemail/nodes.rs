use super::contacts::ContactStore;
use super::state::VoiceMailState;
use crate::engine::Result;

// 주소록에서 수신자의 이메일을 정한다.
// - 이름이 정확히 1건: 그 이메일을 쓴다.
// - 0건이고 음성에서 이메일을 말했다: 새 연락처로 등록한다.
// - 그 외(0건인데 이메일도 없음, 동명이인 여러 명): 사람에게 묻는 HITL로 바꾼다.
// 다시 실행(재개)해도 안전하다. 처음에 등록했으면 두 번째는 "existing"으로 찾는다.

pub async fn sync_contacts<C: ContactStore>(
    store: &C,
    mut s: VoiceMailState,
) -> Result<VoiceMailState> {
    let name = s.recipient_name.trim().to_string();
    if name.is_empty() {
        return Err("수신자의 이름이 비어있습니다.".into());
    }

    // 음성에서 말한 이메일 비었거나 형식이 맞지 않으면 없는 것으로 본다.
    let mentioned = s
        .mentioned_email
        .as_deref()
        .map(str::trim)
        .filter(|e| e.contains('@'))
        .map(String::from);

    let found = store.find_by_name(&name).await?;
    match found.as_slice() {
        [one] => {
            s.recipient_email = Some(one.email.clone());
            s.contact_action = Some("existing".into());
        }
        [] => match mentioned {
            Some(email) => {
                let c = store.add(&name, &email).await?;
                s.recipient_email = Some(c.email);
                s.contact_action = Some("created".into());
            }
            None => {
                return Err(format!(
                    "주소록에 '{name}'이 없고 음성에 이메일도 없습니다."
                )
                .into());
            }
        },
        _ => {
            return Err(format!(
                "주소록에 '{name}'이 {}명 있습니다.",
                found.len()
            )
            .into());
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voicemail::contacts::MemoryContacts;

    fn state(name: &str, email: Option<&str>) -> VoiceMailState {
        VoiceMailState {
            recipient_name: name.into(),
            mentioned_email: email.map(String::from),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn binds_existing_contact() {
        let store = MemoryContacts::new();
        store.add("김대리", "kim@example.com").await.unwrap();
        let out = sync_contacts(&store, state("김대리", None)).await.unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
        assert_eq!(out.contact_action.as_deref(), Some("existing"));
    }

    #[tokio::test]
    async fn registers_new_contact_from_mentioned_email() {
        let store = MemoryContacts::new();
        let out = sync_contacts(&store, state("박과장", Some("park@example.com"))).await.unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("park@example.com"));
        assert_eq!(out.contact_action.as_deref(), Some("created"));
        assert_eq!(store.find_by_name("박과장").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn unknown_name_without_email_is_an_error() {
        let store = MemoryContacts::new();
        assert!(sync_contacts(&store, state("박과장", None)).await.is_err());
    }

    #[tokio::test]
    async fn invalid_mentioned_email_counts_as_missing() {
        let store = MemoryContacts::new();
        assert!(sync_contacts(&store, state("박과장", Some("park at example"))).await.is_err());
        assert!(store.find_by_name("박과장").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn ambiguous_name_is_an_error() {
        let store = MemoryContacts::new();
        store.add("김대리", "a@example.com").await.unwrap();
        store.add("김대리", "b@example.com").await.unwrap();
        assert!(sync_contacts(&store, state("김대리", None)).await.is_err());
    }

    #[tokio::test]
    async fn rerun_does_not_duplicate() {
        let store = MemoryContacts::new();
        let first = sync_contacts(&store, state("박과장", Some("park@example.com"))).await.unwrap();
        assert_eq!(first.contact_action.as_deref(), Some("created"));
        let second = sync_contacts(&store, state("박과장", Some("park@example.com"))).await.unwrap();
        assert_eq!(second.contact_action.as_deref(), Some("existing"));
        assert_eq!(store.find_by_name("박과장").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn empty_name_is_an_error() {
        let store = MemoryContacts::new();
        assert!(sync_contacts(&store, state("  ", None)).await.is_err());
    }
}