use super::contacts::ContactStore;
use super::state::{Answer, Ask, VoiceMailState};
use crate::engine::Result;

// 주소록에서 수신자의 이메일을 정한다.
// - 이름이 정확히 1건: 그 이메일을 쓴다.
// - 0건이고 음성에서 이메일을 말했다: 바로 등록하지 않고, 저장해도 되는지 사람에게 묻는다. (ConfirmContact)
//   승인하면 등록하고, 이메일을 고쳐 답하면 고친 것을 등록하고, 폐기하면 등록도 발송도 하지 않고 끝낸다.
// - 그 외(0건인데 이메일도 없음, 동명이인 여러 명): 에러로 끝내지 않고 사람에게 묻는다. (ask를 적어두고 멈춘다.)
// 다시 실행(재개)해도 안전하다. 처음에 등록했으면 두 번째는 "existing"으로 찾는다.

pub async fn sync_contacts<C: ContactStore>(
    store: &C,
    mut s: VoiceMailState,
) -> Result<VoiceMailState> {
    let name = s.recipient_name.trim().to_string();
    if name.is_empty() {
        return Err("수신자의 이름이 비어있습니다.".into());
    }

    // 사람이 답을 주면 그 답으로 정하고 끝낸다.
    if let Some(answer) = s.answer.take() {
        match answer {
            Answer::PickContact { id } => {
                let picked = store
                    .find_by_name(&name)
                    .await?
                    .into_iter()
                    .find(|c| c.id == id)
                    .ok_or("고른 연락처를 찾지 못했습니다.")?;
                s.recipient_email = Some(picked.email);
                s.contact_action = Some("existing".into());
            }
            Answer::EnterEmail { email } => {
                let email = email.trim();
                if !email.contains("@") {
                    return Err("이메일 형식이 아닙니다.".into());
                }
                let c = store.add(&name, email).await?;
                s.recipient_email = Some(c.email);
                s.contact_action = Some("created".into());
            }
            // 아래 두 답은 저장 확인(ConfirmContact)에 대한 답일 때만 받는다.
            Answer::Approve => {
                let Some(Ask::ConfirmContact { email }) = s.ask.clone() else {
                    return Err("주소록 확인 단계에서 받을 수 없는 답입니다.".into());
                };
                let c = store.add(&name, &email).await?;
                s.recipient_email = Some(c.email);
                s.contact_action = Some("created".into());
            }
            Answer::Discard => {
                if !matches!(s.ask, Some(Ask::ConfirmContact { .. })) {
                    return Err("주소록 확인 단계에서 받을 수 없는 답입니다.".into());
                }
                s.discarded = true;
                s.result_message = "폐기됨: 새 연락처를 저장하지 않기로 해서 이 메일을 보내지 않습니다.".into();
            }
            _ => return Err("주소록 확인 단계에서 받을 수 없는 답입니다.".into()),
        }
        s.ask = None;
        return Ok(s);
    }

    // 이전 질의가 있어도 지금 상태로 재판단 (그 사이 연락처 추가가 있을 수 있으므로)
    s.ask = None;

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
            Some(email) => s.ask = Some(Ask::ConfirmContact { email }),
            None => s.ask = Some(Ask::EnterEmail),
        },
        _ => {
            s.ask = Some(Ask::ChooseContact { candidates: found.clone(), })
        }
    }
    Ok(s)
}

// 발송 직전에 사람 승인을 받는다.
pub async fn approve_mail(mut s: VoiceMailState) -> Result<VoiceMailState> {
    match s.answer.take() {
        None => s.ask = Some(Ask::ApproveMail),
        Some(Answer::Approve) => s.ask = None,
        Some(Answer::Edit { subject, body }) => {
            if subject.trim().is_empty() || body.trim().is_empty() {
                return Err("제목과 본문을 비울 수 없습니다.".into());
            }
            s.subject = subject;
            s.body = body;
            s.ask = None;
        }
        Some(Answer::Discard) => {
            s.ask = None;
            s.discarded = true;
            s.result_message = "폐기됨: 사용자가 이 메일을 보내지 않기로 했습니다.".into();
        }
        Some(_) => return Err("발송 승인 단계에서 예상치 못한 답입니다.".into()),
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

    fn answered(mut s: VoiceMailState, a: Answer) -> VoiceMailState {
         s.answer = Some(a);
         s
     }

    #[tokio::test]
    async fn binds_existing_contact() {
        let store = MemoryContacts::new();
        store.add("김대리", "kim@example.com").await.unwrap();
        let out = sync_contacts(&store, state("김대리", None)).await.unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
        assert_eq!(out.contact_action.as_deref(), Some("existing"));
        assert_eq!(out.ask, None);
    }

    #[tokio::test]
    async fn mentioned_email_asks_before_saving_a_new_contact() {
        let store = MemoryContacts::new();
        let out = sync_contacts(&store, state("박과장", Some(" park@example.com "))).await.unwrap();
        assert_eq!(out.ask, Some(Ask::ConfirmContact { email: "park@example.com".into() }));
        assert_eq!((out.recipient_email, out.contact_action), (None, None));
        assert!(store.find_by_name("박과장").await.unwrap().is_empty()); // 승인 전에는 저장하지 않는다
    }

    #[tokio::test]
    async fn approving_the_confirmation_saves_the_mentioned_email() {
        let store = MemoryContacts::new();
        let asked = sync_contacts(&store, state("박과장", Some("park@example.com"))).await.unwrap();
        let out = sync_contacts(&store, answered(asked, Answer::Approve)).await.unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("park@example.com"));
        assert_eq!(out.contact_action.as_deref(), Some("created"));
        assert_eq!((out.ask, out.answer, out.discarded), (None, None, false));
        assert_eq!(store.find_by_name("박과장").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn correcting_the_email_saves_the_corrected_one() {
        let store = MemoryContacts::new();
        let asked = sync_contacts(&store, state("박과장", Some("pak@example.com"))).await.unwrap();
        let fixed = Answer::EnterEmail { email: "park@example.com".into() };
        let out = sync_contacts(&store, answered(asked, fixed)).await.unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("park@example.com"));
        let saved = store.find_by_name("박과장").await.unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].email, "park@example.com"); // 음성에서 들은 틀린 이메일은 저장되지 않았다
    }

    #[tokio::test]
    async fn discarding_the_confirmation_saves_nothing_and_marks_the_run_discarded() {
        let store = MemoryContacts::new();
        let asked = sync_contacts(&store, state("박과장", Some("park@example.com"))).await.unwrap();
        let out = sync_contacts(&store, answered(asked, Answer::Discard)).await.unwrap();
        assert!(out.discarded);
        assert!(out.result_message.contains("폐기"));
        assert_eq!((out.ask, out.recipient_email), (None, None));
        assert!(store.find_by_name("박과장").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn approve_and_discard_are_rejected_unless_a_confirmation_is_pending() {
        let store = MemoryContacts::new();
        // 물어본 것이 없거나(처음), 이메일 입력을 물은 상태에서는 받을 수 없다.
        let asked_email = sync_contacts(&store, state("박과장", None)).await.unwrap();
        for a in [Answer::Approve, Answer::Discard] {
            assert!(sync_contacts(&store, answered(state("박과장", Some("park@example.com")), a.clone())).await.is_err());
            assert!(sync_contacts(&store, answered(asked_email.clone(), a)).await.is_err());
        }
        assert!(store.find_by_name("박과장").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn unknown_name_without_email_asks_for_an_email() {
        let store = MemoryContacts::new();
        let out = sync_contacts(&store, state("박과장", None)).await.unwrap();
         assert_eq!(out.ask, Some(Ask::EnterEmail));
         assert_eq!(out.recipient_email, None);
         assert!(store.find_by_name("박과장").await.unwrap().is_empty()); // 아직 등록하지 않았다
     }

    #[tokio::test]
    async fn invalid_mentioned_email_counts_as_missing() {
        let store = MemoryContacts::new();
        let out = sync_contacts(&store, state("박과장", Some("park at example"))).await.unwrap();
         assert_eq!(out.ask, Some(Ask::EnterEmail));
        assert!(store.find_by_name("박과장").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn ambiguous_name_asks_to_choose() {
        let store = MemoryContacts::new();
        store.add("김대리", "a@example.com").await.unwrap();
        store.add("김대리", "b@example.com").await.unwrap();
        let out = sync_contacts(&store, state("김대리", None)).await.unwrap();
        match out.ask {
            Some(Ask::ChooseContact { candidates }) => {
                assert_eq!(candidates.len(), 2);
                assert_eq!(candidates[1].email, "b@example.com");
            }
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn picked_contact_is_used_and_the_question_is_cleared() {
        let store = MemoryContacts::new();
        store.add("김대리", "a@example.com").await.unwrap();
        let b = store.add("김대리", "b@example.com").await.unwrap();
        let asked = sync_contacts(&store, state("김대리", None)).await.unwrap();
        let out = sync_contacts(&store, answered(asked, Answer::PickContact { id: b.id }))
            .await
            .unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("b@example.com"));
        assert_eq!(out.contact_action.as_deref(), Some("existing"));
        assert_eq!((out.ask, out.answer), (None, None));
    }

    #[tokio::test]
    async fn entered_email_registers_a_new_contact() {
        let store = MemoryContacts::new();
        let asked = sync_contacts(&store, state("박과장", None)).await.unwrap();
        let out = sync_contacts(
            &store,
            answered(asked, Answer::EnterEmail { email: " park@example.com ".into() }),
        )
        .await
        .unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("park@example.com"));
        assert_eq!(out.contact_action.as_deref(), Some("created"));
        assert_eq!(out.ask, None);
        assert_eq!(store.find_by_name("박과장").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn bad_answers_are_errors_and_register_nothing() {
        let store = MemoryContacts::new();
        let s = state("박과장", None);
        let bad_email = Answer::EnterEmail { email: "nope".into() };
        assert!(sync_contacts(&store, answered(s.clone(), bad_email)).await.is_err());
        assert!(sync_contacts(&store, answered(s.clone(), Answer::PickContact { id: 99 })).await.is_err());
        assert!(sync_contacts(&store, answered(s, Answer::Approve)).await.is_err());
        assert!(store.find_by_name("박과장").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn rerun_after_the_contact_appeared_clears_the_old_question() {
        let store = MemoryContacts::new();
        let asked = sync_contacts(&store, state("박과장", None)).await.unwrap();
        assert_eq!(asked.ask, Some(Ask::EnterEmail));
        store.add("박과장", "park@example.com").await.unwrap(); // 그사이 누가 추가했다
        let out = sync_contacts(&store, asked).await.unwrap();
        assert_eq!(out.recipient_email.as_deref(), Some("park@example.com"));
        assert_eq!(out.ask, None);
    }

    #[tokio::test]
    async fn rerun_does_not_duplicate() {
        let store = MemoryContacts::new();
        let asked = sync_contacts(&store, state("박과장", Some("park@example.com"))).await.unwrap();
        let first = sync_contacts(&store, answered(asked, Answer::Approve)).await.unwrap();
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

    fn mail() -> VoiceMailState {
        VoiceMailState {
            subject: "회의 확인".into(),
            body: "내일 3시 회의 가능하신지요.".into(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn approval_first_asks_then_approve_passes() {
        let asked = approve_mail(mail()).await.unwrap();
        assert_eq!(asked.ask, Some(Ask::ApproveMail));
        let out = approve_mail(answered(asked, Answer::Approve)).await.unwrap();
        assert_eq!((out.ask.clone(), out.discarded), (None, false));
        assert_eq!(out.subject, "회의 확인"); // 그대로
    }

    #[tokio::test]
    async fn approval_with_edit_replaces_subject_and_body() {
        let asked = approve_mail(mail()).await.unwrap();
        let edit = Answer::Edit { subject: "회의 취소".into(), body: "내일 회의는 취소합니다.".into() };
        let out = approve_mail(answered(asked, edit)).await.unwrap();
        assert_eq!(out.subject, "회의 취소");
        assert_eq!(out.body, "내일 회의는 취소합니다.");
        assert_eq!(out.ask, None);

        let blank = Answer::Edit { subject: " ".into(), body: "x".into() };
        assert!(approve_mail(answered(mail(), blank)).await.is_err());
    }

    #[tokio::test]
    async fn approval_with_discard_marks_the_run_as_discarded() {
        let asked = approve_mail(mail()).await.unwrap();
        let out = approve_mail(answered(asked, Answer::Discard)).await.unwrap();
        assert!(out.discarded);
        assert!(out.result_message.contains("폐기"));
        assert_eq!(out.ask, None);
        assert!(approve_mail(answered(mail(), Answer::PickContact { id: 1 })).await.is_err());
    }
}