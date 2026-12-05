use super::contacts::Contact;
use serde::{Deserialize, Serialize};

// 검수 한 번의 결과
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    pub round: u8,
    pub score: u8,
    pub feedback: String,
}

// HITL
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Ask {
    
    // 동명이인
    ChooseContact { candidates: Vec<Contact> },

    // 주소록에 없는 이름인데 음성에서 이메일을 들었다. 이 이메일로 새 연락처를 저장할지 묻는다.
    ConfirmContact { email: String },
    // 없는사람
    EnterEmail,

    // 발송확인
    ApproveMail,
}

// HITL: 사람응답 -> 재개할 때 상태를 넣어주면 멈췄던 노드 재실행
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Answer {
    PickContact { id: i32 },
    EnterEmail { email: String },
    Approve,
    Edit { subject: String, body: String },
    Discard,
}

impl Answer {
    pub fn fits(&self, ask: &Ask) -> Result<(), String> {
        match (ask, self) {
            (Ask::ChooseContact { candidates }, Answer::PickContact { id }) => {
                if candidates.iter().any(|c| c.id == *id) {
                    Ok(())
                } else {
                    Err(format!("후보에 없는 연락처 번호입니다.: {id}"))
                }
            }
            // 저장 확인에서도 이메일을 고쳐서 답할 수 있다.
            (Ask::EnterEmail | Ask::ConfirmContact { .. }, Answer::EnterEmail { email }) => {
                if email.trim().contains('@') {
                    Ok(())
                } else {
                    Err("이메일 형식이 아닙니다.".to_string())
                }
            }
            (Ask::ConfirmContact { .. }, Answer::Approve | Answer::Discard) => Ok(()),
            (Ask::ApproveMail, Answer::Approve | Answer::Discard) => Ok(()),
            (Ask::ApproveMail, Answer::Edit { subject, body }) => {
                if subject.trim().is_empty() || body.trim().is_empty() {
                    Err("제목과 본문은 비울 수 없습니다.".to_string())
                } else {
                    Ok(())
                }
            }
            _ => Err("지금 물어본 것과 다른 종류의 답입니다.".to_string()),
        }
    }
}

// 그래프가 들고 다니는 상태. 노드마다 일부를 채워서 다음 노드로 넘긴다.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceMailState {
    pub thread_id: String,
    pub audio_path: String,
    pub transcript: String,
    pub recipient_name: String,
    pub mentioned_email: Option<String>,
    pub subject: String,
    pub body: String,
    pub recipient_email: Option<String>,
    pub contact_action: Option<String>,
    pub quality_score: Option<u8>,
    pub feedback: String,
    pub evaluations: Vec<Evaluation>,
    pub iteration_count: u8,
    pub parse_failures: u8,
    pub result_message: String,
    pub ask: Option<Ask>,
    pub answer: Option<Answer>,
    pub discarded: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip() {
        let s = VoiceMailState {
            recipient_name: "김대리".into(),
            quality_score: Some(4),
            evaluations: vec![Evaluation {
                round: 1,
                score: 4,
                feedback: "".into(),
            }],
            ..Default::default()
        };
        let json = serde_json::to_value(&s).unwrap();
        let back: VoiceMailState = serde_json::from_value(json).unwrap();
        assert_eq!(s, back);
    }

    #[test]
    fn missing_fields_use_defaults() {
        let s: VoiceMailState = serde_json::from_str(r#"{ "recipient_name": "김대리" }"#).unwrap();
        assert_eq!(s.recipient_name, "김대리");
        assert_eq!(s.iteration_count, 0);
        assert!(s.mentioned_email.is_none());
    }

    fn choose() -> Ask {
         Ask::ChooseContact {
             candidates: vec![Contact {
                 id: 7,
                 name: "김대리".into(),
                 email: "a@example.com".into(),
             }],
         }
     }
 
     #[test]
     fn answers_must_fit_the_question() {
         let pick = |id| Answer::PickContact { id };
         let email = |e: &str| Answer::EnterEmail { email: e.into() };
         let edit = |s: &str, b: &str| Answer::Edit { subject: s.into(), body: b.into() };
 
         assert!(pick(7).fits(&choose()).is_ok());
         assert!(pick(8).fits(&choose()).unwrap_err().contains("8")); // 후보에 없는 번호
         assert!(email("kim@example.com").fits(&Ask::EnterEmail).is_ok());
         assert!(email("kim").fits(&Ask::EnterEmail).is_err());
        let confirm = || Ask::ConfirmContact { email: "park@example.com".into() };
        assert!(Answer::Approve.fits(&confirm()).is_ok()); // 저장 확인: 저장, 폐기, 고쳐서 저장
        assert!(Answer::Discard.fits(&confirm()).is_ok());
        assert!(email("fixed@example.com").fits(&confirm()).is_ok());
        assert!(email("fixed").fits(&confirm()).is_err());
        assert!(pick(7).fits(&confirm()).is_err());
        assert!(edit("제목", "본문").fits(&confirm()).is_err());
         assert!(Answer::Approve.fits(&Ask::ApproveMail).is_ok());
         assert!(Answer::Discard.fits(&Ask::ApproveMail).is_ok());
         assert!(edit("제목", "본문").fits(&Ask::ApproveMail).is_ok());
         assert!(edit("제목", " ").fits(&Ask::ApproveMail).is_err());
         // 종류가 다르면 모두 거절한다.
         assert!(Answer::Approve.fits(&Ask::EnterEmail).is_err());
         assert!(pick(7).fits(&Ask::ApproveMail).is_err());
         assert!(email("kim@example.com").fits(&choose()).is_err());
     }
 
     #[test]
     fn ask_and_answer_use_a_kind_tag_in_json() {
         let ask = serde_json::to_value(choose()).unwrap();
         assert_eq!(ask["kind"], "choose_contact");
         assert_eq!(ask["candidates"][0]["id"], 7);
         assert_eq!(serde_json::to_value(Ask::ApproveMail).unwrap()["kind"], "approve_mail");
        let c = serde_json::to_value(Ask::ConfirmContact { email: "p@example.com".into() }).unwrap();
        assert_eq!((c["kind"].as_str(), c["email"].as_str()), (Some("confirm_contact"), Some("p@example.com")));
 
         // 화면이 보내는 모양 그대로 읽힌다.
         let a: Answer = serde_json::from_str(r#"{"kind":"pick_contact","id":7}"#).unwrap();
         assert_eq!(a, Answer::PickContact { id: 7 });
         let a: Answer = serde_json::from_str(r#"{"kind":"approve"}"#).unwrap();
         assert_eq!(a, Answer::Approve);
         let a: Answer = serde_json::from_str(r#"{"kind":"edit","subject":"s","body":"b"}"#).unwrap();
         assert_eq!(a, Answer::Edit { subject: "s".into(), body: "b".into() });
         assert!(serde_json::from_str::<Answer>(r#"{"kind":"hack"}"#).is_err());
     }
 
     #[test]
     fn old_checkpoints_without_the_new_fields_still_load() {
         // U10 이전에 저장된 상태에는 ask, answer, discarded가 없다.
         let s: VoiceMailState = serde_json::from_str(r#"{"recipient_name":"김대리","body":"x"}"#).unwrap();
         assert_eq!((s.ask, s.answer, s.discarded), (None, None, false));
     }    
}
