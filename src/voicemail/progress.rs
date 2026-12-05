use crate::engine::event::Event;

// 노드 이름표
pub fn label(node: &str) -> &str {
    match node {
        "process_audio" => "음성 분석",
        "sync_contacts" => "주소록 확인",
        "critique_draft" => "초안 검수",
        "refine_draft" => "초안 보완",
        "approve_mail" => "발송 전 승인",
        "send_email" => "메일 발송",
        other => other,
    }
}

// 이벤트 이름표
pub fn describe(e: &Event) -> String {
    match e {
        Event::NodeStarted { node, .. } => format!("{} 중...", label(node)),
        Event::NodeFinished { node, .. } => format!("{} 완료", label(node)),
        Event::NodeFailed { node, error, .. } => format!("{} 실패: {error}", label(node)),
        Event::Paused { node, .. } => format!("{} 단계에서 사람의 확인을 기다립니다.", label(node)),
        Event::Finished { .. } => "모든 단계가 끝났습니다.".to_string(),
        Event::LimitReached { limit, .. } => format!("반복 제한({limit}번)을 넘어 중단했습니다."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id() -> String {
        "t".to_string()
    }

    #[test]
    fn known_node_gets_friendly_label() {
        let e = Event::NodeStarted {
            thread_id: id(),
            node: "process_audio".into(),
            step: 1,
        };
        assert_eq!(describe(&e), "음성 분석 중...");
    }

    #[test]
    fn unknown_node_is_shown_as_is() {
        let e = Event::NodeFinished {
            thread_id: id(),
            node: "mystery".into(),
            step: 1,
        };
        assert_eq!(describe(&e), "mystery 완료");
    }

    #[test]
    fn failure_includes_the_error_text() {
        let e = Event::NodeFailed {
            thread_id: id(),
            node: "sync_contacts".into(),
            step: 2,
            error: "주소록에 없습니다".into(),
        };
        assert_eq!(describe(&e), "주소록 확인 실패: 주소록에 없습니다");
    }

    #[test]
    fn pause_finish_and_limit_have_messages() {
        let p = Event::Paused {
            thread_id: id(),
            node: "send_email".into(),
        };
        assert_eq!(describe(&p), "메일 발송 단계에서 사람의 확인을 기다립니다.");
        let a = Event::Paused { thread_id: id(), node: "approve_mail".into(), };
        assert_eq!(describe(&a), "발송 전 승인 단계에서 사람의 확인을 기다립니다.");
        assert!(describe(&Event::Finished { thread_id: id() }).contains("끝났"));
        let l = Event::LimitReached {
            thread_id: id(),
            limit: 25,
        };
        assert!(describe(&l).contains("25"));
    }
}