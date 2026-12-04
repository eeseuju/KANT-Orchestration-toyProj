use serde::{Deserialize, Serialize};

// 검수 한 번의 결과
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    pub round: u8,
    pub score: u8,
    pub feedback: String,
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
}
