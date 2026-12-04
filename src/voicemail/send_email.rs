use super::state::VoiceMailState;
use crate::engine::Result;

// 메일 발송 (콘솔 기록)
pub async fn send_email(mut s: VoiceMailState) -> Result<VoiceMailState> {
    let to = s
        .recipient_email
        .clone()
        .ok_or("수신자 이메일이 정해지지 않았습니다.")?;
    println!(
        "[send_email] 받는 사람: {} <{to}>\n제목: {}\n{}",
        s.recipient_name, s.subject, s.body
    );
    s.result_message = format!("발송 완료 (콘솔 로그만, 실제 발송 아님): {to}");
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn logs_and_sets_message() {
        let s = VoiceMailState {
            recipient_name: "김대리".into(),
            recipient_email: Some("kim@example.com".into()),
            ..Default::default()
        };
        let out = send_email(s).await.unwrap();
        assert!(out.result_message.contains("kim@example.com"));
        assert!(out.result_message.contains("실제 발송 아님"));
    }

    #[tokio::test]
    async fn needs_recipient_email() {
        assert!(send_email(VoiceMailState::default()).await.is_err());
    }
}