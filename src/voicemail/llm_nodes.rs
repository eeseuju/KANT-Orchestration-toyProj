use super::state::{Evaluation, VoiceMailState};
use crate::engine::Result;
use crate::llm::{Audio, Llm, LlmRequest};
use crate::prompts::Prompts;
use minijinja::context;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use std::path::Path;

// 요청 전체가 20MB를 넘으면 안 되기 때문에 base64 기준으로 원본은 14MB까지만 받는다.
pub(crate) const MAX_AUDIO_BYTES: usize = 14 * 1024 * 1024;

// 모델 답을 JSON으로 읽지 못했을 때 같은 노드를 다시 실행하는 최대 횟수
pub const MAX_PARSE_RETRIES: u8 = 1;

// 모델이 반환하는 JSON 모양
#[derive(Deserialize)]
struct Extracted {
    transcript: String,
    recipient_name: String,
    mentioned_email: Option<String>,
    subject: String,
    body: String,
}

#[derive(Deserialize)]
struct Critique {
    score: u8,
    feedback: String,
}

#[derive(Deserialize)]
struct Refined {
    subject: String,
    body: String,
}

// 모델의 응답을 구조체로 읽는다. 실패하면 답의 앞 부분을 에러에 담는다.
fn parse_json<T: DeserializeOwned>(reply: &str, what: &str) -> std::result::Result<T, String> {
    serde_json::from_str(reply).map_err(|e| {
        let head: String = reply.chars().take(200).collect();
        format!("{what} 답을 JSON으로 읽지 못했습니다.: {e} / {head}")
    })
}

// JSON 읽기에 실패했을 때: 아직 재시도 횟수가 남았다면 횟수만 올리고 Ok 반환
// 횟수를 다 썼으면 에러로 종료
fn retry_or_fail(mut s: VoiceMailState, why: String) -> Result<VoiceMailState> {
    if s.parse_failures < MAX_PARSE_RETRIES {
        s.parse_failures += 1;
        // 이유 글(why)에는 모델 답의 앞부분이 들어 있어서 남기지 않는다. 횟수만 남긴다.
        tracing::warn!(parse_failures = s.parse_failures, "답을 JSON으로 읽지 못해 다시 시도합니다");
        Ok(s)
    } else {
        Err(format!("{why} (재시도 {MAX_PARSE_RETRIES}번 뒤 실패)").into())
    }
}

// 파일 확장자로 음성 형식을 정한다.
pub(crate) fn mime_for(path: &str) -> Result<&'static str> {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "wav" => Ok("audio/wav"),
        "mp3" => Ok("audio/mp3"),
        "m4a" => Ok("audio/m4a"),
        "aac" => Ok("audio/aac"),
        "ogg" => Ok("audio/ogg"),
        "flac" => Ok("audio/flac"),
        "webm" => Ok("audio/webm"),
        _ => Err(format!(
            "지원하지 않는 음성 형식입니다: '{path}' (wav, mp3, m4a, aac, ogg, flac, webm)"
        )
        .into()),
    }
}

// 음성을 모델에 넣어 메일 초안을 뽑고 상태에 채운다.
pub async fn process_audio<L: Llm>(
    llm: &L,
    prompts: &Prompts,
    mut s: VoiceMailState,
) -> Result<VoiceMailState> {
    let mime = mime_for(&s.audio_path)?;

    // 파일을 통째로 읽는 동기식 조회 -> std::fs
    // 큰 파일을 읽어야 해서 비동기로 바꿔야 할 때 -> tokio::fs
    let data = std::fs::read(&s.audio_path)
        .map_err(|e| format!("음성 파일을 읽지 못했습니다. '{}': {e}", s.audio_path))?;

    if data.len() > MAX_AUDIO_BYTES {
        return Err(format!(
            "음성 파일이 너무 큽니다. (현재 {}바이트, 최대 {MAX_AUDIO_BYTES}바이트)",
            data.len()
        )
        .into());
    }

    let prompt = prompts.render("extract", context! {})?;
    let req = LlmRequest {
        prompt,
        audio: Some(Audio {
            mime: mime.into(),
            data,
        }),
    };
    let e: Extracted = match parse_json(&llm.complete(req).await?, "음성 추출") {
        Ok(e) => e,
        Err(why) => return retry_or_fail(s, why),
    };

    if e.body.trim().is_empty() {
        return Err("추출한 메일 본문이 비어 있습니다.".into());
    }

    s.parse_failures = 0;
    s.transcript = e.transcript;
    s.recipient_name = e.recipient_name;
    s.mentioned_email = e.mentioned_email;
    s.subject = e.subject;
    s.body = e.body;
    Ok(s)
}

// 초안을 1~5점으로 채점하고 점수와 피드백을 상태와 이력에 남긴다.
pub async fn critique_draft<L: Llm>(
    llm: &L,
    prompts: &Prompts,
    mut s: VoiceMailState,
) -> Result<VoiceMailState> {
    let prompt = prompts.render(
        "critique",
        context! {
            transcript => &s.transcript,
            recipient_name => &s.recipient_name,
            subject => &s.subject,
            body => &s.body,
        },
    )?;
    let c: Critique = match parse_json(&llm.complete(LlmRequest::text(prompt)).await?, "검수") {
        Ok(c) => c,
        Err(why) => return retry_or_fail(s, why),
    };
    if !(1..=5).contains(&c.score) {
        return Err(format!("검수 점수가 1~5 범위를 벗어났습니다.: {}", c.score).into());
    }

    s.parse_failures = 0;
    s.evaluations.push(Evaluation {
        round: s.iteration_count + 1,
        score: c.score,
        feedback: c.feedback.clone(),
    });
    s.quality_score = Some(c.score);
    s.feedback = c.feedback;
    Ok(s)
}

// 피드백을 반영해 제목과 본문을 다시 쓰고 보완 횟수를 늘린다.
pub async fn refine_draft<L: Llm>(
    llm: &L,
    prompts: &Prompts,
    mut s: VoiceMailState,
) -> Result<VoiceMailState> {
    let prompt = prompts.render(
        "refine",
        context! {
            recipient_name => &s.recipient_name,
            subject => &s.subject,
            body => &s.body,
            feedback => &s.feedback,
            round => s.iteration_count + 1,
        },
    )?;

    let r: Refined = match parse_json(&llm.complete(LlmRequest::text(prompt)).await?, "보완") {
        Ok(r) => r,
        Err(why) => return retry_or_fail(s, why),
    };
    if r.body.trim().is_empty() {
        return Err("보완할 메일 본문이 비어 있습니다.".into());
    }

    s.parse_failures = 0;
    s.subject = r.subject;
    s.body = r.body;
    s.iteration_count += 1;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::mock::MockLlm;
    use std::time::{SystemTime, UNIX_EPOCH};

    const EXTRACT: &str = r#"{"transcript":"내일 3시 회의 확인","recipient_name":"김대리","mentioned_email":null,"subject":"회의 확인","body":"내일 3시 회의 가능하신지요."}"#;

    // 내용이 아무거나인 임시 음성 파일을 만든다. (mock은 내용을 보지 않는다)
    fn temp_audio(ext: &str) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("vm-test-{nanos}.{ext}"));
        std::fs::write(&path, [0u8; 16]).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn draft() -> VoiceMailState {
        VoiceMailState {
            transcript: "내일 3시 회의 확인".into(),
            recipient_name: "김대리".into(),
            subject: "회의 확인".into(),
            body: "내일 3시 회의 가능하신지요.".into(),
            feedback: "마감 기한을 적어 주세요".into(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn process_audio_fills_state() {
        let llm = MockLlm::new(&[EXTRACT]);
        let path = temp_audio("wav");
        let s = VoiceMailState {
            audio_path: path.clone(),
            ..Default::default()
        };
        let out = process_audio(&llm, &Prompts::new().unwrap(), s)
            .await
            .unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(out.recipient_name, "김대리");
        assert_eq!(out.subject, "회의 확인");
        assert_eq!(out.mentioned_email, None);
        assert!(out.transcript.contains("3시"));
        assert!(llm.prompts()[0].contains("recipient_name")); // extract.j2가 쓰였다
    }

    #[tokio::test]
    async fn process_audio_rejects_unknown_extension_before_calling_llm() {
        let llm = MockLlm::new(&[EXTRACT]);
        let s = VoiceMailState {
            audio_path: "memo.txt".into(),
            ..Default::default()
        };
        assert!(
            process_audio(&llm, &Prompts::new().unwrap(), s)
                .await
                .is_err()
        );
        assert!(llm.prompts().is_empty());
    }

    #[tokio::test]
    async fn process_audio_missing_file_is_an_error() {
        let llm = MockLlm::new(&[EXTRACT]);
        let s = VoiceMailState {
            audio_path: "no-such-file.wav".into(),
            ..Default::default()
        };
        assert!(
            process_audio(&llm, &Prompts::new().unwrap(), s)
                .await
                .is_err()
        );
        assert!(llm.prompts().is_empty());
    }

    #[tokio::test]
    async fn process_audio_bad_json_asks_for_retry() {
        let llm = MockLlm::new(&["JSON이 아닙니다"]);
        let path = temp_audio("mp3");
        let s = VoiceMailState {
            audio_path: path.clone(),
            ..Default::default()
        };
        let out = process_audio(&llm, &Prompts::new().unwrap(), s)
            .await
            .unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(out.parse_failures, 1);
        assert_eq!(out.recipient_name, ""); // 상태는 채워지지 않았다
    }

    #[tokio::test]
    async fn process_audio_bad_json_after_retries_is_an_error() {
        let llm = MockLlm::new(&["JSON이 아닙니다"]);
        let path = temp_audio("mp3");
        let s = VoiceMailState {
            audio_path: path.clone(),
            parse_failures: MAX_PARSE_RETRIES, // 재시도를 이미 다 썼다
            ..Default::default()
        };
        let err = process_audio(&llm, &Prompts::new().unwrap(), s)
            .await
            .unwrap_err();
        std::fs::remove_file(path).ok();
        let msg = err.to_string();
        assert!(msg.contains("JSON") && msg.contains("재시도"));
    }

    #[tokio::test]
    async fn success_resets_parse_failures() {
        let llm = MockLlm::new(&[EXTRACT]);
        let path = temp_audio("wav");
        let s = VoiceMailState {
            audio_path: path.clone(),
            parse_failures: 1,
            ..Default::default()
        };
        let out = process_audio(&llm, &Prompts::new().unwrap(), s)
            .await
            .unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(out.parse_failures, 0);
        assert_eq!(out.recipient_name, "김대리");
    }

    #[tokio::test]
    async fn critique_bad_json_asks_for_retry_and_keeps_history() {
        let llm = MockLlm::new(&["점수는 4점입니다"]);
        let out = critique_draft(&llm, &Prompts::new().unwrap(), draft())
            .await
            .unwrap();
        assert_eq!(out.parse_failures, 1);
        assert!(out.evaluations.is_empty());
        assert_eq!(out.quality_score, None);
    }

    #[tokio::test]
    async fn critique_bad_json_after_retries_is_an_error() {
        let llm = MockLlm::new(&["점수는 4점입니다"]);
        let s = VoiceMailState {
            parse_failures: MAX_PARSE_RETRIES,
            ..draft()
        };
        assert!(
            critique_draft(&llm, &Prompts::new().unwrap(), s)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn refine_bad_json_asks_for_retry_without_counting_a_round() {
        let llm = MockLlm::new(&["```json 으로 감싼 답"]);
        let out = refine_draft(&llm, &Prompts::new().unwrap(), draft())
            .await
            .unwrap();
        assert_eq!(out.parse_failures, 1);
        assert_eq!(out.iteration_count, 0); // 보완 횟수는 늘지 않는다
        assert_eq!(out.body, "내일 3시 회의 가능하신지요."); // 본문도 그대로다
    }

    #[tokio::test]
    async fn refine_success_resets_parse_failures() {
        let llm = MockLlm::new(&[r#"{"subject":"s","body":"b"}"#]);
        let s = VoiceMailState {
            parse_failures: 1,
            ..draft()
        };
        let out = refine_draft(&llm, &Prompts::new().unwrap(), s)
            .await
            .unwrap();
        assert_eq!(out.parse_failures, 0);
        assert_eq!(out.iteration_count, 1);
    }

    #[tokio::test]
    async fn critique_records_score_and_history() {
        let llm = MockLlm::new(&[r#"{"score":3,"feedback":"기한이 없습니다"}"#]);
        let out = critique_draft(&llm, &Prompts::new().unwrap(), draft())
            .await
            .unwrap();
        assert_eq!(out.quality_score, Some(3));
        assert_eq!(out.feedback, "기한이 없습니다");
        assert_eq!(out.evaluations.len(), 1);
        assert_eq!(out.evaluations[0].round, 1);
        let sent = &llm.prompts()[0];
        assert!(sent.contains("김대리") && sent.contains("내일 3시 회의 가능하신지요."));
    }

    #[tokio::test]
    async fn critique_round_follows_iteration_count() {
        let llm = MockLlm::new(&[r#"{"score":4,"feedback":""}"#]);
        let s = VoiceMailState {
            iteration_count: 1,
            ..draft()
        };
        let out = critique_draft(&llm, &Prompts::new().unwrap(), s)
            .await
            .unwrap();
        assert_eq!(out.evaluations[0].round, 2);
    }

    #[tokio::test]
    async fn critique_rejects_out_of_range_score() {
        for bad in [0, 6] {
            let llm = MockLlm::new(&[&format!(r#"{{"score":{bad},"feedback":""}}"#)]);
            assert!(
                critique_draft(&llm, &Prompts::new().unwrap(), draft())
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn refine_updates_draft_and_counts() {
        let llm = MockLlm::new(&[
            r#"{"subject":"회의 확인 요청","body":"내일 3시 회의 가능하신지요. 오늘 중 회신 부탁드립니다."}"#,
        ]);
        let out = refine_draft(&llm, &Prompts::new().unwrap(), draft())
            .await
            .unwrap();
        assert_eq!(out.subject, "회의 확인 요청");
        assert!(out.body.contains("오늘 중"));
        assert_eq!(out.iteration_count, 1);
        let sent = &llm.prompts()[0];
        assert!(sent.contains("마감 기한을 적어 주세요")); // 피드백이 프롬프트에 들어갔다
        assert!(!sent.contains("1번째 보완")); // 첫 보완이라 반복 경고는 없다
    }

    #[tokio::test]
    async fn refine_second_time_warns_in_prompt() {
        let llm = MockLlm::new(&[r#"{"subject":"s","body":"b"}"#]);
        let s = VoiceMailState {
            iteration_count: 1,
            ..draft()
        };
        let out = refine_draft(&llm, &Prompts::new().unwrap(), s)
            .await
            .unwrap();
        assert_eq!(out.iteration_count, 2);
        assert!(llm.prompts()[0].contains("2번째 보완"));
    }
}