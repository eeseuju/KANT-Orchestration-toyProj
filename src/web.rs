use crate::api::{AppState, Live, live, load_view};
use crate::engine::checkpoint::Checkpointer;
use crate::llm::Llm;
use crate::voicemail::contacts::ContactStore;
use crate::voicemail::llm_nodes::mime_for;
use crate::voicemail::state::VoiceMailState;
use axum::Router;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use minijinja::value::Serde;
use minijinja::{Environment, UndefinedBehavior, Value, context};
use std::path::Path as FsPath;
use std::sync::{Arc, LazyLock};

// 화면 템플릿 모음
static PAGES: LazyLock<Environment<'static>> = LazyLock::new(|| {
    let mut env = Environment::new();

    // 템플릿에 쓴 변수를 안 넘기면 빈 글자가 되지 않고 에러 발생
    env.set_undefined_behavior(UndefinedBehavior::Strict);

    // HTML 이스케이프 (html 템플릿은 이중 중괄호에 넣는 글자의 일부를 자동 변환)
    env.add_template("base.html", include_str!("../templates/base.html")).unwrap();
    env.add_template("index.html", include_str!("../templates/index.html")).unwrap();
    env.add_template("mail.html", include_str!("../templates/mail.html")).unwrap();
    env.add_template("not_found.html", include_str!("../templates/not_found.html")).unwrap();
    env.add_template("runs.html", include_str!("../templates/runs.html")).unwrap();
    env
});

// 템플릿 하나를 값으로 채워 응답으로 변환
fn render(status: StatusCode, name: &str, ctx: Value) -> Response {
    match PAGES.get_template(name).and_then(|t| t.render(ctx)) {
        Ok(html) => (status, Html(html)).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("화면을 만들지 못했습니다.: {e}"),
        )
            .into_response(),
    }
}

// 음성 폴더 안의 음성 파일 이름들 (하위 폴더는 보지 않고 동기 함수로 작동)
fn list_audio(dir: &FsPath) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| mime_for(name).is_ok())
        .collect();
    names.sort();
    names
}

// GET / : 음성 파일을 골라 실행하는 첫 화면 
async fn index<A, T, C, P>(State(st): State<Arc<AppState<A, T, C, P>>>) -> Response
where 
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    render(
        StatusCode::OK,
        "index.html",
        context! { files => list_audio(&st.audio_dir) },
    )
}

// GET /mail/{thread_id} : 실행 결과(메일, 확인 질문, 진행 상태)를 보여주는 화면
async fn mail<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    Path(thread_id): Path<String>,
) -> Response
where 
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    match load_view(&st.saver, &thread_id).await {
        Ok(Some(view)) => render(
            StatusCode::OK,
            "mail.html",
            context! { view => Value::from(Serde(&view)) },
        ),
        Ok(None) => render(
            StatusCode::NOT_FOUND,
            "not_found.html",
            context! { thread_id => &thread_id },
        ),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("기록을 읽지 못했습니다.: {e}"),
        )
            .into_response(),
    }
}

// 실행 하나의 상태: (걸러내기용 키, 표시 글, 덧붙이는 설명)
fn classify(status: &str, s: &VoiceMailState, live: Live) -> (&'static str, &'static str, String) {
    match status {
        "done" if s.discarded => ("discarded", "폐기", String::new()),
        "done" => ("sent", "보냄", String::new()),
        "waiting" => ("waiting", "대기", String::new()),
        // 저장된 마지막 기록이 running인 경우: 실패는 서버 메모리에만 있다.
        _ => match live {
            Live::Failed(e) => ("failed", "실패", e),
            Live::Running => ("running", "진행 중", String::new()),
            Live::Unknown => ("stalled", "멈춤", "서버를 다시 켠 뒤라 원인을 알 수 없어요.".to_string()),
        },
    }
}

// 실행 번호(web-<밀리초>)에서 시각을 읽는다. 읽지 못하면 번호를 그대로 쓴다.
fn when_of(thread_id: &str) -> String {
    thread_id
        .strip_prefix("web-")
        .and_then(|ms| ms.parse::<i64>().ok())
        .and_then(chrono::DateTime::from_timestamp_millis)
        .map(|t| t.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_else(|| thread_id.to_string())
}

// GET /runs : 모든 실행의 상태를 모아 보는 실행기록 화면
async fn runs<A, T, C, P>(State(st): State<Arc<AppState<A, T, C, P>>>) -> Response
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    let mut cps = match st.saver.latest_of_all().await {
        Ok(cps) => cps,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("기록을 읽지 못했습니다.: {e}"),
            )
                .into_response();
        }
    };
    // 최신순은 실행 번호(web-시각) 글자 순서로 대신한다. 시각 칼럼을 읽게 되면 그것으로 바꾼다.
    cps.sort_by(|a, b| b.thread_id.cmp(&a.thread_id));

    // 걸러내기 칩: 실제로 있는 상태만, 이 순서로
    const CHIPS: [(&str, &str); 6] = [
        ("sent", "보냄"),
        ("waiting", "대기"),
        ("discarded", "폐기"),
        ("running", "진행 중"),
        ("failed", "실패"),
        ("stalled", "멈춤"),
    ];
    let mut counts = std::collections::HashMap::new();
    let items: Vec<Value> = cps
        .into_iter()
        .filter_map(|c| {
            let s: VoiceMailState = serde_json::from_value(c.state).ok()?;
            let lv = live(&st.runs, &c.thread_id);
            let busy = matches!(lv, Live::Running); // 돌고 있는 실행은 지울 수 없다
            let (key, label, detail) = classify(c.status.as_str(), &s, lv);
            *counts.entry(key).or_insert(0usize) += 1;
            Some(context! {
                thread_id => &c.thread_id,
                when => when_of(&c.thread_id),
                to_name => s.recipient_name,
                to_email => s.recipient_email,
                subject => s.subject,
                key => key,
                label => label,
                detail => detail,
                busy => busy,
            })
        })
        .collect();
    let chips: Vec<Value> = CHIPS
        .iter()
        .filter_map(|(key, label)| {
            counts.get(key).map(|n| context! { key => *key, label => *label, count => *n })
        })
        .collect();
    let total = items.len();
    render(StatusCode::OK, "runs.html", context! { items => items, chips => chips, total => total })
}

// 화면용 경로
pub fn routes<A, T, C, P>() -> Router<Arc<AppState<A, T, C, P>>>
where 
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    Router::new()
        .route("/", get(index::<A, T, C, P>))
        .route("/mail/{thread_id}", get(mail::<A, T, C, P>))
        .route("/runs", get(runs::<A, T, C, P>))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn view_json(status: &str) -> serde_json::Value {
        json!({
            "thread_id": "t1",
            "status": status,
            "steps": [
                {"step": 1, "node": "process_audio", "status": "running"},
                {"step": 2, "node": "mystery", "status": "running"}
            ],
            "evaluations": [
                {"round": 1, "score": 2, "feedback": "기한이 없습니다"},
                {"round": 2, "score": 5, "feedback": ""}
            ],
            "final_mail": {
                "to_name": "김대리",
                "to_email": "kim@example.com",
                "subject": "회의 확인",
                "body": "내일 3시 회의 가능하신지요.",
                "quality_score": 5,
                "result_message": "발송 완료 (콘솔 로그만, 실제 발송 아님): kim@example.com"
            },
            "contact": {"name": "김대리", "email": "kim@example.com", "action": "existing"},
            "transcript": "김대리한테 내일 3시 회의 되는지 물어봐줘",
            "ask": null,
            "discarded": false
        })
    }

    fn view(status: &str) -> Value {
        Value::from(Serde(view_json(status)))
    }

    fn page(name: &str, ctx: Value) -> String {
        PAGES.get_template(name).unwrap().render(ctx).unwrap()
    }

    #[test]
    fn templates_compile() {
        // 템플릿 문법 오류나 없는 변수를 쓰는 오류는 여기서 잡힌다. (Strict 설정)
        page("index.html", context! { files => vec!["memo.wav"] });
        page("index.html", context! { files => Vec::<String>::new() });
        page("not_found.html", context! { thread_id => "x" });
        page("mail.html", context! { view => view("done") });
    }

    #[test]
    fn index_page_has_the_upload_controls_and_waits_for_a_file_when_the_folder_is_empty() {
        let empty = page("index.html", context! { files => Vec::<String>::new() });
        assert!(empty.contains(r#"type="file""#));
        assert!(empty.contains(r#"id="rec""#));
        assert!(empty.contains(r#"id="go" type="button" disabled"#)); // 올리기 전에는 실행할 수 없다.
        assert!(!empty.contains(r#"id="audio""#)); // 폴더에 파일이 없으면 고르는 칸도 없다.

        // 서버 폴더에 파일이 있어도 처음에는 아무것도 고르지 않은 상태라 실행 버튼은 꺼져 있다.
        let some = page("index.html", context! { files => vec!["memo.wav"] });
        assert!(some.contains(r#"type="file""#));
        assert!(some.contains(r#"<option value="memo.wav">"#));
        assert!(some.contains(r#"id="go" type="button" disabled"#));
    }

    #[test]
    fn mail_page_shows_the_mail_and_the_simulation_notice() {
        let html = page("mail.html", context! { view => view("done") });
        assert!(html.contains("kim@example.com"));
        assert!(html.contains("내일 3시 회의 가능하신지요."));
        assert!(html.contains("실제로 보내지는 않았어요"));
        assert!(html.contains("실제 발송 아님)</p>")); // 노란 바에는 이메일이 붙지 않는다
        assert!(html.contains("주소록에 있던 연락처"));
        assert!(html.contains("2점") && html.contains("5점")); // 검수 이력
        assert!(html.contains("기한이 없습니다"));
        assert!(html.contains("[실행 번호 t1]"));
    }

    #[test]
    fn transcript_toggle_appears_only_when_there_is_a_transcript() {
        let html = page("mail.html", context! { view => view("done") });
        assert!(html.contains(r#"id="said-btn""#));
        assert!(html.contains("김대리한테 내일 3시 회의 되는지 물어봐줘"));

        let mut v = view_json("done");
        v["transcript"] = json!("");
        let html = page("mail.html", context! { view => Value::from(Serde(&v)) });
        assert!(!html.contains(r#"id="said-btn""#));
    }

    #[test]
    fn unfinished_run_gets_a_warning_instead_of_the_simulation_notice() {
        let html = page("mail.html", context! { view => view("running") });
        assert!(html.contains("아직 끝나지 않았어요"));
        assert!(!html.contains("실제로 보내지는 않았어요"));
    }

    #[test]
    fn text_from_the_model_is_escaped() {
        let mut v = view_json("done");
        v["final_mail"]["body"] = json!("<script>alert(1)</script>");
        v["final_mail"]["subject"] = json!("<b>제목</b>");
        let html = page("mail.html", context! { view => Value::from(Serde(&v)) });
        assert!(html.contains("&lt;script&gt;alert(1)&lt;&#x2f;script&gt;"));
        assert!(!html.contains("<script>alert(1)"));
        assert!(!html.contains("<b>제목</b>"));
    }

    #[test]
    fn audio_list_keeps_only_supported_files_in_order() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vm-web-{nanos}"));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for name in ["b.wav", "a.MP3", "notes.txt", "c.m4a"] {
            std::fs::write(dir.join(name), [0u8; 4]).unwrap();
        }
        assert_eq!(list_audio(&dir), ["a.MP3", "b.wav", "c.m4a"]);
        assert!(list_audio(&dir.join("nope")).is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    // ---- 확인 패널 ----

    fn waiting_view(ask: serde_json::Value) -> Value {
        let mut v = view_json("waiting");
        v["ask"] = ask;
        Value::from(Serde(&v))
    }

    #[test]
    fn waiting_page_asks_which_contact_to_use() {
        let ask = json!({"kind": "choose_contact", "candidates": [
            {"id": 3, "name": "김대리", "email": "a@example.com"},
            {"id": 9, "name": "김대리", "email": "b@example.com"}
        ]});
        let html = page("mail.html", context! { view => waiting_view(ask) });
        assert!(html.contains("누구에게 보낼까요?"));
        assert!(html.contains(r#"data-answer="pick_contact""#));
        assert!(html.contains(r#"value="3""#) && html.contains("b@example.com"));
        assert!(html.contains(r#"value="9""#));
        assert!(!html.contains("실제로 보내지는 않았어요"));
    }

    #[test]
    fn waiting_page_asks_before_saving_a_new_contact() {
        let ask = json!({"kind": "confirm_contact", "email": "park@example.com"});
        let html = page("mail.html", context! { view => waiting_view(ask) });
        assert!(html.contains(r#"data-answer="confirm_contact""#));
        assert!(html.contains(r#"value="park@example.com""#)); // 들은 이메일이 미리 채워져 있다
        for kind in ["approve", "enter_email", "discard"] {
            assert!(html.contains(&format!(r#"data-kind="{kind}""#)), "{kind} 버튼");
        }
    }

    #[test]
    fn waiting_page_asks_for_an_email() {
        let html = page("mail.html", context! { view => waiting_view(json!({"kind": "enter_email"})) });
        assert!(html.contains(r#"data-answer="enter_email""#));
        assert!(html.contains(r#"type="email""#));
    }

    #[test]
    fn waiting_page_asks_for_approval_with_the_draft_filled_in() {
        let html = page("mail.html", context! { view => waiting_view(json!({"kind": "approve_mail"})) });
        assert!(html.contains(r#"data-answer="approve_mail""#));
        for kind in ["approve", "edit", "discard"] {
            assert!(html.contains(&format!(r#"data-kind="{kind}""#)), "{kind}");
        }
        assert!(html.contains(r#"value="회의 확인""#)); // 제목이 입력칸에 들어 있다
        assert!(html.contains("내일 3시 회의 가능하신지요.")); // 본문이 입력칸에 들어 있다
        assert!(html.contains(r#"data-thread="t1""#));
        // 고쳐서 승인: 입력칸은 처음에 숨겨져 있고, 누르면 나타난다.
        assert!(html.contains(r#"data-edit="on""#) && html.contains(r#"data-edit="off""#));
        assert!(html.contains(r#"name="subject" form="ask-form""#));
        assert!(html.contains(r#"id="acts-edit" hidden"#));
    }

    #[test]
    fn the_approval_form_escapes_what_the_model_wrote() {
        let mut v = view_json("waiting");
        v["ask"] = json!({"kind": "approve_mail"});
        v["final_mail"]["body"] = json!("</textarea><script>alert(1)</script>");
        v["final_mail"]["subject"] = json!(r#""><script>alert(2)</script>"#);
        let html = page("mail.html", context! { view => Value::from(Serde(&v)) });
        assert!(!html.contains("<script>alert"));
        assert!(html.contains("&lt;&#x2f;textarea&gt;"));
    }

    #[test]
    fn no_panel_unless_the_run_is_waiting_with_a_question() {
        let html = page("mail.html", context! { view => view("done") });
        assert!(!html.contains(r#"id="panel""#));
        let mut v = view_json("running");
        v["ask"] = json!({"kind": "approve_mail"}); // 진행 중이면 패널을 보이지 않는다
        let html = page("mail.html", context! { view => Value::from(Serde(&v)) });
        assert!(!html.contains(r#"id="panel""#));
    }

    #[test]
    fn discarded_run_says_so_instead_of_the_simulation_notice() {
        let mut v = view_json("done");
        v["discarded"] = json!(true);
        let html = page("mail.html", context! { view => Value::from(Serde(&v)) });
        assert!(html.contains("폐기됨"));
        assert!(!html.contains("실제로 보내지는 않았어요"));
    }
}
