use crate::engine::graph::CompiledGraph;
use crate::engine::Result;
use crate::engine::checkpoint::Checkpointer;
use crate::llm::Llm;
use crate::prompts::Prompts;
use crate::voicemail::contacts::ContactStore;
use crate::voicemail::graph::build_graph;
use crate::voicemail::progress::describe;
use crate::voicemail::state::{Evaluation, VoiceMailState};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, hash_map::Entry};
use std::path::{Component, Path as FsPath, PathBuf};
use std::sync::{Arc, Mutex};

// 보관함 타입 (실행 하나의 진행 기록)
#[derive(Default)]
pub struct Run {
    lines: Vec<String>,
    outcome: Outcome,
}

#[derive(Default)]
enum Outcome {
    #[default]
    Running,
    Done,
    Failed(String)
}

// thread_id별 실행 기록 모음
pub type Runs = Arc<Mutex<HashMap<String, Run>>>;

//서버 요청시마다 쓰는 도구 모음
pub struct AppState<A, T, C, P> {
    pub audio: Arc<A>,
    pub critique: Arc<T>,
    pub refine: Arc<T>,
    pub prompts: Arc<Prompts>,
    pub store: Arc<C>,
    pub saver: P,
    pub audio_dir: PathBuf,
    pub runs: Runs,
}

// 경로와 길마다 맡는 함수 연결
pub fn router<A, T, C, P>(state: AppState<A, T, C, P>) -> Router
where 
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    Router::new()
        .route("/v1/voice-mail/process", post(process::<A, T, C, P>))
        .route("/v1/voice-mail/start", post(start_run::<A, T, C, P>))
        .route("/v1/voice-mail/{thread_id}/progress", get(progress::<A, T, C, P>))
        .route("/v1/voice-mail/{thread_id}/history", get(history::<A, T, C, P>))
        .merge(crate::web::routes()) // 화면용
        .with_state(Arc::new(state))
}

// 에러 응답 모양
pub struct ApiError {
    status: StatusCode,
    message: String,
    thread_id: Option<String>,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    thread_id: Option<String>,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self{
            status,
            message: message.into(),
            thread_id: None,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = ErrorBody {
            error: self.message,
            thread_id: self.thread_id,
        };
        (self.status, Json(body)).into_response()
    }
}

// 엔진, DB에서 올라온 에러는 모두 500으로 던진다.
impl From<Box<dyn std::error::Error + Send + Sync>> for ApiError {
    fn from(e: Box<dyn std::error::Error + Send + Sync>) -> Self {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    }
}

// 입력 검사
fn valid_thread_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

// 요청의 audio_path를 음성 폴더 안의 경로로 바꾼다.
// 글자 모양만 검사한다. 폴더 안에 바깥을 가리키는 심볼릭 링크가 있으면 막지 못한다.
fn resolve_audio(dir: &FsPath, requested: &str) -> Option<PathBuf> {
    let p = FsPath::new(requested);
    let only_names = p.components().all(|c| matches!(c, Component::Normal(_)));
    if requested.is_empty() || !only_names {
        return None;
    }
    Some(dir.join(p))
}

// 응답 모양
#[derive(Serialize)]
struct StepView {
    step: u32,
    node: String,
    status: &'static str,
}

#[derive(Serialize)]
struct MailView {
    to_name: String,
    to_email: Option<String>,
    subject: String,
    body: String,
    quality_score: Option<u8>,
    result_message: String,
}

#[derive(Serialize)]
struct ContactView {
    name: String,
    email: Option<String>,
    action: Option<String>, // existing or created
}

#[derive(Serialize)]
pub(crate) struct HistoryView {
    thread_id: String,
    status: &'static str,
    steps: Vec<StepView>,
    evaluations: Vec<Evaluation>,
    final_mail: MailView,
    contact: ContactView,
}

// 저장된 체크포인트들로 이력 화면용 데이터 생성 (기록이 없는 경우 None)
pub(crate) async fn load_view<P: Checkpointer>(saver: &P, thread_id: &str) -> Result<Option<HistoryView>> {
    let cps = saver.list(thread_id).await?;
    let Some(last) = cps.last() else {
        return Ok(None);
    };
    let s: VoiceMailState = serde_json::from_value(last.state.clone())?;
    Ok(Some(HistoryView { 
        thread_id: thread_id.to_string(), 
        status: last.status.as_str(), 
        steps: cps
            .iter()
            .map(|c| StepView {
                step: c.step,
                node: c.node.clone(),
                status: c.status.as_str(),
            })
            .collect(),
        evaluations: s.evaluations,
        final_mail: MailView { 
            to_name: s.recipient_name.clone(), 
            to_email: s.recipient_email.clone(), 
            subject: s.subject, 
            body: s.body, 
            quality_score: s.quality_score, 
            result_message: s.result_message, 
        },
        contact: ContactView { 
            name: s.recipient_name, 
            email: s.recipient_email, 
            action: s.contact_action,
        },
    }))
}

// POST /v1/voice-mail/process

#[derive(Deserialize)]
struct ProcessRequest {
    thread_id: String,
    audio_path: String,
}

#[derive(Serialize)]
struct ProcessResponse {
    progress: Vec<String>,
    result: HistoryView,
}

// 검사를 마치고 그래프를 만든다. 실행은 하지 않는다. (process와 start가 같이 쓴다)
async fn prepare<A, T, C, P>(
    st: &AppState<A, T, C, P>,
    req: &ProcessRequest,
) -> std::result::Result<(CompiledGraph<VoiceMailState, P>, VoiceMailState), ApiError>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    if !valid_thread_id(&req.thread_id) {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "thread_id는 영문, 숫자, 하이픈, 언더바, 1~64자 이내여야 합니다.",
        ));
    }
    let path = resolve_audio(&st.audio_dir, &req.audio_path).ok_or_else(|| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "audio_path는 음성 폴더 안의 상대 경로여야 합니다.",
        )
    })?;

    // 같은 thread_id로 다시 실행하면 체크포인트 키가 겹치므로 미리 방어
    let used = || {
        ApiError::new(
            StatusCode::CONFLICT,
            format!("thread_id '{}'는 이미 사용됐습니다.", req.thread_id),
        )
    };
    if st.saver.load_latest(&req.thread_id).await?.is_some() {
        return Err(used());
    }

    // 요청마다 그래프를 새로 만든다. 진행 알림은 실행 기록(runs)에 쌓인다.
    let (runs, tid) = (st.runs.clone(), req.thread_id.clone());
    let graph = build_graph(
        st.audio.clone(),
        st.critique.clone(),
        st.refine.clone(),
        st.prompts.clone(),
        st.store.clone(),
    )
    .compile(st.saver.clone())?
    .with_on_event(move |e| {
        let line = describe(e);
        tracing::info!(thread_id = %tid, "{line}");
        if let Some(run) = runs.lock().unwrap().get_mut(&tid) {
            run.lines.push(line);
        }
    });

    // 아직 체크포인트가 없는 실행 중에도 중복을 막으려고, 확인과 등록을 한 번에 한다.
    match st.runs.lock().unwrap().entry(req.thread_id.clone()) {
        Entry::Occupied(_) => return Err(used()),
        Entry::Vacant(v) => {
            v.insert(Run::default());
        }
    }

    let state = VoiceMailState {
        thread_id: req.thread_id.clone(),
        audio_path: path.to_string_lossy().into_owned(),
        ..Default::default()
    };
    Ok((graph, state))
}

// 실행이 끝났음(성공 또는 실패)을 기록한다.
fn finish(runs: &Runs, thread_id: &str, result: &std::result::Result<(), String>) {
    if let Some(run) = runs.lock().unwrap().get_mut(thread_id) {
        run.outcome = match result {
            Ok(()) => Outcome::Done,
            Err(e) => Outcome::Failed(e.clone()),
        };
    }
}

// 음성 파일 하나를 받아 그래프를 끝까지 실행하고 결과 반환
async fn process<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    Json(req): Json<ProcessRequest>,
) -> std::result::Result<Json<ProcessResponse>, ApiError>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    let (graph, state) = prepare(&st, &req).await?;

    let ran = graph
        .invoke(&req.thread_id, state)
        .await
        .map(|_| ())
        .map_err(|e| e.to_string());
    finish(&st.runs, &req.thread_id, &ran);
    if let Err(message) = ran {
        // 중간에 실패해도 기록이 저장되므로 thread_id로 이력을 확인할 수 있다.
        return Err(ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message,
            thread_id: Some(req.thread_id),
        });
    }

    let result = load_view(&st.saver, &req.thread_id).await?.ok_or_else(|| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "저장된 기록을 찾지 못했습니다.",
        )
    })?;
    let progress = progress_lines(&st.runs, &req.thread_id);
    Ok(Json(ProcessResponse { progress, result }))
}

fn progress_lines(runs: &Runs, thread_id: &str) -> Vec<String> {
    let map = runs.lock().unwrap();
    map.get(thread_id).map(|r| r.lines.clone()).unwrap_or_default()
}

// POST /v1/voice-mail/start
// 그래프를 뒤에서 돌리고 바로 202로 답한다. 진행은 progress로 물어본다.

#[derive(Serialize)]
struct StartResponse {
    thread_id: String,
}

async fn start_run<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    Json(req): Json<ProcessRequest>,
) -> std::result::Result<(StatusCode, Json<StartResponse>), ApiError>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    let (graph, state) = prepare(&st, &req).await?;
    let (runs, tid) = (st.runs.clone(), req.thread_id.clone());

    tokio::spawn(async move {
        // 안쪽 작업이 패닉으로 죽어도 바깥에서 "실패"로 기록하려고 한 겹 더 감싼다.
        let work = tokio::spawn({
            let tid = tid.clone();
            async move {
                graph
                    .invoke(&tid, state)
                    .await
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            }
        });
        let ran = work
            .await
            .unwrap_or_else(|e| Err(format!("실행 중 오류로 멈췄습니다: {e}")));
        finish(&runs, &tid, &ran);
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(StartResponse {
            thread_id: req.thread_id,
        }),
    ))
}

// GET /v1/voice-mail/{thread_id}/progress
#[derive(Serialize)]
struct ProgressView {
    state: &'static str, // running, done, failed
    progress: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

async fn progress<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    Path(thread_id): Path<String>,
) -> std::result::Result<Json<ProgressView>, ApiError>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    let map = st.runs.lock().unwrap();
    let Some(run) = map.get(&thread_id) else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!("thread_id '{thread_id}'의 진행 기록이 없습니다."),
        ));
    };
    let (state, error) = match &run.outcome {
        Outcome::Running => ("running", None),
        Outcome::Done => ("done", None),
        Outcome::Failed(e) => ("failed", Some(e.clone())),
    };
    Ok(Json(ProgressView {
        state,
        progress: run.lines.clone(),
        error,
    }))
}

// GET /v1/voice-mail/{thread_id}/history
async fn history<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    Path(thread_id): Path<String>,
) -> std::result::Result<Json<HistoryView>, ApiError>
where 
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    match load_view(&st.saver, &thread_id).await? {
        Some(view) => Ok(Json(view)),
        None => Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!("thread_id '{thread_id}'의 기록이 없습니다."),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::checkpoint::MemorySaver;
    use crate::llm::LlmRequest;
    use crate::llm::mock::MockLlm;
    use crate::voicemail::contacts::MemoryContacts;
    use serde_json::{Value, json};
    use std::future::Future;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    const EXTRACT: &str = r#"{"transcript":"내일 3시 회의 확인","recipient_name":"김대리","mentioned_email":null,"subject":"회의 확인","body":"내일 3시 회의 가능하신지요."}"#;
    const GOOD: &str = r#"{"score":5,"feedback":""}"#;

    #[test]
    fn thread_id_rules() {
        assert!(valid_thread_id("run-1_A"));
        assert!(valid_thread_id(&"a".repeat(64)));
        assert!(!valid_thread_id(""));
        assert!(!valid_thread_id(&"a".repeat(65)));
        assert!(!valid_thread_id("a/b"));
        assert!(!valid_thread_id("a b"));
        assert!(!valid_thread_id("김대리"));
    }

    #[test]
    fn audio_path_cannot_escape_the_folder() {
        let dir = FsPath::new("samples");
        assert_eq!(resolve_audio(dir, "memo.wav"), Some(dir.join("memo.wav")));
        assert_eq!(
            resolve_audio(dir, "sub/memo.wav"),
            Some(dir.join("sub/memo.wav"))
        );
        for bad in ["", "/etc/passwd", "../x.wav", "a/../../x.wav", "./x.wav"] {
            assert_eq!(resolve_audio(dir, bad), None, "{bad}");
        }
        #[cfg(windows)]
        for bad in ["C:\\x.wav", "..\\x.wav", "\\x.wav"] {
            assert_eq!(resolve_audio(dir, bad), None, "{bad}");
        }
    }

    // 진짜 포트를 열어 서버를 띄우고, 주소와 저장소와 음성 폴더를 돌려준다. (모델은 mock)
    async fn start(
        audio: &[&str],
        critique: &[&str],
        contacts: &[(&str, &str)],
    ) -> (String, MemorySaver, PathBuf) {
        start_with(MockLlm::new(audio), critique, contacts).await
    }

    // 음성 모델을 직접 넘기는 버전 (느린 모델을 끼워 넣으려고)
    async fn start_with<A: Llm + 'static>(
        audio: A,
        critique: &[&str],
        contacts: &[(&str, &str)],
    ) -> (String, MemorySaver, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vm-api-{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("memo.wav"), [0u8; 16]).unwrap();

        let store = MemoryContacts::new();
        for (name, email) in contacts {
            store.add(name, email).await.unwrap();
        }
        let saver = MemorySaver::new();
        let app = router(AppState {
            audio: Arc::new(audio),
            critique: Arc::new(MockLlm::new(critique)),
            refine: Arc::new(MockLlm::new(&[])),
            prompts: Arc::new(Prompts::new().unwrap()),
            store: Arc::new(store),
            saver: saver.clone(),
            audio_dir: dir.clone(),
            runs: Default::default(),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (base, saver, dir)
    }

    async fn post_process(base: &str, body: Value) -> (u16, Value) {
        let resp = reqwest::Client::new()
            .post(format!("{base}/v1/voice-mail/process"))
            .json(&body)
            .send()
            .await
            .unwrap();
        (resp.status().as_u16(), resp.json().await.unwrap())
    }

    async fn get_history(base: &str, thread_id: &str) -> (u16, Value) {
        let resp = reqwest::get(format!("{base}/v1/voice-mail/{thread_id}/history"))
            .await
            .unwrap();
        (resp.status().as_u16(), resp.json().await.unwrap())
    }

    #[tokio::test]
    async fn process_runs_the_graph_and_history_returns_the_same_result() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;

        let (code, body) =
            post_process(&base, json!({"thread_id": "t1", "audio_path": "memo.wav"})).await;
        assert_eq!(code, 200);
        let progress = body["progress"].as_array().unwrap();
        assert!(
            progress
                .first()
                .unwrap()
                .as_str()
                .unwrap()
                .contains("음성 분석")
        );
        assert!(progress.last().unwrap().as_str().unwrap().contains("끝났"));

        let result = &body["result"];
        assert_eq!(result["status"], "done");
        assert_eq!(result["steps"].as_array().unwrap().len(), 4);
        assert_eq!(result["final_mail"]["to_email"], "kim@example.com");
        assert_eq!(result["final_mail"]["subject"], "회의 확인");
        assert_eq!(result["final_mail"]["quality_score"], 5);
        assert_eq!(result["contact"]["action"], "existing");
        assert_eq!(result["evaluations"][0]["round"], 1);

        // history는 같은 내용을 다시 읽어 준다.
        let (code, hist) = get_history(&base, "t1").await;
        assert_eq!(code, 200);
        assert_eq!(&hist, result);
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn history_of_unknown_thread_is_404() {
        let (base, _saver, dir) = start(&[], &[], &[]).await;
        let (code, body) = get_history(&base, "nope").await;
        assert_eq!(code, 404);
        assert!(body["error"].as_str().unwrap().contains("nope"));
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn reusing_a_thread_id_is_409_and_does_not_call_the_models() {
        // 모델 답은 한 번 분량뿐이다. 두 번째 요청이 실행됐다면 "답이 소진됐습니다"로 500이 났을 것이다.
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        let body = json!({"thread_id": "dup", "audio_path": "memo.wav"});
        assert_eq!(post_process(&base, body.clone()).await.0, 200);
        assert_eq!(post_process(&base, body).await.0, 409);
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn bad_input_is_400_before_anything_runs() {
        let (base, saver, dir) = start(&[EXTRACT], &[GOOD], &[]).await;
        let cases = [
            json!({"thread_id": "", "audio_path": "memo.wav"}),
            json!({"thread_id": "a/b", "audio_path": "memo.wav"}),
            json!({"thread_id": "ok", "audio_path": ""}),
            json!({"thread_id": "ok", "audio_path": "../memo.wav"}),
            json!({"thread_id": "ok", "audio_path": "/etc/passwd"}),
        ];
        for body in cases {
            let (code, resp) = post_process(&base, body.clone()).await;
            assert_eq!(code, 400, "{body}");
            assert!(resp["error"].is_string());
        }
        assert!(saver.load_latest("ok").await.unwrap().is_none()); // 아무것도 저장되지 않았다
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn failed_run_is_500_but_the_partial_history_is_kept() {
        // 주소록이 비어 있어서 sync_contacts에서 실패한다.
        let (base, _saver, dir) = start(&[EXTRACT], &[GOOD], &[]).await;
        let (code, body) =
            post_process(&base, json!({"thread_id": "f1", "audio_path": "memo.wav"})).await;
        assert_eq!(code, 500);
        assert!(body["error"].as_str().unwrap().contains("김대리"));
        assert_eq!(body["thread_id"], "f1");

        let (code, hist) = get_history(&base, "f1").await;
        assert_eq!(code, 200);
        let steps = hist["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 1); // process_audio까지는 저장되어 있다
        assert_eq!(steps[0]["node"], "process_audio");
        assert_eq!(hist["status"], "running"); // 끝나지 않았다
        assert_eq!(hist["final_mail"]["to_email"], Value::Null);
        std::fs::remove_dir_all(dir).ok();
    }
    // 화면 요청: (응답 코드, Content-Type, 본문 글자)
    async fn get_page(base: &str, path: &str) -> (u16, String, String) {
        let resp = reqwest::get(format!("{base}{path}")).await.unwrap();
        let code = resp.status().as_u16();
        let kind = resp
            .headers()
            .get("content-type")
            .map(|v| v.to_str().unwrap().to_string())
            .unwrap_or_default();
        (code, kind, resp.text().await.unwrap())
    }

    #[tokio::test]
    async fn index_page_lists_the_audio_files() {
        let (base, _saver, dir) = start(&[], &[], &[]).await;
        let (code, kind, html) = get_page(&base, "/").await;
        assert_eq!(code, 200);
        assert!(kind.starts_with("text/html"));
        assert!(html.contains("<option value=\"memo.wav\">"));
        assert!(html.contains("<form"));
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn mail_page_shows_the_finished_run() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        let body = json!({"thread_id": "t1", "audio_path": "memo.wav"});
        assert_eq!(post_process(&base, body).await.0, 200);

        let (code, kind, html) = get_page(&base, "/mail/t1").await;
        assert_eq!(code, 200);
        assert!(kind.starts_with("text/html"));
        assert!(html.contains("kim@example.com"));
        assert!(html.contains("내일 3시 회의 가능하신지요."));
        assert!(html.contains("실제로 발송되지 않았습니다"));
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn mail_page_of_unknown_thread_is_a_404_page() {
        let (base, _saver, dir) = start(&[], &[], &[]).await;
        let (code, kind, html) = get_page(&base, "/mail/nope").await;
        assert_eq!(code, 404);
        assert!(kind.starts_with("text/html"));
        assert!(html.contains("nope"));
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn mail_page_escapes_what_the_model_wrote() {
        let evil = r#"{"transcript":"t","recipient_name":"김대리","mentioned_email":null,"subject":"<b>제목</b>","body":"<script>alert(1)</script>"}"#;
        let (base, _saver, dir) = start(&[evil], &[GOOD], &[("김대리", "kim@example.com")]).await;
        let body = json!({"thread_id": "x1", "audio_path": "memo.wav"});
        assert_eq!(post_process(&base, body).await.0, 200);

        let (_, _, html) = get_page(&base, "/mail/x1").await;
        assert!(html.contains("&lt;script&gt;alert(1)&lt;&#x2f;script&gt;"));
        assert!(!html.contains("<script>alert(1)"));
        assert!(!html.contains("<b>제목</b>"));
        std::fs::remove_dir_all(dir).ok();
    }
    // ---- 뒤에서 실행하는 start / progress ----

    // 문이 열릴 때까지 답을 미루는 모델. 실행이 "진행 중"인 순간을 붙잡아 보려고 쓴다.
    struct GatedLlm {
        open: Arc<AtomicBool>,
        reply: String,
    }

    impl Llm for GatedLlm {
        fn complete(&self, _req: LlmRequest) -> impl Future<Output = Result<String>> + Send {
            let (open, reply) = (self.open.clone(), self.reply.clone());
            async move {
                while !open.load(Ordering::SeqCst) {
                    tokio::task::yield_now().await; // 다른 일에 차례를 넘긴다.
                }
                Ok(reply)
            }
        }
    }

    async fn post_start(base: &str, body: Value) -> (u16, Value) {
        let resp = reqwest::Client::new()
            .post(format!("{base}/v1/voice-mail/start"))
            .json(&body)
            .send()
            .await
            .unwrap();
        (resp.status().as_u16(), resp.json().await.unwrap())
    }

    async fn get_progress(base: &str, thread_id: &str) -> (u16, Value) {
        let resp = reqwest::get(format!("{base}/v1/voice-mail/{thread_id}/progress"))
            .await
            .unwrap();
        (resp.status().as_u16(), resp.json().await.unwrap())
    }

    // 진행 중이 아닐 때까지 물어본다. (최대 횟수를 넘으면 테스트를 실패시킨다.)
    async fn wait_finished(base: &str, thread_id: &str) -> Value {
        for _ in 0..1000 {
            let (_, p) = get_progress(base, thread_id).await;
            if p["state"] != "running" {
                return p;
            }
        }
        panic!("실행이 끝나지 않았습니다.");
    }

    #[tokio::test]
    async fn start_answers_202_at_once_and_progress_follows_the_run() {
        let open = Arc::new(AtomicBool::new(false));
        let audio = GatedLlm {
            open: open.clone(),
            reply: EXTRACT.to_string(),
        };
        let (base, _saver, dir) =
            start_with(audio, &[GOOD], &[("김대리", "kim@example.com")]).await;
        let body = json!({"thread_id": "bg1", "audio_path": "memo.wav"});

        // 모델이 아직 답하지 않았는데도 202가 돌아온다.
        let (code, resp) = post_start(&base, body.clone()).await;
        assert_eq!(code, 202);
        assert_eq!(resp["thread_id"], "bg1");

        // 진행 중: 첫 알림만 와 있다. 저장된 체크포인트는 아직 없다.
        let (code, p) = get_progress(&base, "bg1").await;
        assert_eq!(code, 200);
        assert_eq!(p["state"], "running");
        assert_eq!(p["progress"].as_array().unwrap().len(), 1);
        assert!(p["progress"][0].as_str().unwrap().contains("음성 분석"));
        assert_eq!(get_history(&base, "bg1").await.0, 404);

        // 진행 중에 같은 thread_id로 또 시작하면 409
        assert_eq!(post_start(&base, body).await.0, 409);

        // 문을 열면 끝까지 간다.
        open.store(true, Ordering::SeqCst);
        let p = wait_finished(&base, "bg1").await;
        assert_eq!(p["state"], "done");
        assert!(p.get("error").is_none());
        let lines = p["progress"].as_array().unwrap();
        assert!(lines.last().unwrap().as_str().unwrap().contains("끝났"));

        let (code, hist) = get_history(&base, "bg1").await;
        assert_eq!(code, 200);
        assert_eq!(hist["status"], "done");
        assert_eq!(hist["final_mail"]["to_email"], "kim@example.com");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn a_failed_background_run_is_reported_as_failed() {
        // 주소록이 비어 있어서 sync_contacts에서 실패한다.
        let (base, _saver, dir) = start(&[EXTRACT], &[GOOD], &[]).await;
        let body = json!({"thread_id": "bg2", "audio_path": "memo.wav"});
        assert_eq!(post_start(&base, body).await.0, 202);

        let p = wait_finished(&base, "bg2").await;
        assert_eq!(p["state"], "failed");
        assert!(p["error"].as_str().unwrap().contains("김대리"));

        let (_, hist) = get_history(&base, "bg2").await;
        assert_eq!(hist["steps"].as_array().unwrap().len(), 1); // 실패 전까지는 저장되어 있다
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn progress_of_unknown_thread_is_404_and_bad_start_registers_nothing() {
        let (base, _saver, dir) = start(&[EXTRACT], &[GOOD], &[]).await;
        assert_eq!(get_progress(&base, "nope").await.0, 404);

        let (code, resp) =
            post_start(&base, json!({"thread_id": "a/b", "audio_path": "memo.wav"})).await;
        assert_eq!(code, 400);
        assert!(resp["error"].is_string());
        let (code, _) =
            post_start(&base, json!({"thread_id": "ok", "audio_path": "../x.wav"})).await;
        assert_eq!(code, 400);
        assert_eq!(get_progress(&base, "ok").await.0, 404); // 검사에서 막혔으니 등록되지 않았다
        std::fs::remove_dir_all(dir).ok();
    }
}
