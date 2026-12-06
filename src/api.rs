use crate::engine::graph::CompiledGraph;
use crate::engine::Result;
use crate::engine::Status;
use crate::engine::checkpoint::Checkpointer;
use crate::llm::Llm;
use crate::prompts::Prompts;
use crate::voicemail::contacts::ContactStore;
use crate::voicemail::graph::build_graph;
use crate::voicemail::llm_nodes::MAX_AUDIO_BYTES;
use crate::voicemail::progress::describe;
use crate::voicemail::state::{Answer, Ask, Evaluation, VoiceMailState};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, hash_map::Entry};
use std::future::Future;
use std::io::Write;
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
    Waiting,
    Done,
    Failed(String)
}

// thread_id별 실행 기록 모음
pub type Runs = Arc<Mutex<HashMap<String, Run>>>;

// 이 서버가 켜져 있는 동안 알고 있는 실행의 모습 (실행기록 화면용)
pub(crate) enum Live {
    Unknown, // 모르거나(서버를 다시 켠 뒤) 사람 대기·끝남처럼 저장된 기록으로 충분한 경우
    Running,
    Failed(String),
}

pub(crate) fn live(runs: &Runs, thread_id: &str) -> Live {
    match runs.lock().unwrap().get(thread_id).map(|r| &r.outcome) {
        Some(Outcome::Running) => Live::Running,
        Some(Outcome::Failed(e)) => Live::Failed(e.clone()),
        _ => Live::Unknown,
    }
}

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
        .route(
            "/v1/voice-mail/upload", 
            post(upload::<A, T, C, P>).layer(DefaultBodyLimit::max(MAX_AUDIO_BYTES)),
        )
        .route("/v1/voice-mail/{thread_id}/resume", post(resume_run::<A, T, C, P>))
        .route("/v1/voice-mail/{thread_id}/progress", get(progress::<A, T, C, P>))
        .route("/v1/voice-mail/{thread_id}/history", get(history::<A, T, C, P>))
        .route("/v1/voice-mail/{thread_id}", delete(delete_run::<A, T, C, P>))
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

// 올라온 음성 파일의 Content-Type에서 저장할 확장자 선택
// (참고)브라우저 녹음은 크롬 webm, 파이어폭스 ogg, 사파리 mp4
fn ext_for(content_type: &str) -> Option<&'static str> {
    let mime = content_type.split(';').next()?.trim().to_ascii_lowercase();
    match mime.as_str() {
        "audio/webm" => Some("webm"),
        "audio/ogg" => Some("ogg"),
        "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some("m4a"),
        "audio/aac" => Some("aac"),
        "audio/flac" => Some("flac"),
        _ => None,
    }
}

// POST /v1/voice-mail/upload
// 본문이 음성 파일 그대로(원본 바이트) 받아 서버가 이름을 정한다.
#[derive(Serialize)]
struct  UploadResponse {
    audio_path: String,
}

async  fn upload<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    headers: HeaderMap,
    body: Bytes,
) -> std::result::Result<(StatusCode, Json<UploadResponse>), ApiError>
where 
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(ext) = ext_for(content_type) else {
        return Err(ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type이 audio/webm, ogg, wav, mpeg, mp4, aac, flac 중 하나여야 합니다.",
        ));
    };
    if body.is_empty() {
        return Err(ApiError::new(StatusCode::BAD_REQUEST, "빈 파일입니다."));
    }
    let io_err = |e: std::io::Error| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("파일을 저장하지 못했습니다.: {e}"),
        )
    };
    std::fs::create_dir_all(&st.audio_dir).map_err(io_err)?;
    // 이름은 서버가 받은 때의 날짜와 시각(서버 컴퓨터 시간)으로 정한다.
    let stamp = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
    let (name, mut file) = create_unique(&st.audio_dir, &stamp, ext).map_err(io_err)?;
    file.write_all(&body).map_err(io_err)?;

    Ok((StatusCode::CREATED, Json(UploadResponse { audio_path: name })))
}

// "<stamp>.<ext>"로 새 파일을 만든다. 같은 이름이 있으면 덮어쓰지 않고 -2, -3...을 붙여 다시 시도한다.
fn create_unique(dir: &FsPath, stamp: &str, ext: &str) -> std::io::Result<(String, std::fs::File)> {
    for n in 1..=100 {
        let name = if n == 1 { format!("{stamp}.{ext}") } else { format!("{stamp}-{n}.{ext}") };
        match std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(&name)) {
            Ok(file) => return Ok((name, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "같은 시각의 파일이 너무 많습니다."))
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
    transcript: String, // 모델이 받아 적은 말 (화면의 녹취록)
    ask: Option<Ask>,
    discarded: bool,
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
        transcript: s.transcript,
        ask: s.ask,
        discarded: s.discarded,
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

// 요청마다 그래프를 새로 만든다. 진행 알림은 실행 기록(runs)에 쌓인다. (prepare와 resume_run이 같이 쓴다)
fn make_graph<A, T, C, P>(
    st: &AppState<A, T, C, P>,
    thread_id: &str,
) -> Result<CompiledGraph<VoiceMailState, P>>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    let (runs, tid) = (st.runs.clone(), thread_id.to_string());
    Ok(build_graph(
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
    }))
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

    let graph = make_graph(st, &req.thread_id)?;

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

// 실행이 한 번 멈췄음을 기록한다. Ok(true)는 사람의 확인을 기다리는 중, Ok(false)는 끝, Err는 실패다.
fn finish(runs: &Runs, thread_id: &str, result: &std::result::Result<bool, String>) {
    if let Some(run) = runs.lock().unwrap().get_mut(thread_id) {
        run.outcome = match result {
            Ok(true) => Outcome::Waiting,
            Ok(false) => Outcome::Done,
            Err(e) => Outcome::Failed(e.clone()),
        };
    }
}

// 음성 파일 하나를 받아 그래프를 끝까지(또는 사람의 확인이 필요한 곳까지) 실행하고 결과 반환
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
        .map(|s| s.ask.is_some())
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

// 일을 뒤에서 돌리고, 한 번 멈추면(끝, 사람 대기, 실패) 실행 기록에 남긴다. (start_run과 resume_run이 같이 쓴다)
fn spawn_run<F>(runs: Runs, thread_id: String, work: F)
where
    F: Future<Output = Result<VoiceMailState>> + Send + 'static,
{
    tokio::spawn(async move {
        // 안쪽 작업이 패닉으로 죽어도 바깥에서 "실패"로 기록하려고 한 겹 더 감싼다.
        let inner = tokio::spawn(async move {
            work.await
                .map(|s| s.ask.is_some())
                .map_err(|e| e.to_string())
        });
        let ran = inner
            .await
            .unwrap_or_else(|e| Err(format!("실행 중 오류로 멈췄습니다: {e}")));
        finish(&runs, &thread_id, &ran);
    });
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
    let tid = req.thread_id.clone();
    spawn_run(st.runs.clone(), tid.clone(), async move {
        graph.invoke(&tid, state).await
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(StartResponse {
            thread_id: req.thread_id,
        }),
    ))
}

// POST /v1/voice-mail/{thread_id}/resume
// 사람의 확인을 기다리는 실행에 답을 넣고 이어서 실행한다. start처럼 바로 202로 답하고 진행은 progress로 본다.
// 본문 예: {"kind":"pick_contact","id":2} / {"kind":"enter_email","email":"..."} / {"kind":"approve"}
//        {"kind":"edit","subject":"...","body":"..."} / {"kind":"discard"}
async fn resume_run<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    Path(thread_id): Path<String>,
    Json(answer): Json<Answer>,
) -> std::result::Result<(StatusCode, Json<StartResponse>), ApiError>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    if !valid_thread_id(&thread_id) {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "thread_id는 영문, 숫자, 하이픈, 언더바, 1~64자 이내여야 합니다.",
        ));
    }
    let Some(cp) = st.saver.load_latest(&thread_id).await? else {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!("thread_id '{thread_id}'의 기록이 없습니다."),
        ));
    };
    if cp.status != Status::Waiting {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "사람의 확인을 기다리는 실행이 아닙니다.",
        ));
    }

    // 무엇을 물어본 중인지 읽고, 그에 맞는 답인지 실행하기 전에 검사한다.
    let s: VoiceMailState = serde_json::from_value(cp.state)
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let Some(ask) = s.ask else {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "물어본 내용이 없어서 답을 받을 수 없습니다.",
        ));
    };
    answer
        .fits(&ask)
        .map_err(|why| ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, why))?;

    // 이미 이어서 실행 중이면 막고, 아니면 "진행 중"으로 되돌린다. (서버를 다시 켠 뒤라 기록이 없으면 새로 만든다.)
    {
        let mut map = st.runs.lock().unwrap();
        let run = map.entry(thread_id.clone()).or_default();
        if matches!(run.outcome, Outcome::Running) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "이미 이어서 실행 중입니다.",
            ));
        }
        run.outcome = Outcome::Running;
    }

    let graph = make_graph(&st, &thread_id)?;
    let tid = thread_id.clone();
    spawn_run(st.runs.clone(), tid.clone(), async move {
        graph
            .resume_with(&tid, move |mut s| {
                s.answer = Some(answer);
                s
            })
            .await
    });

    Ok((StatusCode::ACCEPTED, Json(StartResponse { thread_id })))
}

// GET /v1/voice-mail/{thread_id}/progress
#[derive(Serialize)]
struct ProgressView {
    state: &'static str, // running, waiting, done, failed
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
        Outcome::Waiting => ("waiting", None),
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

// DELETE /v1/voice-mail/{thread_id}
// 실행 하나의 기록을 지운다. 지금 돌고 있는 실행은 지울 수 없다. (돌다가 다시 저장해 되살아나기 때문)
async fn delete_run<A, T, C, P>(
    State(st): State<Arc<AppState<A, T, C, P>>>,
    Path(thread_id): Path<String>,
) -> std::result::Result<StatusCode, ApiError>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
    P: Checkpointer + Clone + 'static,
{
    if !valid_thread_id(&thread_id) {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "thread_id는 영문, 숫자, 하이픈, 언더바, 1~64자 이내여야 합니다.",
        ));
    }
    if st.saver.load_latest(&thread_id).await?.is_none() {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!("thread_id '{thread_id}'의 기록이 없습니다."),
        ));
    }
    {
        // 돌고 있는지 확인과 진행 기록 지우기를 한 번에 한다.
        let mut map = st.runs.lock().unwrap();
        if matches!(map.get(&thread_id).map(|r| &r.outcome), Some(Outcome::Running)) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "실행 중이라 지울 수 없습니다. 끝난 뒤에 다시 시도해 주세요.",
            ));
        }
        map.remove(&thread_id);
    }
    st.saver.delete_thread(&thread_id).await?;
    Ok(StatusCode::NO_CONTENT)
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
        // 시각만으로는 동시에 시작한 테스트끼리 같은 폴더를 쓸 수 있어 번호를 덧붙인다.
        static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vm-api-{nanos}-{seq}"));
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
        assert!(progress.last().unwrap().as_str().unwrap().contains("확인을 기다립니다"));

        // 발송 전 승인에서 멈춘다. 아직 보내지 않았다.
        let result = &body["result"];
        assert_eq!(result["status"], "waiting");
        assert_eq!(result["ask"]["kind"], "approve_mail");
        assert_eq!(result["steps"].as_array().unwrap().len(), 4);
        assert_eq!(result["final_mail"]["to_email"], "kim@example.com");
        assert_eq!(result["final_mail"]["subject"], "회의 확인");
        assert_eq!(result["final_mail"]["quality_score"], 5);
        assert_eq!(result["final_mail"]["result_message"], "");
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
        // 검수 모델의 준비된 답이 없어서 critique_draft에서 실패한다.
        let (base, _saver, dir) =
            start(&[EXTRACT], &[], &[("김대리", "kim@example.com")]).await;
        let (code, body) =
            post_process(&base, json!({"thread_id": "f1", "audio_path": "memo.wav"})).await;
        assert_eq!(code, 500);
        assert!(body["error"].as_str().unwrap().contains("소진"));
        assert_eq!(body["thread_id"], "f1");

        let (code, hist) = get_history(&base, "f1").await;
        assert_eq!(code, 200);
        let steps = hist["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 2); // sync_contacts까지는 저장되어 있다
        assert_eq!(steps[1]["node"], "sync_contacts");
        assert_eq!(hist["status"], "running"); // 끝나지 않았다
        assert_eq!(hist["final_mail"]["quality_score"], Value::Null); // 검수 전에 멈췄다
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
        assert!(html.contains(r#"id="rec""#));
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn mail_page_shows_the_finished_run() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        let body = json!({"thread_id": "t1", "audio_path": "memo.wav"});
        assert_eq!(post_process(&base, body).await.0, 200);
        assert_eq!(resume(&base, "t1", json!({"kind": "approve"})).await.0, 202);
        wait_finished(&base, "t1").await;

        let (code, kind, html) = get_page(&base, "/mail/t1").await;
        assert_eq!(code, 200);
        assert!(kind.starts_with("text/html"));
        assert!(html.contains("kim@example.com"));
        assert!(html.contains("내일 3시 회의 가능하신지요."));
        assert!(html.contains("실제로 보내지는 않았어요"));
        assert!(html.contains("내일 3시 회의 확인")); // 녹취록(전사문)
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn runs_page_shows_every_run_with_its_state() {
        let (base, _saver, dir) =
            start(&[EXTRACT, EXTRACT, EXTRACT], &[GOOD, GOOD, GOOD], &[("김대리", "kim@example.com")]).await;
        for id in ["sent1", "wait1", "drop1"] {
            let body = json!({"thread_id": id, "audio_path": "memo.wav"});
            assert_eq!(post_process(&base, body).await.0, 200);
        }
        for (id, kind) in [("sent1", "approve"), ("drop1", "discard")] {
            assert_eq!(resume(&base, id, json!({"kind": kind})).await.0, 202);
            wait_finished(&base, id).await;
        }

        let (code, _, html) = get_page(&base, "/runs").await;
        assert_eq!(code, 200);
        for (id, key) in [("sent1", "sent"), ("wait1", "waiting"), ("drop1", "discarded")] {
            assert!(html.contains(&format!("/mail/{id}")), "{id} 줄이 없다");
            assert!(html.contains(&format!(r#"data-status="{key}""#)), "{key} 상태가 없다");
        }
        std::fs::remove_dir_all(dir).ok();
    }

    async fn delete_run(base: &str, thread_id: &str) -> u16 {
        let resp = reqwest::Client::new()
            .delete(format!("{base}/v1/voice-mail/{thread_id}"))
            .send()
            .await
            .unwrap();
        resp.status().as_u16()
    }

    #[tokio::test]
    async fn delete_removes_the_history_and_frees_the_thread_id() {
        let (base, _saver, dir) =
            start(&[EXTRACT, EXTRACT], &[GOOD, GOOD], &[("김대리", "kim@example.com")]).await;
        let body = json!({"thread_id": "d1", "audio_path": "memo.wav"});
        assert_eq!(post_process(&base, body.clone()).await.0, 200); // 승인 대기 중인 기록도 지울 수 있다

        assert_eq!(delete_run(&base, "d1").await, 204);
        assert_eq!(get_history(&base, "d1").await.0, 404);
        let (_, _, html) = get_page(&base, "/runs").await;
        assert!(!html.contains("/mail/d1"));
        let again = post_process(&base, body).await; assert_eq!(again.0, 200, "{:?}", again.1); // 같은 번호로 다시 시작할 수 있다
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn delete_rejects_unknown_and_bad_ids() {
        let (base, _saver, dir) = start(&[], &[], &[]).await;
        assert_eq!(delete_run(&base, "nope").await, 404);
        assert_eq!(delete_run(&base, "a.b").await, 400);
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
        assert_eq!(post_process(&base, body).await.0, 200); // 승인 대기 화면에도 모델이 쓴 글이 들어간다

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
        assert_eq!(p["state"], "waiting"); // 발송 전 승인에서 멈춘다.
        assert!(p.get("error").is_none());
        let lines = p["progress"].as_array().unwrap();
        assert!(lines.last().unwrap().as_str().unwrap().contains("확인을 기다립니다"));

        let (code, hist) = get_history(&base, "bg1").await;
        assert_eq!(code, 200);
        assert_eq!(hist["status"], "waiting");
        assert_eq!(hist["ask"]["kind"], "approve_mail");
        assert_eq!(hist["final_mail"]["to_email"], "kim@example.com");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn a_failed_background_run_is_reported_as_failed() {
        // 검수 모델의 준비된 답이 없어서 critique_draft에서 실패한다.
        let (base, _saver, dir) =
            start(&[EXTRACT], &[], &[("김대리", "kim@example.com")]).await;
        let body = json!({"thread_id": "bg2", "audio_path": "memo.wav"});
        assert_eq!(post_start(&base, body).await.0, 202);

        let p = wait_finished(&base, "bg2").await;
        assert_eq!(p["state"], "failed");
        assert!(p["error"].as_str().unwrap().contains("소진"));

        let (_, hist) = get_history(&base, "bg2").await;
        assert_eq!(hist["steps"].as_array().unwrap().len(), 2); // 실패 전까지는 저장되어 있다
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

    // ---- 사람의 확인(resume) ----

    async fn resume(base: &str, thread_id: &str, answer: Value) -> (u16, Value) {
        let resp = reqwest::Client::new()
            .post(format!("{base}/v1/voice-mail/{thread_id}/resume"))
            .json(&answer)
            .send()
            .await
            .unwrap();
        (resp.status().as_u16(), resp.json().await.unwrap())
    }

    // 승인 대기까지 와 있는 실행을 만든다.
    async fn waiting_at_approval(base: &str, thread_id: &str) {
        let body = json!({"thread_id": thread_id, "audio_path": "memo.wav"});
        let (code, resp) = post_process(base, body).await;
        assert_eq!(code, 200);
        assert_eq!(resp["result"]["ask"]["kind"], "approve_mail");
    }

    #[tokio::test]
    async fn approve_sends_the_mail_and_the_run_is_done() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        waiting_at_approval(&base, "r1").await;

        let (code, resp) = resume(&base, "r1", json!({"kind": "approve"})).await;
        assert_eq!(code, 202);
        assert_eq!(resp["thread_id"], "r1");
        let p = wait_finished(&base, "r1").await;
        assert_eq!(p["state"], "done");

        let (_, hist) = get_history(&base, "r1").await;
        assert_eq!(hist["status"], "done");
        assert_eq!(hist["ask"], Value::Null);
        assert_eq!(hist["discarded"], false);
        assert!(!hist["final_mail"]["result_message"].as_str().unwrap().is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn edit_sends_the_edited_text() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        waiting_at_approval(&base, "r2").await;

        let edit = json!({"kind": "edit", "subject": "수정 제목", "body": "수정 본문"});
        assert_eq!(resume(&base, "r2", edit).await.0, 202);
        assert_eq!(wait_finished(&base, "r2").await["state"], "done");

        let (_, hist) = get_history(&base, "r2").await;
        assert_eq!(hist["final_mail"]["subject"], "수정 제목");
        assert_eq!(hist["final_mail"]["body"], "수정 본문");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn discard_ends_without_sending() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        waiting_at_approval(&base, "r3").await;

        assert_eq!(resume(&base, "r3", json!({"kind": "discard"})).await.0, 202);
        assert_eq!(wait_finished(&base, "r3").await["state"], "done");

        let (_, hist) = get_history(&base, "r3").await;
        assert_eq!(hist["status"], "done");
        assert_eq!(hist["discarded"], true);
        assert!(hist["final_mail"]["result_message"].as_str().unwrap().contains("폐기")); // 보내지 않았다
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn unknown_contact_asks_for_an_email_then_registers_it() {
        let (base, _saver, dir) = start(&[EXTRACT], &[GOOD], &[]).await;
        let body = json!({"thread_id": "r4", "audio_path": "memo.wav"});
        let (code, resp) = post_process(&base, body).await;
        assert_eq!(code, 200);
        assert_eq!(resp["result"]["status"], "waiting");
        assert_eq!(resp["result"]["ask"]["kind"], "enter_email");

        // 이메일 모양이 아니면 실행하기 전에 422로 막는다. 계속 대기 상태다.
        let bad = resume(&base, "r4", json!({"kind": "enter_email", "email": "kim"})).await;
        assert_eq!(bad.0, 422);

        let ok = json!({"kind": "enter_email", "email": "kim@example.com"});
        assert_eq!(resume(&base, "r4", ok).await.0, 202);
        // 이어서 검수를 거쳐 승인 대기까지 간다.
        assert_eq!(wait_finished(&base, "r4").await["state"], "waiting");
        let (_, hist) = get_history(&base, "r4").await;
        assert_eq!(hist["ask"]["kind"], "approve_mail");
        assert_eq!(hist["contact"]["action"], "created");
        assert_eq!(hist["final_mail"]["to_email"], "kim@example.com");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn two_people_with_the_same_name_ask_which_one() {
        let (base, _saver, dir) = start(
            &[EXTRACT],
            &[GOOD],
            &[("김대리", "a@example.com"), ("김대리", "b@example.com")],
        )
        .await;
        let body = json!({"thread_id": "r5", "audio_path": "memo.wav"});
        let (_, resp) = post_process(&base, body).await;
        let ask = &resp["result"]["ask"];
        assert_eq!(ask["kind"], "choose_contact");
        let candidates = ask["candidates"].as_array().unwrap();
        assert_eq!(candidates.len(), 2);

        // 후보에 없는 번호는 422
        let nope = json!({"kind": "pick_contact", "id": 9999});
        assert_eq!(resume(&base, "r5", nope).await.0, 422);

        let id = candidates[1]["id"].clone();
        let pick = json!({"kind": "pick_contact", "id": id});
        assert_eq!(resume(&base, "r5", pick).await.0, 202);
        assert_eq!(wait_finished(&base, "r5").await["state"], "waiting");
        let (_, hist) = get_history(&base, "r5").await;
        assert_eq!(hist["final_mail"]["to_email"], candidates[1]["email"]);
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn resume_rejects_what_it_cannot_accept() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        waiting_at_approval(&base, "r6").await;

        // 종류가 맞지 않는 답
        let wrong = resume(&base, "r6", json!({"kind": "enter_email", "email": "a@b.com"})).await;
        assert_eq!(wrong.0, 422);
        // 빈 수정 내용
        let empty = json!({"kind": "edit", "subject": "", "body": " "});
        assert_eq!(resume(&base, "r6", empty).await.0, 422);
        // 모르는 thread_id, 잘못된 thread_id
        assert_eq!(resume(&base, "nope", json!({"kind": "approve"})).await.0, 404);
        assert_eq!(resume(&base, "a b", json!({"kind": "approve"})).await.0, 400);

        // 끝난 실행에는 다시 답할 수 없다.
        assert_eq!(resume(&base, "r6", json!({"kind": "approve"})).await.0, 202);
        wait_finished(&base, "r6").await;
        assert_eq!(resume(&base, "r6", json!({"kind": "approve"})).await.0, 409);
        std::fs::remove_dir_all(dir).ok();
    }

        // ---- 음성 파일 업로드 ----

    #[test]
    fn content_type_decides_the_extension() {
        assert_eq!(ext_for("audio/webm;codecs=opus"), Some("webm")); // 파라미터는 버린다.
        assert_eq!(ext_for("Audio/WAV"), Some("wav"));
        assert_eq!(ext_for("audio/mp4"), Some("m4a"));
        assert_eq!(ext_for("audio/ogg; codecs=opus"), Some("ogg"));
        for bad in ["", "text/html", "video/webm", "application/octet-stream"] {
            assert_eq!(ext_for(bad), None, "{bad}");
        }
    }

    async fn upload_bytes(base: &str, content_type: Option<&str>, body: Vec<u8>) -> (u16, Value) {
        let mut req = reqwest::Client::new().post(format!("{base}/v1/voice-mail/upload"));
        if let Some(ct) = content_type {
            req = req.header("content-type", ct);
        }
        let resp = req.body(body).send().await.unwrap();
        // 413처럼 JSON이 아닌 응답은 글 그대로 담아 돌려준다.
        let code = resp.status().as_u16();
        let text = resp.text().await.unwrap();
        (code, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    #[tokio::test]
    async fn uploaded_file_is_saved_under_a_server_chosen_name_and_can_be_processed() {
        let (base, _saver, dir) =
            start(&[EXTRACT], &[GOOD], &[("김대리", "kim@example.com")]).await;
        let (code, resp) =
            upload_bytes(&base, Some("audio/webm;codecs=opus"), vec![1, 2, 3, 4]).await;
        assert_eq!(code, 201);
        let name = resp["audio_path"].as_str().unwrap().to_string();
        // 이름은 "2026-12-06_20-46-31.webm" 모양의 날짜와 시각이다.
        let stem = name.strip_suffix(".webm").unwrap_or(&name);
        assert!(
            chrono::NaiveDateTime::parse_from_str(stem, "%Y-%m-%d_%H-%M-%S").is_ok(),
            "{name}"
        );
        assert_eq!(std::fs::read(dir.join(&name)).unwrap(), [1, 2, 3, 4]);

        // 받은 이름을 그대로 실행에 쓸 수 있다.
        let body = json!({"thread_id": "up1", "audio_path": name});
        let (code, resp) = post_process(&base, body).await;
        assert_eq!(code, 200);
        assert_eq!(resp["result"]["ask"]["kind"], "approve_mail");

        // 첫 화면 목록에도 나온다.
        let (_, _, html) = get_page(&base, "/").await;
        assert!(html.contains(&format!("<option value=\"{name}\">")));
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn two_uploads_never_share_a_name() {
        let (base, _saver, dir) = start(&[], &[], &[]).await;
        let a = upload_bytes(&base, Some("audio/wav"), vec![1]).await.1;
        let b = upload_bytes(&base, Some("audio/wav"), vec![2]).await.1;
        assert_ne!(a["audio_path"], b["audio_path"]);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn same_second_gets_a_numbered_name_and_nothing_is_overwritten() {
        let dir = std::env::temp_dir().join(format!("vm-unique-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut names = vec![];
        for body in [b"a", b"b", b"c"] {
            let (name, mut f) = create_unique(&dir, "2026-12-06_20-46-31", "wav").unwrap();
            f.write_all(body).unwrap();
            names.push(name);
        }
        assert_eq!(
            names,
            ["2026-12-06_20-46-31.wav", "2026-12-06_20-46-31-2.wav", "2026-12-06_20-46-31-3.wav"]
        );
        assert_eq!(std::fs::read(dir.join(&names[0])).unwrap(), b"a");
        std::fs::remove_dir_all(dir).ok();
    }

    #[tokio::test]
    async fn upload_rejects_what_it_cannot_accept() {
        let (base, _saver, dir) = start(&[], &[], &[]).await;
        // 지원하지 않는 종류, 종류 없음
        assert_eq!(upload_bytes(&base, Some("text/html"), vec![1]).await.0, 415);
        assert_eq!(upload_bytes(&base, None, vec![1]).await.0, 415);
        // 빈 파일
        assert_eq!(upload_bytes(&base, Some("audio/wav"), vec![]).await.0, 400);
        // 너무 큰 파일
        let big = vec![0u8; MAX_AUDIO_BYTES + 1];
        assert_eq!(upload_bytes(&base, Some("audio/wav"), big).await.0, 413);
        // 거절된 것은 저장하지 않는다. (처음에 있던 memo.wav 하나뿐)
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).ok();
    }
}
