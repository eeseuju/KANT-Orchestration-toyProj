use super::contacts::ContactStore;
use super::llm_nodes::{critique_draft, process_audio, refine_draft};
use super::nodes::sync_contacts;
use super::send_email::send_email;
use super::state::VoiceMailState;
use crate::engine::Next;
use crate::engine::graph::{END, StateGraph};
use crate::llm::Llm;
use crate::prompts::Prompts;
use std::sync::Arc;

// 점수가 이 값 이상이면 발송
const PASS_SCORE: u8 = 4;

// 보완 한계 횟수 초과시 발송
const MAX_REFINES: u8 = 2;

// JSON 읽기에 실패한 직후면 같은 노드로 되돌아가고 아니면 다음으로 이동
fn retry_or(s: &VoiceMailState, this: &str, next: &str) -> Next {
    if s.parse_failures > 0 {
        Next::Node(this.to_string())
    } else {
        Next::Node(next.to_string())
    }
}

// 읽기 실패 -> 다시 검수 / 점수 4 이상 또는 보완 2회 -> 발송 / 그 외 -> 보완
fn after_critique(s: &VoiceMailState) -> Next {
    if s.parse_failures > 0 {
        return Next::Node("critique_draft".to_string());
    }
    if s.quality_score.unwrap_or(0) >= PASS_SCORE || s.iteration_count >= MAX_REFINES {
        Next::Node("send_email".to_string())
    } else {
        Next::Node("refine_draft".to_string())
    }
}

// 노드 연결
// process_audio → sync_contacts → critique_draft ─(통과)→ send_email → END
//                                      ↑   └(미달)→ refine_draft ─┘
pub fn build_graph<A, T, C>(
    audio: Arc<A>,
    critique: Arc<T>,
    refine: Arc<T>,
    prompts: Arc<Prompts>,
    store: Arc<C>,
) -> StateGraph<VoiceMailState>
where
    A: Llm + 'static,
    T: Llm + 'static,
    C: ContactStore + 'static,
{
    let mut g = StateGraph::new();

    // 모델, 프롬프트, 주소록이 필요한 노드는 클로저가 들고 있게 한다.
    // 클로저는 여러 번 호출되므로 부를 때마다 Arc를 복사해서 async 블록에 넘긴다.
    let (llm, p) = (audio, prompts.clone());
    g.add_node("process_audio", move |s| {
        let (llm, p) = (llm.clone(), p.clone());
        async move { process_audio(&*llm, &p, s).await }
    });

    g.add_node("sync_contacts", move |s| {
        let store = store.clone();
        async move { sync_contacts(&*store, s).await }
    });

    let (llm, p) = (critique, prompts.clone());
    g.add_node("critique_draft", move |s| {
        let (llm, p) = (llm.clone(), p.clone());
        async move { critique_draft(&*llm, &p, s).await }
    });

    let (llm, p) = (refine, prompts);
    g.add_node("refine_draft", move |s| {
        let (llm, p) = (llm.clone(), p.clone());
        async move { refine_draft(&*llm, &p, s).await }
    });

    g.add_node("send_email", send_email);

    g.set_entry_point("process_audio");

    g.add_conditional_edges("process_audio", |s| {
        retry_or(s, "process_audio", "sync_contacts")
    });
    
    g.add_edge("sync_contacts", "critique_draft");

    g.add_conditional_edges("critique_draft", after_critique);
    
    g.add_conditional_edges("refine_draft", |s| {
        retry_or(s, "refine_draft", "critique_draft")
    });

    g.add_edge("send_email", END);

    // 그림(Mermaid)용: 조건부 엣지가 갈 수 있는 곳
    g.declare_targets("process_audio", &["process_audio", "sync_contacts"]);
    g.declare_targets(
        "critique_draft",
        &["critique_draft", "refine_draft", "send_email"],
    );
    g.declare_targets("refine_draft", &["refine_draft", "critique_draft"]);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Status;
    use crate::engine::checkpoint::{Checkpointer, MemorySaver};
    use crate::llm::mock::MockLlm;
    use crate::voicemail::contacts::MemoryContacts;
    use std::time::{SystemTime, UNIX_EPOCH};

    const EXTRACT: &str = r#"{"transcript":"내일 3시 회의 확인","recipient_name":"김대리","mentioned_email":null,"subject":"회의 확인","body":"내일 3시 회의 가능하신지요."}"#;
    const GOOD: &str = r#"{"score":5,"feedback":""}"#;

    fn temp_audio() -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("vm-graph-{nanos}.wav"));
        std::fs::write(&path, [0u8; 16]).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn input(path: String) -> VoiceMailState {
        VoiceMailState {
            thread_id: "t".into(),
            audio_path: path,
            ..Default::default()
        }
    }

    fn app_with(
        store: MemoryContacts,
        saver: MemorySaver,
        audio: &[&str],
        critique: &[&str],
        refine: &[&str],
    ) -> crate::engine::graph::CompiledGraph<VoiceMailState, MemorySaver> {
        build_graph(
            Arc::new(MockLlm::new(audio)),
            Arc::new(MockLlm::new(critique)),
            Arc::new(MockLlm::new(refine)),
            Arc::new(Prompts::new().unwrap()),
            Arc::new(store),
        )
        .compile(saver)
        .unwrap()
    }

    fn app(
        store: MemoryContacts,
        saver: MemorySaver,
    ) -> crate::engine::graph::CompiledGraph<VoiceMailState, MemorySaver> {
        app_with(store, saver, &[EXTRACT], &[GOOD], &[])
    }

    const LOW: &str = r#"{"score":2,"feedback":"기한이 없습니다"}"#;
    const REFINED: &str = r#"{"subject":"회의 확인 요청","body":"내일 3시 회의 가능하신지요. 오늘 중 회신 부탁드립니다."}"#;

    async fn known_store() -> MemoryContacts {
        let store = MemoryContacts::new();
        store.add("김대리", "kim@example.com").await.unwrap();
        store
    }

    // 분기 규칙 표 테스트
    #[test]
    fn after_critique_follows_the_rule() {
        let go = |score: Option<u8>, iter: u8, fails: u8| {
            after_critique(&VoiceMailState {
                quality_score: score,
                iteration_count: iter,
                parse_failures: fails,
                ..Default::default()
            })
        };
        let to = |name: &str| Next::Node(name.to_string());

        assert_eq!(go(Some(4), 0, 0), to("send_email")); // 4점이면 통과
        assert_eq!(go(Some(5), 0, 0), to("send_email"));
        assert_eq!(go(Some(3), 0, 0), to("refine_draft")); // 3점이면 보완
        assert_eq!(go(Some(1), 1, 0), to("refine_draft"));
        assert_eq!(go(Some(3), 2, 0), to("send_email")); // 보완 2번 했으면 점수와 상관없이 발송
        assert_eq!(go(None, 0, 0), to("refine_draft")); // 점수가 없으면 미달로 본다
        assert_eq!(go(Some(5), 0, 1), to("critique_draft")); // 읽기 실패가 먼저다 (점수는 지난 라운드 것)
    }

    #[test]
    fn retry_or_goes_back_only_after_a_parse_failure() {
        let ok = VoiceMailState::default();
        let bad = VoiceMailState {
            parse_failures: 1,
            ..Default::default()
        };
        assert_eq!(
            retry_or(&ok, "process_audio", "sync_contacts"),
            Next::Node("sync_contacts".into())
        );
        assert_eq!(
            retry_or(&bad, "process_audio", "sync_contacts"),
            Next::Node("process_audio".into())
        );
    }

    #[tokio::test]
    async fn runs_all_nodes_in_order() {
        let store = MemoryContacts::new();
        store.add("김대리", "kim@example.com").await.unwrap();
        let saver = MemorySaver::new();
        let path = temp_audio();

        let out = app(store, saver.clone())
            .invoke("t1", input(path.clone()))
            .await
            .unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
        assert_eq!(out.quality_score, Some(5));
        assert!(out.result_message.contains("발송 완료"));

        let cps = saver.list("t1").await.unwrap();
        let nodes: Vec<&str> = cps.iter().map(|c| c.node.as_str()).collect();
        assert_eq!(
            nodes,
            [
                "process_audio",
                "sync_contacts",
                "critique_draft",
                "send_email"
            ]
        );
        assert_eq!(cps[3].status, Status::Done);
    }

    #[tokio::test]
    async fn stops_at_unknown_contact_then_resumes_after_it_is_added() {
        let store = MemoryContacts::new();
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app(store.clone(), saver.clone());

        // 주소록에 김대리가 없고 음성에도 이메일이 없어서 sync_contacts에서 멈춘다.
        assert!(graph.invoke("t2", input(path.clone())).await.is_err());
        let cps = saver.list("t2").await.unwrap();
        assert_eq!(cps.len(), 1); // process_audio까지는 저장됐다
        assert_eq!(cps[0].next_node.as_deref(), Some("sync_contacts"));

        // 연락처를 넣고 이어서 실행하면, 음성 처리는 다시 하지 않고 sync_contacts부터 간다.
        store.add("김대리", "kim@example.com").await.unwrap();
        let out = graph.resume("t2").await.unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
        assert_eq!(saver.list("t2").await.unwrap().len(), 4);
    }

    #[tokio::test]
    async fn progress_messages_tell_the_user_what_happens() {
        use crate::voicemail::progress::describe;
        use std::sync::Mutex;

        let store = MemoryContacts::new();
        let path = temp_audio();
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = lines.clone();
        let graph = app(store, MemorySaver::new())
            .with_on_event(move |e| sink.lock().unwrap().push(describe(e)));

        // 주소록이 비어 있어서 sync_contacts에서 실패한다.
        assert!(graph.invoke("t3", input(path.clone())).await.is_err());
        std::fs::remove_file(path).ok();

        let lines = lines.lock().unwrap().clone();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0], "음성 분석 중...");
        assert_eq!(lines[1], "음성 분석 완료");
        assert_eq!(lines[2], "주소록 확인 중...");
        assert!(lines[3].starts_with("주소록 확인 실패: "));
        assert!(lines[3].contains("김대리")); // 사용자가 원인을 알 수 있다
    }

    // 루프와 재시도를 실제 그래프로 확인
    fn node_names(cps: &[crate::engine::checkpoint::Checkpoint]) -> Vec<&str> {
        cps.iter().map(|c| c.node.as_str()).collect()
    }

    #[tokio::test]
    async fn refines_once_then_passes() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        // 1차 검수 2점 → 보완 → 2차 검수 4점 → 발송
        let graph = app_with(
            known_store().await,
            saver.clone(),
            &[EXTRACT],
            &[LOW, r#"{"score":4,"feedback":""}"#],
            &[REFINED],
        );
        let out = graph.invoke("r1", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(out.iteration_count, 1);
        assert_eq!(out.subject, "회의 확인 요청"); // 보완된 제목이 최종 상태에 있다
        let rounds: Vec<(u8, u8)> = out.evaluations.iter().map(|e| (e.round, e.score)).collect();
        assert_eq!(rounds, [(1, 2), (2, 4)]); // 평가 이력(③)이 라운드별로 남는다

        let cps = saver.list("r1").await.unwrap();
        assert_eq!(
            node_names(&cps),
            [
                "process_audio",
                "sync_contacts",
                "critique_draft",
                "refine_draft",
                "critique_draft",
                "send_email"
            ]
        );
    }

    #[tokio::test]
    async fn sends_after_two_refines_even_if_score_stays_low() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app_with(
            known_store().await,
            saver.clone(),
            &[EXTRACT],
            &[LOW, LOW, LOW], // 검수는 3번 일어난다
            &[REFINED, REFINED],
        );
        let out = graph.invoke("r2", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(out.iteration_count, 2);
        assert_eq!(out.evaluations.len(), 3);
        assert_eq!(out.quality_score, Some(2)); // 점수가 낮아도 보냈다
        assert!(out.result_message.contains("발송 완료"));
        assert_eq!(saver.list("r2").await.unwrap().len(), 8);
    }

    #[tokio::test]
    async fn retries_the_same_node_after_bad_json() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        // 음성 모델이 첫 답은 JSON이 아니고, 두 번째 답은 정상이다.
        let graph = app_with(
            known_store().await,
            saver.clone(),
            &["JSON 아님", EXTRACT],
            &[GOOD],
            &[],
        );
        let out = graph.invoke("j1", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(out.parse_failures, 0); // 성공해서 되돌아갔다
        assert_eq!(out.recipient_name, "김대리");
        let cps = saver.list("j1").await.unwrap();
        assert_eq!(
            node_names(&cps),
            [
                "process_audio", // 실패한 시도도 한 번 저장된다
                "process_audio",
                "sync_contacts",
                "critique_draft",
                "send_email"
            ]
        );
    }

    #[tokio::test]
    async fn gives_up_when_retry_also_returns_bad_json() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app_with(
            known_store().await,
            saver.clone(),
            &["JSON 아님", "여전히 아님"],
            &[],
            &[],
        );
        let err = graph.invoke("j2", input(path.clone())).await.unwrap_err();
        std::fs::remove_file(path).ok();

        assert!(err.to_string().contains("재시도"));
        let cps = saver.list("j2").await.unwrap();
        assert_eq!(cps.len(), 1); // 첫 실패(재시도 신호)만 저장되어 있다
        assert_eq!(cps[0].next_node.as_deref(), Some("process_audio"));
    }

    #[tokio::test]
    async fn critique_bad_json_retries_without_losing_the_draft() {
        let path = temp_audio();
        let graph = app_with(
            known_store().await,
            MemorySaver::new(),
            &[EXTRACT],
            &["4점", GOOD], // 첫 검수 답이 JSON이 아니다
            &[],
        );
        let out = graph.invoke("j3", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        assert_eq!(out.evaluations.len(), 1); // 실패한 시도는 평가 이력에 들어가지 않는다
        assert_eq!(out.evaluations[0].round, 1);
        assert_eq!(out.iteration_count, 0); // 보완은 일어나지 않았다
    }

    // ---- ----

    #[test]
    fn the_mermaid_picture_shows_the_loop() {
        let g = build_graph(
            Arc::new(MockLlm::new(&[])),
            Arc::new(MockLlm::new(&[])),
            Arc::new(MockLlm::new(&[])),
            Arc::new(Prompts::new().unwrap()),
            Arc::new(MemoryContacts::new()),
        );
        let m = g.to_mermaid();
        for line in [
            "__start__([시작]) --> process_audio",
            "sync_contacts --> critique_draft",
            "critique_draft -.-> refine_draft",
            "refine_draft -.-> critique_draft",
            "send_email --> __end__([끝])",
        ] {
            assert!(m.contains(line), "{line}\n{m}");
        }
    }

    #[tokio::test]
    async fn time_travel_reruns_from_a_past_step_with_an_edited_body() {
        let saver = MemorySaver::new();
        let graph = app_with(known_store().await, saver.clone(), &[EXTRACT], &[GOOD, GOOD], &[]);
        let path = temp_audio();
        let first = graph.invoke("orig", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        // step 2(주소록 확인 직후)로 돌아가 본문을 고치고, 새 갈래로 이어서 실행한다.
        graph
            .fork("orig", 2, "alt", |mut s| {
                s.body = "수정된 본문".into();
                s
            })
            .await
            .unwrap();
        let second = graph.resume("alt").await.unwrap();

        assert_eq!(second.body, "수정된 본문");
        assert_ne!(first.body, second.body); // 원래 실행의 결과는 그대로
        let alt = saver.list("alt").await.unwrap();
        assert_eq!(
            node_names(&alt),
            ["process_audio", "sync_contacts", "critique_draft", "send_email"]
        );
        assert_eq!(alt.last().unwrap().status, Status::Done);
        assert_eq!(saver.list("orig").await.unwrap().len(), 4);
    }
}
