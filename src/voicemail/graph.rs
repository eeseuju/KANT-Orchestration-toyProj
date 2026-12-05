use super::contacts::ContactStore;
use super::llm_nodes::{critique_draft, process_audio, refine_draft};
use super::nodes::{approve_mail, sync_contacts};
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

// 읽기 실패 -> 다시 검수 / 점수 4 이상 또는 보완 2회 -> 발송 전 승인 / 그 외 -> 보완
fn after_critique(s: &VoiceMailState) -> Next {
    if s.parse_failures > 0 {
        return Next::Node("critique_draft".to_string());
    }
    if s.quality_score.unwrap_or(0) >= PASS_SCORE || s.iteration_count >= MAX_REFINES {
        Next::Node("approve_mail".to_string())
    } else {
        Next::Node("refine_draft".to_string())
    }
}

// HITL 필요 시 멈추고 (같은 노드를 다시 실행해야 하므로) 없으면 검수로 이동
fn after_sync(s: &VoiceMailState) -> Next {
    if s.ask.is_some() {
        Next::Pause
    } else if s.discarded {
        Next::End
    } else {
        Next::Node("critique_draft".to_string())
    }
}

// HITL 처리 결과
fn after_approval(s: &VoiceMailState) -> Next {
    if s.ask.is_some() {
        Next::Pause
    } else if s.discarded {
        Next::End
    } else {
        Next::Node("send_email".to_string())
    }
}

// 노드 연결
// process_audio → sync_contacts → critique_draft ─(통과)→ approve_mail → send_email → END
//   (사람에게 묻고 멈춤 ↺)             ↑   └(미달)→ refine_draft ─┘   (사람에게 묻고 멈춤 ↺, 폐기하면 END)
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

    g.add_node("approve_mail", approve_mail);

    g.add_node("send_email", send_email);

    g.set_entry_point("process_audio");

    g.add_conditional_edges("process_audio", |s| {
        retry_or(s, "process_audio", "sync_contacts")
    });

    g.add_conditional_edges("sync_contacts", after_sync);

    g.add_conditional_edges("critique_draft", after_critique);
    
    g.add_conditional_edges("refine_draft", |s| {
        retry_or(s, "refine_draft", "critique_draft")
    });

    g.add_conditional_edges("approve_mail", after_approval);

    g.add_edge("send_email", END);

    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Status;
    use crate::engine::checkpoint::{Checkpoint, Checkpointer, MemorySaver};
    use crate::engine::graph::CompiledGraph;
    use crate::llm::mock::MockLlm;
    use crate::voicemail::contacts::MemoryContacts;
    use crate::voicemail::state::{Answer, Ask};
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

    type App = CompiledGraph<VoiceMailState, MemorySaver>;

    fn app_with(
        store: MemoryContacts,
        saver: MemorySaver,
        audio: &[&str],
        critique: &[&str],
        refine: &[&str],
    ) -> App {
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

    fn app(store: MemoryContacts, saver: MemorySaver) -> App {
        app_with(store, saver, &[EXTRACT], &[GOOD], &[])
    }

    const LOW: &str = r#"{"score":2,"feedback":"기한이 없습니다"}"#;
    const REFINED: &str = r#"{"subject":"회의 확인 요청","body":"내일 3시 회의 가능하신지요. 오늘 중 회신 부탁드립니다."}"#;

    async fn known_store() -> MemoryContacts {
        let store = MemoryContacts::new();
        store.add("김대리", "kim@example.com").await.unwrap();
        store
    }

    // 사람의 답을 넣고 재개한다. (서버의 resume이 하는 일)
    async fn answer(graph: &App, thread_id: &str, a: Answer) -> VoiceMailState {
        graph
            .resume_with(thread_id, move |mut s| {
                s.answer = Some(a);
                s
            })
            .await
            .unwrap()
    }

    // 발송 승인 단계에서 멈춘 실행을 승인해서 끝까지 보낸다.
    async fn approve(graph: &App, thread_id: &str) -> VoiceMailState {
        answer(graph, thread_id, Answer::Approve).await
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

        assert_eq!(go(Some(4), 0, 0), to("approve_mail")); // 4점이면 통과 (발송 전 승인으로)
        assert_eq!(go(Some(5), 0, 0), to("approve_mail"));
        assert_eq!(go(Some(3), 0, 0), to("refine_draft")); // 3점이면 보완
        assert_eq!(go(Some(1), 1, 0), to("refine_draft"));
        assert_eq!(go(Some(3), 2, 0), to("approve_mail")); // 보완 2번 했으면 점수와 상관없이 승인 단계로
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

    // 멈춤 규칙 표 테스트
    #[test]
    fn pause_rules_follow_the_question_and_the_discard_flag() {
        let ask = |a: Option<Ask>, discarded: bool| VoiceMailState {
            ask: a,
            discarded,
            ..Default::default()
        };
        let to = |name: &str| Next::Node(name.to_string());

        assert_eq!(after_sync(&ask(None, false)), to("critique_draft"));
        assert_eq!(after_sync(&ask(Some(Ask::EnterEmail), false)), Next::Pause);
        let confirm = Ask::ConfirmContact { email: "p@example.com".into() };
        assert_eq!(after_sync(&ask(Some(confirm), false)), Next::Pause);
        assert_eq!(after_sync(&ask(None, true)), Next::End); // 저장을 거절했으면 검수 없이 끝낸다

        assert_eq!(after_approval(&ask(None, false)), to("send_email"));
        assert_eq!(after_approval(&ask(Some(Ask::ApproveMail), false)), Next::Pause);
        assert_eq!(after_approval(&ask(None, true)), Next::End); // 폐기하면 발송하지 않고 끝낸다
        assert_eq!(after_approval(&ask(Some(Ask::ApproveMail), true)), Next::Pause); // 물을 것이 먼저다
    }

    #[tokio::test]
    async fn runs_until_the_approval_then_sends_after_approve() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app(known_store().await, saver.clone());

        // 승인 단계에서 멈춘다. 아직 발송하지 않았다.
        let out = graph.invoke("t1", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
        assert_eq!(out.quality_score, Some(5));
        assert_eq!(out.ask, Some(Ask::ApproveMail));
        assert_eq!(out.result_message, ""); // 발송 전
        let cps = saver.list("t1").await.unwrap();
        assert_eq!(
            node_names(&cps),
            ["process_audio", "sync_contacts", "critique_draft", "approve_mail"]
        );
        assert_eq!(cps[3].status, Status::Waiting);
        assert_eq!(cps[3].next_node.as_deref(), Some("approve_mail")); // 재개하면 같은 노드가 다시 실행된다

        // 승인하면 발송하고 끝난다.
        let out = approve(&graph, "t1").await;
        assert!(out.result_message.contains("발송 완료"));
        assert_eq!(out.ask, None);
        let cps = saver.list("t1").await.unwrap();
        assert_eq!(
            node_names(&cps),
            [
                "process_audio",
                "sync_contacts",
                "critique_draft",
                "approve_mail",
                "approve_mail", // 재개해서 다시 실행한 기록
                "send_email"
            ]
        );
        assert_eq!(cps[5].status, Status::Done);
    }

    #[tokio::test]
    async fn edit_sends_the_edited_mail() {
        let path = temp_audio();
        let graph = app(known_store().await, MemorySaver::new());
        graph.invoke("e1", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        let edit = Answer::Edit {
            subject: "회의 취소".into(),
            body: "내일 회의는 취소합니다.".into(),
        };
        let out = answer(&graph, "e1", edit).await;
        assert_eq!(out.subject, "회의 취소");
        assert_eq!(out.body, "내일 회의는 취소합니다.");
        assert!(out.result_message.contains("발송 완료"));
    }

    #[tokio::test]
    async fn discard_ends_without_sending() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app(known_store().await, saver.clone());
        graph.invoke("d1", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        let out = answer(&graph, "d1", Answer::Discard).await;
        assert!(out.discarded);
        assert!(out.result_message.contains("폐기"));

        let cps = saver.list("d1").await.unwrap();
        assert!(!node_names(&cps).contains(&"send_email")); // 발송 노드는 실행되지 않았다
        assert_eq!(cps.last().unwrap().status, Status::Done);
        assert_eq!(cps.last().unwrap().next_node, None);
    }

    #[tokio::test]
    async fn unknown_contact_pauses_then_the_entered_email_registers_it() {
        let store = MemoryContacts::new();
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app(store.clone(), saver.clone());

        // 주소록에 김대리가 없고 음성에도 이메일이 없어서 sync_contacts에서 사람에게 묻는다. (에러가 아니다)
        let out = graph.invoke("t2", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(out.ask, Some(Ask::EnterEmail));
        let cps = saver.list("t2").await.unwrap();
        assert_eq!(node_names(&cps), ["process_audio", "sync_contacts"]);
        assert_eq!(cps[1].status, Status::Waiting);
        assert!(store.find_by_name("김대리").await.unwrap().is_empty()); // 아직 등록 전

        // 이메일을 알려 주면 등록하고 이어서 간다. 음성 처리는 다시 하지 않는다.
        let out = answer(&graph, "t2", Answer::EnterEmail { email: "kim@example.com".into() }).await;
        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
        assert_eq!(out.contact_action.as_deref(), Some("created"));
        assert_eq!(out.ask, Some(Ask::ApproveMail)); // 다음 멈춤은 발송 승인
        assert_eq!(store.find_by_name("김대리").await.unwrap().len(), 1);
        assert_eq!(saver.list("t2").await.unwrap().len(), 5);
    }

    // 음성에서 이메일을 들은 경우(주소록에는 없는 이름)
    const EXTRACT_WITH_EMAIL: &str = r#"{"transcript":"박과장에게 메일, park@example.com","recipient_name":"박과장","mentioned_email":"park@example.com","subject":"회의 확인","body":"내일 3시 회의 가능하신지요."}"#;

    fn confirm_app(store: MemoryContacts, saver: MemorySaver) -> App {
        app_with(store, saver, &[EXTRACT_WITH_EMAIL], &[GOOD], &[])
    }

    #[tokio::test]
    async fn heard_email_pauses_for_confirmation_then_approve_saves_and_continues() {
        let store = MemoryContacts::new();
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = confirm_app(store.clone(), saver.clone());

        let out = graph.invoke("c1", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(out.ask, Some(Ask::ConfirmContact { email: "park@example.com".into() }));
        assert!(store.find_by_name("박과장").await.unwrap().is_empty()); // 승인 전에는 저장하지 않는다
        let cps = saver.list("c1").await.unwrap();
        assert_eq!(node_names(&cps), ["process_audio", "sync_contacts"]);
        assert_eq!(cps[1].status, Status::Waiting);

        let out = answer(&graph, "c1", Answer::Approve).await;
        assert_eq!(out.contact_action.as_deref(), Some("created"));
        assert_eq!(out.ask, Some(Ask::ApproveMail)); // 다음 멈춤은 발송 승인
        assert_eq!(store.find_by_name("박과장").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn discarding_the_new_contact_ends_the_run_before_the_review() {
        let store = MemoryContacts::new();
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = confirm_app(store.clone(), saver.clone());
        graph.invoke("c2", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        let out = answer(&graph, "c2", Answer::Discard).await;
        assert!(out.discarded);
        assert!(store.find_by_name("박과장").await.unwrap().is_empty());
        let cps = saver.list("c2").await.unwrap();
        let names = node_names(&cps);
        assert!(!names.contains(&"critique_draft") && !names.contains(&"send_email"));
        assert_eq!(cps.last().unwrap().status, Status::Done);
        assert_eq!(cps.last().unwrap().next_node, None);
    }

    #[tokio::test]
    async fn correcting_the_heard_email_saves_the_corrected_one() {
        let store = MemoryContacts::new();
        let path = temp_audio();
        let graph = confirm_app(store.clone(), MemorySaver::new());
        graph.invoke("c3", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        let fixed = Answer::EnterEmail { email: "park2@example.com".into() };
        let out = answer(&graph, "c3", fixed).await;
        assert_eq!(out.recipient_email.as_deref(), Some("park2@example.com"));
        let saved = store.find_by_name("박과장").await.unwrap();
        assert_eq!((saved.len(), saved[0].email.as_str()), (1, "park2@example.com"));
    }

    #[tokio::test]
    async fn resume_without_an_answer_after_the_contact_was_added_just_continues() {
        let store = MemoryContacts::new();
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app(store.clone(), saver.clone());
        graph.invoke("t4", input(path.clone())).await.unwrap(); // sync_contacts에서 멈춤
        std::fs::remove_file(path).ok();

        store.add("김대리", "kim@example.com").await.unwrap(); // 사람이 밖에서 연락처를 넣었다
        let out = graph.resume("t4").await.unwrap(); // 답 없이 재개: 다시 찾아서 이어간다
        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
        assert_eq!(out.ask, Some(Ask::ApproveMail));
    }

    #[tokio::test]
    async fn two_people_with_the_same_name_pause_and_the_pick_decides() {
        let store = MemoryContacts::new();
        store.add("김대리", "a@example.com").await.unwrap();
        let b = store.add("김대리", "b@example.com").await.unwrap();
        let path = temp_audio();
        let graph = app(store, MemorySaver::new());

        let out = graph.invoke("t5", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();
        match out.ask {
            Some(Ask::ChooseContact { ref candidates }) => assert_eq!(candidates.len(), 2),
            ref other => panic!("{other:?}"),
        }
        let out = answer(&graph, "t5", Answer::PickContact { id: b.id }).await;
        assert_eq!(out.recipient_email.as_deref(), Some("b@example.com"));
    }

    #[tokio::test]
    async fn a_wrong_answer_fails_but_the_run_keeps_waiting_for_a_right_one() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        let graph = app(MemoryContacts::new(), saver.clone());
        graph.invoke("t6", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        let bad = graph
            .resume_with("t6", |mut s| {
                s.answer = Some(Answer::EnterEmail { email: "nope".into() });
                s
            })
            .await;
        assert!(bad.is_err());
        // 실패한 노드는 저장되지 않으므로 마지막 기록은 그대로 "기다리는 중"이다.
        let last = saver.load_latest("t6").await.unwrap().unwrap();
        assert_eq!((last.step, last.status), (2, Status::Waiting));

        let out = answer(&graph, "t6", Answer::EnterEmail { email: "kim@example.com".into() }).await;
        assert_eq!(out.recipient_email.as_deref(), Some("kim@example.com"));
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

        // 주소록이 비어 있어서 sync_contacts에서 사람의 확인을 기다린다.
        graph.invoke("t3", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();

        let lines = lines.lock().unwrap().clone();
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[0], "음성 분석 중...");
        assert_eq!(lines[1], "음성 분석 완료");
        assert_eq!(lines[2], "주소록 확인 중...");
        assert_eq!(lines[3], "주소록 확인 완료"); // 멈춤도 노드는 끝난 것이다
        assert!(lines[4].contains("주소록 확인")); // 어느 단계에서 기다리는지 알린다
        assert!(lines[4].contains("기다립니다."));
    }

    // 루프와 재시도를 실제 그래프로 확인
    fn node_names(cps: &[Checkpoint]) -> Vec<&str> {
        cps.iter().map(|c| c.node.as_str()).collect()
    }

    #[tokio::test]
    async fn refines_once_then_passes() {
        let saver = MemorySaver::new();
        let path = temp_audio();
        // 1차 검수 2점 → 보완 → 2차 검수 4점 → 발송 승인 → 발송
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

        approve(&graph, "r1").await;
        let cps = saver.list("r1").await.unwrap();
        assert_eq!(
            node_names(&cps),
            [
                "process_audio",
                "sync_contacts",
                "critique_draft",
                "refine_draft",
                "critique_draft",
                "approve_mail",
                "approve_mail",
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
        graph.invoke("r2", input(path.clone())).await.unwrap();
        std::fs::remove_file(path).ok();
        let out = approve(&graph, "r2").await;

        assert_eq!(out.iteration_count, 2);
        assert_eq!(out.evaluations.len(), 3);
        assert_eq!(out.quality_score, Some(2)); // 점수가 낮아도 보냈다
        assert!(out.result_message.contains("발송 완료"));
        // process, sync, (critique, refine) x2, critique, approve(멈춤), approve, send
        assert_eq!(saver.list("r2").await.unwrap().len(), 10);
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
                "approve_mail"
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
        let second = graph.resume("alt").await.unwrap(); // 검수를 다시 하고 승인 단계에서 멈춘다

        assert_eq!(second.body, "수정된 본문");
        assert_ne!(first.body, second.body); // 원래 실행의 결과는 그대로
        let alt = saver.list("alt").await.unwrap();
        assert_eq!(
            node_names(&alt),
            ["process_audio", "sync_contacts", "critique_draft", "approve_mail"]
        );
        assert_eq!(alt.last().unwrap().status, Status::Waiting);
        assert_eq!(saver.list("orig").await.unwrap().len(), 4);

        // 갈라진 갈래도 승인하면 고친 본문으로 발송된다.
        let sent = approve(&graph, "alt").await;
        assert!(sent.result_message.contains("발송 완료"));
        assert_eq!(sent.body, "수정된 본문");
    }
}
