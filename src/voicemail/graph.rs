use super::contacts::ContactStore;
use super::llm_nodes::{critique_draft, process_audio, refine_draft};
use super::nodes::sync_contacts;
use super::send_email::send_email;
use super::state::VoiceMailState;
use crate::engine::graph::{END, StateGraph};
use crate::llm::Llm;
use crate::prompts::Prompts;
use std::sync::Arc;

// 노드 연결
// 직선 연결 시: process_audio → sync_contacts → critique_draft → send_email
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
    g.add_edge("process_audio", "sync_contacts");
    g.add_edge("sync_contacts", "critique_draft");
    g.add_edge("critique_draft", "send_email");
    g.add_edge("refine_draft", "critique_draft");
    g.add_edge("send_email", END);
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

    fn app(
        store: MemoryContacts,
        saver: MemorySaver,
    ) -> crate::engine::graph::CompiledGraph<VoiceMailState, MemorySaver> {
        build_graph(
            Arc::new(MockLlm::new(&[EXTRACT])),
            Arc::new(MockLlm::new(&[GOOD])),
            Arc::new(MockLlm::new(&[])),
            Arc::new(Prompts::new().unwrap()),
            Arc::new(store),
        )
        .compile(saver)
        .unwrap()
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
}