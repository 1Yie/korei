//! Exercise the engine with deterministic providers, including a stalled summary.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use agent_kernel::channels::UiSink;
use agent_kernel::compaction::{estimate_tokens, model_history};
use agent_kernel::engine::{
    CompactOutcome, CompactionBudget, Engine, EngineIo, RoundModel, RoundRouter,
};
use agent_kernel::tools::{registry::ToolSpec, ToolCtx, ToolRegistry};
use agent_llm_core::types::NoticeKind;
use agent_llm_core::{ChatMessage, ModelParams, ToolCall};
use agent_testkit::ScriptedProvider;
use tokio::sync::{mpsc, Notify};

fn fixture(
    window: usize,
) -> (
    Engine,
    EngineIo,
    Arc<ScriptedProvider>,
    Arc<ScriptedProvider>,
) {
    let foreground = Arc::new(ScriptedProvider::new());
    let summary = Arc::new(ScriptedProvider::new());
    let mut engine = Engine::new(
        foreground.clone(),
        Arc::new(ToolRegistry::new()),
        Arc::new(ToolCtx::new()),
        "base",
        0.0,
    );
    engine.set_context_window(window);
    engine.set_compaction_provider(summary.clone());
    let io = EngineIo {
        ui_tx: UiSink::channel().0,
        steer_rx: mpsc::channel(4).1,
        notice_rx: mpsc::channel(4).1,
        cancel: Arc::new(AtomicBool::new(false)),
    };
    (engine, io, foreground, summary)
}

fn history() -> Vec<ChatMessage> {
    vec![
        ChatMessage::system("fixed"),
        ChatMessage::user("old"),
        ChatMessage::assistant("A".repeat(13_000)),
        ChatMessage::user("latest task"),
    ]
}

fn trailing_call(result: &str) -> [ChatMessage; 3] {
    let mut call = ChatMessage::assistant("");
    call.tool_calls = Some(vec![ToolCall {
        id: "recent".into(),
        name: "read".into(),
        arguments: "{}".into(),
    }]);
    [
        ChatMessage::user_steer("keep the correction"),
        call,
        ChatMessage::tool_result("recent", result),
    ]
}

#[tokio::test]
async fn split_prefix_keeps_all_fragments_and_commits_one_final_note() {
    let (mut engine, mut io, foreground, summary) = fixture(2_000);
    let mut rows = history();
    rows[2] = ChatMessage::assistant("界".repeat(5_000));
    rows.extend(trailing_call("recent evidence"));
    let original = rows.clone();
    for n in 0..10 {
        summary.script_text(&format!("merged {n}"));
    }
    let CompactOutcome::Compacted(outcome) = engine.compact_now(&mut io, &mut rows).await.unwrap()
    else {
        panic!("expected a segmented summary");
    };
    assert!(foreground.calls.lock().unwrap().is_empty());
    assert!(summary
        .calls
        .lock()
        .unwrap()
        .iter()
        .all(|(model, _, tools)| model == "base" && !tools));
    let requests = summary.seen_messages.lock().unwrap();
    assert!(requests.len() >= 3);
    assert_eq!(outcome.note, format!("merged {}", requests.len() - 1));
    let mut count = 0;
    for (n, messages) in requests.iter().enumerate() {
        let request = [
            ChatMessage::system(&messages[0]),
            ChatMessage::user(&messages[1]),
        ];
        assert!(estimate_tokens(&request) + 200 <= 2_000);
        count += messages[1].matches('界').count();
        if n > 0 {
            assert!(messages[1].contains(&format!("prior summary: merged {}", n - 1)));
        }
    }
    assert_eq!(count, 5_000);
    assert_eq!(rows.len(), original.len() + 2);
    let wire = model_history(&rows);
    assert_eq!(wire[1].notice, Some(NoticeKind::CompactedMemory));
    assert_eq!(wire[2..], original[3..]);
    assert_eq!(estimate_tokens(&wire), outcome.after_tokens);
    assert!(outcome.after_tokens < 1_800);
}

#[tokio::test]
async fn later_page_failure_never_publishes_an_intermediate_note() {
    let (mut engine, mut io, _, summary) = fixture(2_000);
    let mut rows = history();
    let original = rows.clone();
    summary.script_text("incomplete");
    summary.script_text("");
    assert!(engine.compact_now(&mut io, &mut rows).await.is_err());
    assert_eq!(summary.calls.lock().unwrap().len(), 2);
    assert_eq!(rows, original);
}

#[tokio::test]
async fn reserved_output_and_live_cost_cannot_displace_the_latest_tool_group() {
    let (mut engine, mut io, _, summary) = fixture(4_000);
    engine.set_host_projection(Arc::new(|| 1_000));
    engine.set_model_params(ModelParams {
        max_tokens: Some(1_200),
        ..Default::default()
    });
    let mut rows = history();
    rows.extend(trailing_call(&"e".repeat(8_000)));
    let original = rows.clone();
    assert!(engine
        .compact_now(&mut io, &mut rows)
        .await
        .unwrap_err()
        .contains("预算"));
    assert_eq!(rows, original);
    let mut huge = vec![
        ChatMessage::system("fixed"),
        ChatMessage::user("X".repeat(24_000)),
    ];
    assert!(engine
        .compact_now(&mut io, &mut huge)
        .await
        .unwrap_err()
        .contains("保留原文"));
    assert!(summary.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn cancelling_either_kind_of_summary_never_starts_a_foreground_sample_or_suppresses_retry() {
    for manual in [false, true] {
        let (mut engine, mut io, foreground, summary) = fixture(4_000);
        let mut rows = history();
        let before = rows.clone();
        *summary.gate.lock().unwrap() = Some(Arc::new(Notify::new()));
        let cancel = io.cancel.clone();
        let stop = async {
            while summary.gate.lock().unwrap().is_some() {
                tokio::task::yield_now().await;
            }
            cancel.store(true, Ordering::Release);
        };
        let work = async {
            if manual {
                assert!(matches!(
                    engine.compact_now(&mut io, &mut rows).await,
                    Ok(CompactOutcome::Cancelled)
                ));
            } else {
                assert!(engine
                    .run_turn(&mut io, &mut rows, "continue".into())
                    .await
                    .is_err());
            }
        };
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(work, stop);
        })
        .await
        .expect("cancel must stop a stalled summary");
        assert!(foreground.calls.lock().unwrap().is_empty());
        assert!(engine.compacted_this_turn().is_none());
        if manual {
            assert_eq!(rows, before);
        } else {
            assert!(rows.starts_with(&before));
            assert!(rows.iter().all(|row| !row
                .content
                .as_deref()
                .unwrap_or_default()
                .contains("压缩失败")));
        }
        cancel.store(false, Ordering::Release);
        summary.script_text("ready");
        foreground.script_text("answer");
        let outcome = engine
            .run_turn(&mut io, &mut rows, "resume".into())
            .await
            .unwrap();
        assert_eq!(outcome.text, "answer");
        assert!(engine.compacted_this_turn().is_some());
        assert_eq!(foreground.calls.lock().unwrap().len(), 1);
    }
}

struct Router(Arc<ScriptedProvider>);

#[async_trait::async_trait]
impl RoundRouter for Router {
    fn compaction_budget(
        &self,
        _: Option<&serde_json::Value>,
        _: &ToolRegistry,
    ) -> Option<CompactionBudget> {
        Some(CompactionBudget {
            context_window: 4_000,
            max_tokens: Some(800),
            tool_tokens: 100,
        })
    }

    async fn select(
        &mut self,
        history: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: &ToolRegistry,
        _: &str,
    ) -> Result<Option<RoundModel>, String> {
        let messages = model_history(history);
        assert_eq!(messages[1].notice, Some(NoticeKind::CompactedMemory));
        assert!(history
            .iter()
            .any(|row| row.content.as_deref() == Some("old")));
        Ok(Some(RoundModel {
            provider: self.0.clone(),
            model: "specialist".into(),
            params: ModelParams::EMPTY,
            context_window: 4_000,
            effort: None,
            messages,
            tools: None,
        }))
    }
    fn allows(&self, _: &str, _: Option<&ToolSpec>) -> bool {
        true
    }
    fn recover(&mut self) -> bool {
        false
    }
    fn finished(&mut self, _: Option<(u32, u32, u32)>, _: bool) {}
}

#[tokio::test]
async fn routed_turn_compacts_before_select_using_the_foreground_budget_and_base_summarizer() {
    let (mut engine, mut io, foreground, summary) = fixture(32_000);
    let route = Arc::new(ScriptedProvider::new());
    route.script_text("specialist answer");
    summary.script_text("summary");
    engine.set_round_router(Some(Box::new(Router(route.clone()))));
    let mut rows = history();
    engine
        .run_turn(&mut io, &mut rows, "next".into())
        .await
        .unwrap();
    assert!(foreground.calls.lock().unwrap().is_empty());
    assert_eq!(summary.calls.lock().unwrap()[0].0, "base");
    assert_eq!(route.calls.lock().unwrap()[0].0, "specialist");
    let marker = rows
        .iter()
        .find(|row| row.notice == Some(NoticeKind::Compacted))
        .unwrap();
    let data: serde_json::Value = serde_json::from_str(marker.content.as_deref().unwrap()).unwrap();
    assert_eq!(data["context_window"], 4_000);
    assert!(data["after_tokens"].as_u64().unwrap() <= 3_200);
}

#[tokio::test]
async fn live_threshold_slot_applies_on_the_next_round_and_recovers_from_poison() {
    let (mut engine, mut io, foreground, summary) = fixture(4_000);
    let slot = engine.compact_at_writer();
    let poisoned = slot.clone();
    let _ = std::thread::spawn(move || {
        let _guard = poisoned.write().unwrap();
        panic!("simulated interrupted settings update");
    })
    .join();
    engine.set_compact_at(0.9);
    let mut rows = history();
    foreground.script_text("first");
    engine
        .run_turn(&mut io, &mut rows, "one".into())
        .await
        .unwrap();
    assert!(summary.calls.lock().unwrap().is_empty());
    *slot.write().unwrap_or_else(|e| e.into_inner()) = 0.7;
    summary.script_text("synopsis");
    foreground.script_text("second");
    engine
        .run_turn(&mut io, &mut rows, "two".into())
        .await
        .unwrap();
    assert!(engine.compacted_this_turn().is_some());
    assert_eq!(summary.calls.lock().unwrap().len(), 1);
}
