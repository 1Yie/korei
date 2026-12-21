//! Parent approval rendezvous. The engine owns registration, expiry and
//! acknowledgment. The shell can submit at most one verdict per live card.
use crate::tools::registry::ToolVerdict;
use agent_ipc::UiEvent;
use std::sync::{mpsc, Mutex};
use std::time::Duration;

#[derive(Default)]
pub struct ApprovalInbox(Mutex<Option<Card>>);

struct Card {
    id: u64,
    event: UiEvent,
    submission: Option<Submission>,
}

struct Submission {
    verdict: ToolVerdict,
    grant: Option<String>,
    ack: mpsc::Sender<bool>,
}

pub(crate) struct Registration<'a> {
    inbox: &'a ApprovalInbox,
    id: u64,
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        self.inbox
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_if(|card| card.id == self.id);
    }
}

impl ApprovalInbox {
    pub(crate) fn register(&self, id: u64, event: &UiEvent) -> Registration<'_> {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(slot.is_none(), "approval interaction must be serialized");
        *slot = Some(Card {
            id,
            event: event.clone(),
            submission: None,
        });
        Registration { inbox: self, id }
    }

    pub fn pending(&self) -> Option<UiEvent> {
        self.0.lock().ok()?.as_ref().map(|card| card.event.clone())
    }

    /// Called on a blocking IPC worker without the session manager lock.
    pub fn deliver(
        &self,
        id: u64,
        verdict: ToolVerdict,
        grant: Option<String>,
    ) -> Result<(), String> {
        let stale = || format!("审批 #{id} 已失效或已提交");
        let (ack, receipt) = mpsc::channel();
        {
            let mut slot = self.0.lock().map_err(|_| stale())?;
            let card = slot
                .as_mut()
                .filter(|c| c.id == id && c.submission.is_none())
                .ok_or_else(stale)?;
            let UiEvent::ApprovalRequested {
                actions,
                tool_name,
                child_id: None,
                ..
            } = &card.event
            else {
                return Err(stale());
            };
            if grant.as_ref().is_some_and(|name| {
                name != "computer" || name != tool_name || !verdict.approved || !actions.is_empty()
            }) || (verdict.approved
                && !actions.is_empty()
                && !actions
                    .iter()
                    .any(|a| Some(&a.id) == verdict.action.as_ref()))
                || (verdict.action.is_some() && (!verdict.approved || actions.is_empty()))
            {
                return Err(format!("审批 #{id} 不支持该操作"));
            }
            card.submission = Some(Submission {
                verdict,
                grant,
                ack,
            });
        }
        match receipt.recv_timeout(Duration::from_secs(2)) {
            Ok(true) => Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Race pickup under the same lock. If we lost, its receipt
                // is already available. Otherwise withdraw before returning.
                let mut slot = self.0.lock().map_err(|_| stale())?;
                if let Some(card) = slot.as_mut().filter(|c| c.id == id) {
                    card.submission.take();
                }
                (receipt.try_recv() == Ok(true))
                    .then_some(())
                    .ok_or_else(stale)
            }
            _ => Err(stale()),
        }
    }

    pub(crate) fn accept(
        &self,
        id: u64,
        allow: impl FnOnce(String) -> bool,
    ) -> Option<ToolVerdict> {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let card = slot.as_mut().filter(|c| c.id == id)?;
        let sent = card.submission.take()?;
        let accepted = sent.grant.is_none_or(allow);
        if accepted {
            *slot = None;
        }
        let _ = sent.ack.send(accepted);
        accepted.then_some(sent.verdict)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_engine_pickup_acknowledges_the_matching_card() {
        let inbox = ApprovalInbox::default();
        let event = UiEvent::ApprovalRequested {
            reason: None,
            call_id: None,
            request_id: 7,
            tool_name: "computer".into(),
            child_id: None,
            actions: vec![],
            diff: String::new(),
            fuzzy: false,
        };
        let verdict = ToolVerdict {
            approved: true,
            action: None,
        };
        assert!(inbox.deliver(7, verdict.clone(), None).is_err());
        let _route = inbox.register(7, &event);
        assert!(inbox.deliver(8, verdict.clone(), None).is_err());
        assert!(inbox
            .deliver(7, verdict.clone(), Some("other".into()))
            .is_err());
        std::thread::scope(|scope| {
            let first = scope.spawn(|| inbox.deliver(7, verdict.clone(), Some("computer".into())));
            while !first.is_finished()
                && inbox
                    .0
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .submission
                    .is_none()
            {
                std::thread::yield_now();
            }
            assert!(inbox.deliver(7, ToolVerdict::default(), None).is_err());
            assert!(inbox.accept(7, |name| name == "computer").unwrap().approved);
            first.join().unwrap().unwrap();
        });
        assert!(inbox.pending().is_none());
        assert!(inbox.deliver(7, verdict, None).is_err());
    }
}
