// Modified by Jonathan Mohrbacher, 2026: emit ACP session_info_update with _meta.goose.compacting on rolling_memory fold start/end.
//! Translates `SystemNotification` compacting markers into standard ACP
//! `session_info_update` notifications (`_meta.goose.compacting: true | false`)
//! so clients that do not negotiate `_goose/session/update` (such as honk) can
//! display a compacting indicator during silent pre-turn folds.

use super::*;

pub(crate) const COMPACTING_DATA_KEY: &str = "compacting";

pub(super) fn compacting_state_from_notification(
    notification: &SystemNotificationContent,
) -> Option<bool> {
    notification
        .data
        .as_ref()
        .and_then(|data| data.get(COMPACTING_DATA_KEY))
        .and_then(serde_json::Value::as_bool)
}

pub(super) fn compacting_meta(compacting: bool) -> serde_json::Map<String, serde_json::Value> {
    let mut goose = serde_json::Map::new();
    goose.insert(
        COMPACTING_DATA_KEY.to_string(),
        serde_json::Value::Bool(compacting),
    );
    let mut meta = serde_json::Map::new();
    meta.insert("goose".to_string(), serde_json::Value::Object(goose));
    meta
}

fn send_compacting_update(
    cx: &ConnectionTo<Client>,
    session_id: &SessionId,
    compacting: bool,
) -> Result<(), agent_client_protocol::Error> {
    cx.send_notification(SessionNotification::new(
        session_id.clone(),
        SessionUpdate::SessionInfoUpdate(
            SessionInfoUpdate::new().meta(compacting_meta(compacting)),
        ),
    ))
}

#[derive(Default)]
struct CompactingTracker {
    active: bool,
}

impl CompactingTracker {
    fn transition<E>(
        &mut self,
        next: bool,
        send: impl FnOnce(bool) -> Result<(), E>,
    ) -> Result<(), E> {
        if next == self.active {
            return Ok(());
        }
        if next {
            send(true)?;
            self.active = true;
            Ok(())
        } else {
            self.active = false;
            send(false)
        }
    }

    fn finish<E>(&mut self, send: impl FnOnce(bool) -> Result<(), E>) -> Result<(), E> {
        if self.active {
            self.active = false;
            send(false)
        } else {
            Ok(())
        }
    }
}

/// Ensures every `compacting: true` update emitted during a streamed prompt turn
/// is paired with `compacting: false`, including on cancellation, stream errors,
/// early returns, or future drop.
pub(super) struct CompactingGuard<'a> {
    cx: &'a ConnectionTo<Client>,
    session_id: &'a SessionId,
    tracker: CompactingTracker,
}

impl<'a> CompactingGuard<'a> {
    pub(super) fn new(cx: &'a ConnectionTo<Client>, session_id: &'a SessionId) -> Self {
        Self {
            cx,
            session_id,
            tracker: CompactingTracker::default(),
        }
    }

    pub(super) fn observe_notification(
        &mut self,
        notification: &SystemNotificationContent,
    ) -> Result<(), agent_client_protocol::Error> {
        if let Some(next) = compacting_state_from_notification(notification) {
            let cx = self.cx;
            let session_id = self.session_id;
            self.tracker
                .transition(next, |state| send_compacting_update(cx, session_id, state))?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<(), agent_client_protocol::Error> {
        let cx = self.cx;
        let session_id = self.session_id;
        self.tracker
            .finish(|state| send_compacting_update(cx, session_id, state))
    }
}

impl Drop for CompactingGuard<'_> {
    fn drop(&mut self) {
        let cx = self.cx;
        let session_id = self.session_id;
        let _ = self
            .tracker
            .finish(|state| send_compacting_update(cx, session_id, state));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compacting_state_from_notification_reads_bool_data() {
        let plain = SystemNotificationContent {
            notification_type: SystemNotificationType::ProgressMessage,
            msg: "working".to_string(),
            data: None,
        };
        assert_eq!(compacting_state_from_notification(&plain), None);

        let wrong_type = SystemNotificationContent {
            notification_type: SystemNotificationType::ProgressMessage,
            msg: "working".to_string(),
            data: Some(serde_json::json!({ "compacting": "yes" })),
        };
        assert_eq!(compacting_state_from_notification(&wrong_type), None);

        let start = SystemNotificationContent {
            notification_type: SystemNotificationType::ProgressMessage,
            msg: "goose is compacting the conversation...".to_string(),
            data: Some(serde_json::json!({ "compacting": true })),
        };
        assert_eq!(compacting_state_from_notification(&start), Some(true));

        let end = SystemNotificationContent {
            notification_type: SystemNotificationType::InlineMessage,
            msg: "Memory updated".to_string(),
            data: Some(serde_json::json!({ "compacting": false })),
        };
        assert_eq!(compacting_state_from_notification(&end), Some(false));
    }

    #[test]
    fn compacting_meta_uses_goose_namespace_without_active_run_id() {
        let on = compacting_meta(true);
        assert_eq!(
            serde_json::Value::Object(on.clone()),
            serde_json::json!({ "goose": { "compacting": true } })
        );
        assert!(on["goose"].get("activeRunId").is_none());

        let off = compacting_meta(false);
        assert_eq!(
            serde_json::Value::Object(off),
            serde_json::json!({ "goose": { "compacting": false } })
        );
    }

    #[test]
    fn compacting_tracker_deduplicates_and_clears_on_finish() {
        let mut emitted = Vec::new();
        let mut tracker = CompactingTracker::default();

        // Spurious false before true is ignored.
        tracker
            .transition::<()>(false, |v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        assert!(emitted.is_empty());

        // Start -> duplicate start ignored -> end -> duplicate end ignored.
        tracker
            .transition::<()>(true, |v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        tracker
            .transition::<()>(true, |v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        tracker
            .transition::<()>(false, |v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        tracker
            .transition::<()>(false, |v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted, vec![true, false]);

        // Finish when inactive is a no-op.
        tracker
            .finish::<()>(|v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted, vec![true, false]);

        // Finish when active clears and emits false once.
        tracker
            .transition::<()>(true, |v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        tracker
            .finish::<()>(|v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        tracker
            .finish::<()>(|v| {
                emitted.push(v);
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted, vec![true, false, true, false]);
    }

    #[test]
    fn compacting_tracker_does_not_arm_when_start_send_fails() {
        let mut tracker = CompactingTracker::default();
        assert!(tracker.transition(true, |_| Err("send failed")).is_err());

        let mut cleared = false;
        tracker
            .finish::<()>(|_| {
                cleared = true;
                Ok(())
            })
            .unwrap();
        assert!(!cleared);
    }
}
