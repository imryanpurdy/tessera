//! Whether answers leave beside the engine thread.

use crate::Engine;
use std::sync::Arc;
use tessera_lower::module::Target;

const XE2_ARCH: &str = "0xe223";

/// Post-submit flush hook and live defer toggle for a courier.
pub(crate) type AnswerHooks = (Arc<dyn Fn() + Send + Sync>, Arc<dyn Fn(bool) + Send + Sync>);

tessera_lower::knob_table! {
    kernel "answers" as AnswerKnobs;
    // 1 hands them to a thread of their own.
    apart = 0, knob 0..=1;
    apart = 1, chip "0xe223";
    // 1 defers steady tokens past next submit on 0xe223.
    defer = 0, knob 0..=1;
    defer = 1, chip "0xe223";
}

impl Engine {
    /// Whether another thread hands answers to their clients.
    pub fn sends_apart(&self) -> bool {
        let (knobs, chip) = (&self.device.knobs, &self.device.platform.arch);
        AnswerKnobs::at(knobs, Target { rows: 0, chip }).apart() > 0
    }

    /// Whether steady tokens defer past the next step submit.
    pub fn defers_answers(&self) -> bool {
        let chip = self.device.platform.arch.as_str();
        chip == XE2_ARCH
            && self.sends_apart()
            && AnswerKnobs::at(&self.device.knobs, Target { rows: 0, chip }).defer() > 0
    }

    /// Links an answer courier for submit flushes and live retune.
    pub fn attach_answers(
        &mut self,
        flush: Arc<dyn Fn() + Send + Sync>,
        set_defer: Arc<dyn Fn(bool) + Send + Sync>,
    ) {
        set_defer(self.defers_answers());
        self.runner.base_mut().after_submit = Some(flush.clone());
        self.answer_hooks = Some((flush, set_defer));
    }

    /// Flushes any deferred answers immediately.
    pub fn flush_answers(&self) {
        self.runner.base().notify_submitted();
    }

    /// Syncs the courier's defer flag after knob changes.
    pub(crate) fn sync_answer_defer(&self) {
        if let Some((flush, set_defer)) = &self.answer_hooks {
            let defer = self.defers_answers();
            set_defer(defer);
            if !defer {
                flush();
            }
        }
    }
}
